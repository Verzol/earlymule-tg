"""Minimal TGN for daily mule scoring on an exported dataset (python -m earlymule.data.export_events).

Each day is one batch of transfers: the model predicts the day's transfers from the state before the day
(self-supervised link loss), then adds them to the account memory, then scores accounts at the end of the day
(account loss on train rows). Same-day order is unknown, so a day's messages are averaged and events are kept in a
fixed canonical order. Validation and test scores come from a pass from day 0 without training.
With account_features in the config, the account head also reads the LightGBM features of each row
(features_<split>.parquet of the export), which separates what the graph memory adds from what the features carry.
With use_graph: false the memory, attention and link loss are left out and the same head is trained on the
features alone, as the control for that comparison.
account_loss in the config picks the account head's loss on the sampled rows: bce, weighted_bce or focal.
--label-fraction F with --label-cases CSV keeps the mule labels of a seeded share F of training cases
(earlymule.data.label_fraction); the other training mules become negatives or, with --unlabeled drop, leave the loss.
--leave-out-typology T (with --label-cases) drops every training row of the mules of typology T, as in lightgbm_export.
sender_roles in the config (role or raw) adds a branch that reads the accounts behind the latest inflows: their role
vectors at the scoring day (role), an encoding of their plain features (raw, the control without roles), or nothing
about the sender, only the transfer itself (edge). sender_pair: false hides how long the pair has known each other.
sender_day: before describes each sender at the end of the day before its transfer, so the transfer itself is not in it.
history_features: true appends each account's own past to the inputs: its 7-day features 7 days ago and its 30-day features
30 days ago (features_lag7 and features_lag30 of the export). role_transition: history compares the two role vectors of
each window; without a role encoder the plain features carry the same past. cross_window: false drops the 7d/30d ratios.
--counterparty DIR (with account_features) appends the cp_* columns of DIR/features_cp_<split>.parquet
(earlymule.features.counterparty) to the row features; the run name gets _cp.
Run: python -m earlymule.models.tgn --data <export folder> [--config tgn.yaml] [--seed N] [--out DIR] [--max-epochs N]
     [--lr X] [--label-fraction F --label-cases CSV [--unlabeled negative|drop]] [--leave-out-typology T]
     [--counterparty DIR]
Writes scores_val.parquet, scores_test.parquet (acct_id, snapshot, score) and run_meta.json to --out
(default experiments/runs/<run_name>[_<dataset>]/<commit>/seed<N>/).
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score
import torch.nn.functional as F
from torch.nn import BCEWithLogitsLoss, Linear
from torch_geometric.nn import TGNMemory, TransformerConv
from torch_geometric.nn.models.tgn import IdentityMessage, LastNeighborLoader, MeanAggregator

from earlymule.config import load_paths
from earlymule.data.label_fraction import kept_mules, leave_out, relabel
from earlymule.experiment_log import git_state, run_dir, set_seed
from earlymule.models.tabular import load_config


class Stream:
    """Transfers of an export as tensors, in day order and a fixed order within each day.

    The fixed order (src, dst, amount) makes every result independent of how same-day rows were stored.
    """

    def __init__(self, events: pd.DataFrame, train_last_day: int, device):
        e = events.sort_values(["day", "src", "dst", "log_amount", "dow"], kind="stable").reset_index(drop=True)
        # Amount scaled with train-period statistics only
        train_amt = e.log_amount[e.day.le(train_last_day)]
        amount = (e.log_amount - train_amt.mean()) / train_amt.std()
        self.src = torch.tensor(e.src.to_numpy(), dtype=torch.long, device=device)
        self.dst = torch.tensor(e.dst.to_numpy(), dtype=torch.long, device=device)
        self.t = torch.tensor(e.day.to_numpy(), dtype=torch.long, device=device)
        self.msg = torch.as_tensor(np.c_[amount, e.dow / 6.0], dtype=torch.float, device=device)
        # Unscaled log1p amount, for models that sum amounts per account (daily GraphSAGE)
        self.log_amount = torch.as_tensor(e.log_amount.to_numpy(), dtype=torch.float, device=device)
        # History of each ordered pair before the transfer's day, so same-day order never matters: earlier transfers
        # and days since the first one (0 and 0 for a first payment)
        pair = e.groupby(["src", "dst"], sort=False)
        prior = pair.cumcount() - e.groupby(["src", "dst", "day"], sort=False).cumcount()
        age = e.day - pair.day.transform("min")
        self.pair = torch.as_tensor(np.c_[np.log1p(prior), np.log1p(age)], dtype=torch.float, device=device)
        self.last_day = int(e.day.max()) if len(e) else -1
        # Row range of each day: day d is rows start[d]:start[d + 1]
        self.start = np.searchsorted(e.day.to_numpy(), np.arange(self.last_day + 2))

    def day(self, d: int) -> slice:
        """Rows of day d (empty after the last day)."""
        if d > self.last_day:
            return slice(0, 0)
        return slice(int(self.start[d]), int(self.start[d + 1]))


class NeighborBuffer(LastNeighborLoader):
    """LastNeighborLoader whose insert keeps, per account, exactly the most recent `size` events.

    PyG's insert writes several same-batch events of one account into the same slot when it has more than `size`
    of them, and which write wins is undefined on GPU; here the latest events by event id win, deterministically.
    """

    def pairs(self, src, dst) -> tuple[torch.Tensor, torch.Tensor]:
        """(neighbours, nodes) of a batch: both directions, one direction after the other."""
        return torch.cat([src, dst]), torch.cat([dst, src])

    def insert(self, src, dst):
        """Add transfers (src, dst) with the next event ids."""
        # 1. Node and neighbour of every entry, with the event ids
        neighbors, nodes = self.pairs(src, dst)
        e_id = torch.arange(self.cur_e_id, self.cur_e_id + src.numel(), device=src.device)
        e_id = e_id.repeat(nodes.numel() // max(src.numel(), 1))
        self.cur_e_id += src.numel()
        # 2. Per node, newest events first; keep the first `size`
        perm = torch.argsort(e_id, descending=True, stable=True)
        perm = perm[torch.argsort(nodes[perm], stable=True)]
        nodes, neighbors, e_id = nodes[perm], neighbors[perm], e_id[perm]
        n_id, counts = torch.unique_consecutive(nodes, return_counts=True)
        rank = torch.arange(nodes.numel(), device=nodes.device) - torch.repeat_interleave(counts.cumsum(0) - counts, counts)
        keep = rank < self.size
        # 3. Dense [node, slot] layout, merged with the stored neighbours; the `size` newest stay
        self._assoc[n_id] = torch.arange(n_id.numel(), device=n_id.device)
        dense = self._assoc[nodes[keep]] * self.size + rank[keep]
        dense_e_id = e_id.new_full((n_id.numel() * self.size,), -1)
        dense_e_id[dense] = e_id[keep]
        dense_nb = neighbors.new_zeros(n_id.numel() * self.size)
        dense_nb[dense] = neighbors[keep]
        all_e_id = torch.cat([self.e_id[n_id], dense_e_id.view(-1, self.size)], dim=-1)
        all_nb = torch.cat([self.neighbors[n_id], dense_nb.view(-1, self.size)], dim=-1)
        top, perm = all_e_id.topk(self.size, dim=-1)
        self.e_id[n_id] = top
        self.neighbors[n_id] = torch.gather(all_nb, 1, perm)


class InflowBuffer(NeighborBuffer):
    """The most recent `size` inflows of each account: neighbours are the senders only."""

    def pairs(self, src, dst) -> tuple[torch.Tensor, torch.Tensor]:
        """Receiver as the node, sender as its neighbour."""
        return src, dst


class FeatureScaler:
    """log1p, then standardise with train-row statistics; a missing value becomes 0 plus a missing flag.

    Most features are counts, amounts, ratios and day gaps: non-negative with long tails, hence log1p. Signed
    features (flow imbalance, burstiness, in [−1, 1]) are standardised as they are; which columns are signed is
    decided on the train rows. NaN means "nothing to divide by" or "never happened", which the flag keeps apart
    from an average value.
    """

    def __init__(self, train: pd.DataFrame):
        self.columns = list(train.columns)
        self.signed = (np.nanmin(train.to_numpy(dtype=np.float32), axis=0) < 0)
        x = self._log(train)
        self.mean, self.std = np.nanmean(x, axis=0), np.nanstd(x, axis=0)
        self.mean, self.std = np.nan_to_num(self.mean), np.where(self.std > 0, self.std, 1.0)
        # Flags only for columns ever missing on train; the others would be constant
        self.flagged = np.isnan(x).any(axis=0)

    def _log(self, frame: pd.DataFrame) -> np.ndarray:
        """Unsigned columns on a log scale, signed columns as they are; a negative unsigned value is rejected."""
        x = frame.to_numpy(dtype=np.float32)
        if (x[:, ~self.signed] < 0).any():
            raise ValueError("account features must be non-negative")
        return np.where(self.signed, x, np.log1p(np.where(self.signed, 0, x)))

    @property
    def width(self) -> int:
        """Number of model inputs: one per feature plus one per missing flag."""
        return len(self.columns) + int(self.flagged.sum())

    @property
    def input_names(self) -> list[str]:
        """Name of each model input, in transform order: the columns, then `<column>__missing` per flagged column."""
        return self.columns + [f"{c}__missing" for c, f in zip(self.columns, self.flagged) if f]

    def transform(self, frame: pd.DataFrame) -> np.ndarray:
        """Model inputs of each row, float32."""
        x = self._log(frame[self.columns])
        missing = np.isnan(x)
        z = np.where(missing, 0.0, (x - self.mean) / self.std)
        return np.c_[z, missing[:, self.flagged]].astype(np.float32)


WINDOWS = ("1d", "7d", "30d")
# Window -> days back of its lagged copy; equal to the window length, so the two share no day
HISTORY = {"7d": 7, "30d": 30}


def role_groups(input_names: list[str]) -> tuple[dict[str, list[int]], list[int]]:
    """Split the model inputs into one group per feature window and the rest.

    A column belongs to the window named by its suffix (`_1d`, `_7d`, `_30d`); a missing flag follows its column.
    Cross-window ratios (`_7d_over_30d`), history gaps and anything else go to the rest.
    Returns:
        ({window: input indices}, rest indices).
    """
    groups, rest = {w: [] for w in WINDOWS}, []
    for i, name in enumerate(input_names):
        base = name.removesuffix("__missing")
        window = next((w for w in WINDOWS if base.endswith(f"_{w}") and "7d_over_30d" not in base), None)
        (groups[window] if window else rest).append(i)
    return groups, rest


class RoleEncoder(torch.nn.Module):
    """Multi-scale role state of the research plan (section 13): one MLP per feature window, attention over the
    three windows. Returns the fused role vector, the attention weights and the inputs outside the windows."""

    def __init__(self, groups: dict[str, list[int]], rest: list[int], dim: int):
        super().__init__()
        self.windows = list(groups)
        for w, idx in groups.items():
            self.register_buffer(f"idx_{w}", torch.tensor(idx, dtype=torch.long))
        self.register_buffer("idx_rest", torch.tensor(rest, dtype=torch.long))
        self.mlps = torch.nn.ModuleList([torch.nn.Sequential(Linear(len(groups[w]), dim), torch.nn.ReLU(), Linear(dim, dim),
                                                             torch.nn.ReLU()) for w in self.windows])
        self.att = Linear(dim, dim)
        self.q = torch.nn.Parameter(torch.randn(dim) / dim ** 0.5)
        self.dim, self.n_rest = dim, len(rest)
        self.last = None  # (r, alpha) of the latest call, read by score_pass for the collapse check

    def encode_past(self, past: torch.Tensor) -> torch.Tensor:
        """Role vectors of the HISTORY windows in the account's past, by the encoders of today; past [B, sum of the
        group sizes] in HISTORY order -> [B, len(HISTORY), dim]."""
        parts = past.split([getattr(self, f"idx_{w}").numel() for w in HISTORY], dim=1)
        return torch.stack([self.mlps[self.windows.index(w)](p) for w, p in zip(HISTORY, parts)], dim=1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """x [B, n_inputs] -> (r [B, dim], alpha [B, n_windows], rest [B, n_rest]); the per-window role vectors
        [B, n_windows, dim] of the call stay in self.per_window for the transition encoder."""
        per_window = torch.stack([mlp(x[:, getattr(self, f"idx_{w}")]) for w, mlp in zip(self.windows, self.mlps)], dim=1)
        alpha = torch.softmax(torch.tanh(self.att(per_window)) @ self.q, dim=1)
        r = (alpha.unsqueeze(-1) * per_window).sum(1)
        self.per_window = per_window
        self.last = (r.detach(), alpha.detach())
        return r, alpha, x[:, self.idx_rest]


class TransitionEncoder(torch.nn.Module):
    """Role transition of the research plan (section 14): q = MLP([r ; r^(1) − r^(7) ; r^(7) − r^(30)]), and with
    temporal=True also r(t) − r(t − δ).

    The differences between scales compare today's role with the last week's and the last week's with the month's,
    so a sudden switch (a quiet receiver that starts forwarding) shows as a large difference; all three windows end
    at day t. The temporal difference is the plan's own definition: the same role encoder applied to the account's
    features δ days earlier, so the change is measured in one role space.
    """

    def __init__(self, dim: int, temporal: bool = False):
        super().__init__()
        self.temporal = temporal
        self.mlp = torch.nn.Sequential(Linear((4 if temporal else 3) * dim, dim), torch.nn.ReLU(), Linear(dim, dim),
                                       torch.nn.ReLU())
        self.dim = dim

    def forward(self, r: torch.Tensor, per_window: torch.Tensor, r_lag: torch.Tensor | None = None) -> torch.Tensor:
        """r [B, dim], per_window [B, 3, dim] in window order 1, 7, 30 days, r_lag [B, dim] -> q [B, dim]."""
        short, long = per_window[:, 0] - per_window[:, 1], per_window[:, 1] - per_window[:, 2]
        parts = [r, short, long] + ([r - r_lag] if self.temporal else [])
        return self.mlp(torch.cat(parts, dim=-1))


class HistoryTransition(torch.nn.Module):
    """Role transition against the account's own past: q = MLP([r ; r^(7)(t) − r^(7)(t − 7) ; r^(30)(t) − r^(30)(t − 30)]).

    Each difference compares one window with the same window before it, in the role space of that window, so it holds no
    shared day and no change of the attention over the windows (research plan section 14, first definition).
    """
    temporal = False

    def __init__(self, dim: int):
        super().__init__()
        self.mlp = torch.nn.Sequential(Linear((1 + len(HISTORY)) * dim, dim), torch.nn.ReLU(), Linear(dim, dim), torch.nn.ReLU())
        self.dim = dim

    def forward(self, r: torch.Tensor, now: torch.Tensor, past: torch.Tensor) -> torch.Tensor:
        """r [B, dim], now and past [B, len(HISTORY), dim] -> q [B, dim]."""
        return self.mlp(torch.cat([r, (now - past).flatten(1)], dim=-1))


class GatedFusion(torch.nn.Module):
    """Gated fusion of the research plan (section 16.1): g = σ(W_g [h ; r ; q]), z = g ⊙ h' + (1 − g) ⊙ u, where
    h' and u map the graph embedding and the role branch [r ; q] to a common size."""

    def __init__(self, graph_dim: int, role_dim: int, dim: int):
        super().__init__()
        self.h_proj, self.u_proj = Linear(graph_dim, dim), Linear(2 * role_dim, dim)
        self.gate = Linear(graph_dim + 2 * role_dim, dim)
        self.last_gate = None  # mean gate per row of the latest call, read by score_pass

    def forward(self, h: torch.Tensor, r: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        """Fused representation z [B, dim]."""
        g = torch.sigmoid(self.gate(torch.cat([h, r, q], dim=-1)))
        self.last_gate = g.detach().mean(-1)
        return g * self.h_proj(h) + (1 - g) * self.u_proj(torch.cat([r, q], dim=-1))


class SenderAttention(torch.nn.Module):
    """Summary of the accounts behind the latest inflows of an account (roles of the senders).

    Each inflow of the last `window` days becomes z = MLP([sender vector ; amount, weekday, age, pair history]).
    The account's own vector asks which inflows matter (attention with two heads); a maximum over the inflows is kept
    next to it, because one suspicious sender among many is enough. A sender without features that day (too few
    transfers so far) gets a learned vector.
    """

    N_EDGE = 5

    def __init__(self, own_dim: int, sender_dim: int, dim: int, window: int, heads: int = 2):
        super().__init__()
        self.window, self.heads, self.dim = window, heads, dim
        self.unknown = torch.nn.Parameter(torch.zeros(sender_dim))
        self.z = torch.nn.Sequential(Linear(sender_dim + self.N_EDGE, dim), torch.nn.ReLU(), Linear(dim, dim), torch.nn.ReLU())
        self.query, self.key, self.value = Linear(own_dim, dim), Linear(dim, dim), Linear(dim, dim)
        self.out = torch.nn.Sequential(Linear(2 * dim, dim), torch.nn.ReLU())

    def forward(self, own: torch.Tensor, senders: torch.Tensor, known: torch.Tensor, edge: torch.Tensor,
                mask: torch.Tensor) -> torch.Tensor:
        """own [B, own_dim], senders [B, S, sender_dim], known and mask [B, S] (bool), edge [B, S, N_EDGE] -> [B, dim].

        Slots with mask False (no inflow, or older than the window) have no influence; an account without any gets 0
        before the output layer.
        """
        b, s = mask.shape
        z = self.z(torch.cat([torch.where(known.unsqueeze(-1), senders, self.unknown), edge], dim=-1))
        split = lambda v: v.view(b, -1, self.heads, self.dim // self.heads).transpose(1, 2)  # noqa: E731
        att = (split(self.query(own).unsqueeze(1)) @ split(self.key(z)).transpose(2, 3)) / (self.dim // self.heads) ** 0.5
        att = torch.softmax(att.masked_fill(~mask.view(b, 1, 1, s), -1e9), dim=-1)
        mixed = (att @ split(self.value(z) * mask.unsqueeze(-1))).transpose(1, 2).reshape(b, self.dim)
        peak = (z * mask.unsqueeze(-1)).amax(1)  # z >= 0, so empty slots never win over a real inflow
        return self.out(torch.cat([mixed, peak], dim=-1))


class TGNAccount(torch.nn.Module):
    """TGN memory and attention embedding with a link head and an account head (mule logit).

    n_features > 0 adds that many row features to the account head input. use_graph=False drops the memory,
    attention and link head: the account head then reads only the deposit and the row features. The ablation
    steps of the research plan stack on the TGN with features:
      role (a RoleEncoder): the head reads the role vector r and the non-window inputs instead of the raw
        window features (role state);
      transition (a TransitionEncoder, needs role): the head also reads the transition vector q (role transition);
      fusion (a GatedFusion, needs both and the graph): the head reads the gated mix of the graph embedding and
        [r ; q] instead of the three side by side (full EarlyMule-TG).
    senders adds the summary of the accounts behind the latest inflows (SenderAttention). A sender is described by the
    same role and transition encoders as the scored account (role), by sender_mlp on its plain features (raw), or not at
    all (edge: every sender gets the same learned vector). sender_pair=False also hides the pair history.
    """

    def __init__(self, num_nodes: int, deposit: torch.Tensor, dim: int, neighbors: int, device, n_features: int = 0,
                 use_graph: bool = True, role: RoleEncoder | None = None, transition: TransitionEncoder | None = None,
                 fusion: GatedFusion | None = None, senders: str | None = None, sender_slots: int = 16,
                 sender_window: int = 30, sender_dim: int = 32, sender_pair: bool = True, sender_before: bool = False):
        super().__init__()
        if senders not in (None, "role", "raw", "edge"):
            raise ValueError(f"unknown sender_roles {senders!r}")
        if senders == "role" and (not role or fusion or (transition and transition.temporal)):
            raise ValueError("sender roles need the role encoder, without the 7-day lag of the first model or fusion")
        if senders in ("raw", "edge") and (role or not n_features):
            raise ValueError("raw and edge senders need account features and no role encoder")
        if (transition and not role) or (fusion and not (transition and use_graph)):
            raise ValueError("transition needs the role encoder; fusion needs the transition encoder and the graph")
        self.use_graph = use_graph
        self.role, self.transition, self.fusion = role, transition, fusion
        if use_graph:
            msg_dim = 2
            self.memory = TGNMemory(num_nodes, msg_dim, dim, dim, message_module=IdentityMessage(msg_dim, dim, dim),
                                    aggregator_module=MeanAggregator())
            self.conv = TransformerConv(dim, dim // 2, heads=2, dropout=0.1, edge_dim=msg_dim + dim)
            self.link_src, self.link_dst, self.link_out = Linear(dim, dim), Linear(dim, dim), Linear(dim, 1)
        if fusion:
            head_in = dim + 1 + role.n_rest
        elif role:
            head_in = (dim if use_graph else 0) + 1 + role.dim + (transition.dim if transition else 0) + role.n_rest
        else:
            head_in = (dim if use_graph else 0) + 1 + n_features
        self.senders, self.sender_kind, self.sender_pair, self.sender_before = None, senders, sender_pair, sender_before
        self.tables = {}  # day -> (nodes, features) of every account with features, read when sender_before is set
        if senders:
            vec = role.dim + (transition.dim if transition else 0) + role.n_rest if senders == "role" else 2 * sender_dim
            self.sender_mlp = None if senders == "role" else torch.nn.Sequential(
                Linear(n_features, vec), torch.nn.ReLU(), Linear(vec, vec), torch.nn.ReLU())
            self.senders = SenderAttention(vec, vec, 2 * sender_dim, sender_window)
            head_in += self.senders.dim
        self.head = torch.nn.Sequential(Linear(head_in, dim), torch.nn.ReLU(), Linear(dim, 1))
        self.register_buffer("deposit", deposit)
        self.to(device)
        if use_graph:
            self.buffer = NeighborBuffer(num_nodes, size=neighbors, device=device)
        if self.senders is not None:
            self.inflows = InflowBuffer(num_nodes, size=sender_slots, device=device)
            self._row = torch.full((num_nodes,), -1, dtype=torch.long, device=device)

    def reset(self):
        """Empty memory and neighbours: every pass starts at day 0."""
        if self.use_graph:
            self.memory.reset_state()
            self.buffer.reset_state()
        if self.senders is not None:
            self.inflows.reset_state()

    def detach(self):
        """Cut the memory's gradient history after a training step."""
        if self.use_graph:
            self.memory.detach()

    def embed(self, nodes: torch.Tensor, stream: Stream) -> torch.Tensor:
        """Embedding of each node from its memory and its recent neighbours (state after the last observe)."""
        n_id, edge_index, e_id = self.buffer(nodes)
        z, last_update = self.memory(n_id)
        rel_t = (last_update[edge_index[0]] - stream.t[e_id]).float()
        z = self.conv(z, edge_index, torch.cat([self.memory.time_enc(rel_t), stream.msg[e_id]], dim=-1))
        # The buffer's assoc table maps each account to its row in n_id (set by the call above)
        return z[self.buffer._assoc[nodes]]

    def link_logits(self, src, dst, stream: Stream) -> torch.Tensor:
        """Logit that src sends to dst, from embeddings before the day's transfers."""
        z = self.embed(torch.cat([src, dst]), stream)
        zs, zd = z[: src.numel()], z[src.numel():]
        return self.link_out((self.link_src(zs) + self.link_dst(zd)).relu()).squeeze(-1)

    def observe(self, rows: slice, stream: Stream):
        """Add one day's transfers to memory and neighbours."""
        src, dst = stream.src[rows], stream.dst[rows]
        if src.numel() and self.senders is not None:
            self.inflows.insert(src, dst)
        if src.numel() == 0 or not self.use_graph:
            return
        self.memory.update_state(src, dst, stream.t[rows], stream.msg[rows])
        self.buffer.insert(src, dst)

    def encode_role(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
        """(r, q or None, inputs outside the windows) of each row; with HistoryTransition x is [x(t) ; past windows]."""
        past = None
        if isinstance(self.transition, HistoryTransition):
            width = sum(getattr(self.role, f"idx_{w}").numel() for w in self.role.windows) + self.role.n_rest
            x, past = x[:, :width], self.role.encode_past(x[:, width:])
        r, _, rest = self.role(x)
        if past is not None:
            now = self.role.per_window[:, [self.role.windows.index(w) for w in HISTORY]]
            return r, self.transition(r, now, past), rest
        return r, self.transition(r, self.role.per_window) if self.transition else None, rest

    def describe(self, x: torch.Tensor) -> torch.Tensor:
        """Vector of an account in the sender branch: [r ; q ; inputs outside the windows], the same view of a sender as
        the head has of the scored account, or the MLP of its features."""
        if self.sender_mlp is not None:
            return self.sender_mlp(x)
        return torch.cat([p for p in self.encode_role(x) if p is not None], dim=-1)

    def read_senders(self, nodes: torch.Tensor, stream: Stream, day: int, table: tuple) -> tuple:
        """Sender vectors, known flags, edge inputs and mask of the latest inflows of each node at the end of `day`.

        Args:
            table: (nodes, features) of every account with features that day; other senders are unknown.
        """
        # 1. Latest inflows inside the window
        sender, e_id = self.inflows.neighbors[nodes], self.inflows.e_id[nodes]
        safe = e_id.clamp(min=0)
        age = day - stream.t[safe]
        mask = (e_id >= 0) & (age < self.senders.window)
        # 2. Rows of the senders in today's table, or in the table of the day before each transfer
        known, vectors = torch.zeros_like(mask), nodes.new_zeros((*mask.shape, self.senders.unknown.numel()), dtype=torch.float)
        if self.sender_before:
            paid = stream.t[safe]
            groups = [(self.tables.get(int(d) - 1), mask & (paid == d)) for d in torch.unique(paid[mask])]
        else:
            groups = [(table, mask)]
        for source, slots in groups:
            if source is None or self.sender_kind == "edge":
                continue
            self._row[source[0]] = torch.arange(source[0].numel(), device=nodes.device)
            row = torch.where(slots, self._row[torch.where(slots, sender, 0)], -1)  # empty slots hold garbage ids
            self._row[source[0]] = -1
            found = row >= 0
            uniq, inverse = torch.unique(row[found], return_inverse=True)  # each sender is encoded once
            if uniq.numel():
                vectors[found] = self.describe(source[1][uniq])[inverse]
                known |= found
        # 3. The transfer itself: amount, weekday, age, and the pair's history before it
        pair = stream.pair[safe] if self.sender_pair else torch.zeros_like(stream.pair[safe])
        edge = torch.cat([stream.msg[safe], (age / self.senders.window).unsqueeze(-1), pair], dim=-1)
        return vectors, known, edge * mask.unsqueeze(-1), mask

    def score(self, nodes: torch.Tensor, stream: Stream, x: torch.Tensor | None = None, day: int | None = None,
              table: tuple | None = None) -> torch.Tensor:
        """Mule logit of each node at the end of the current day; x = the rows' features when the head takes them.

        Args:
            day, table: read by the sender branch only; the day, and (nodes, features) of all accounts with features
                that day (default: the scored rows themselves).
        """
        h = self.embed(nodes, stream) if self.use_graph else None
        # The senders go through the shared encoders first, so role.last keeps the scored rows
        inflow = self.read_senders(nodes, stream, day, table or (nodes, x)) if self.senders is not None else None
        deposit = self.deposit[nodes].unsqueeze(-1)
        if x is None or self.role is None:
            # 1. TGN alone, TGN with raw features, or the control without the graph
            parts = [p for p in (h, deposit, x) if p is not None]
            own = self.describe(x) if inflow else None
        else:
            # 2. Role state, then transition, then gated fusion, each step on top of the previous one. With a temporal
            #    transition x is [x(t) ; x(t − δ)]: the lagged role is computed first, so role.last keeps day t
            if self.transition is not None and self.transition.temporal:
                width = x.shape[1] // 2
                x, x_lag = x[:, :width], x[:, width:]
                r_lag = self.role(x_lag)[0]
                r, _, rest = self.role(x)
                q = self.transition(r, self.role.per_window, r_lag)
            else:
                r, q, rest = self.encode_role(x)
            if self.fusion:
                parts = [self.fusion(h, r, q), deposit, rest]
            else:
                parts = [p for p in (h, deposit, r, q, rest) if p is not None]
            own = torch.cat([p for p in (r, q, rest) if p is not None], dim=-1) if inflow else None
        if inflow:
            parts.append(self.senders(own, *inflow))
        return self.head(torch.cat(parts, dim=-1)).squeeze(-1)


def sample_negatives(seen: torch.Tensor, n: int, generator: torch.Generator) -> torch.Tensor:
    """n random accounts among those already seen (bool mask); unseen accounts would make the link task trivial."""
    pool = seen.nonzero().squeeze(-1)
    return pool[torch.randint(pool.numel(), (n,), generator=generator, device="cpu").to(pool.device)]


def rows_by_day(rows: pd.DataFrame, device, x: np.ndarray | None = None) -> dict[int, tuple]:
    """Day -> (node tensor, label array or None, acct_id array, feature tensor or None) of that day's rows.

    Args:
        x: optional model inputs per row, in the positional order of rows (FeatureScaler.transform).
    """
    out, pos = {}, np.arange(len(rows))
    for d, idx in pd.Series(pos).groupby(rows.snapshot.to_numpy(), sort=True):
        g = rows.iloc[idx.to_numpy()]
        label = g.label.to_numpy() if "label" in g else None
        feats = None if x is None else torch.as_tensor(x[idx.to_numpy()], device=device)
        out[int(d)] = (torch.tensor(g.node.to_numpy(), dtype=torch.long, device=device), label, g.acct_id.to_numpy(),
                       feats)
    return out


def read_features(data: Path, split: str, extra: Path | None = None) -> pd.DataFrame:
    """features_<split> of an export, with the cp_* columns of extra/features_cp_<split>.parquet appended."""
    feats = pd.read_parquet(data / f"features_{split}.parquet")
    if extra is None:
        return feats
    cp = pd.read_parquet(extra / f"features_cp_{split}.parquet")
    keys = ["acct_id", "snapshot"]
    if len(cp) != len(feats) or not (cp[keys].to_numpy() == feats[keys].to_numpy()).all():
        raise ValueError(f"features_cp_{split} is not in the order of features_{split}")
    return pd.concat([feats, cp.drop(columns=keys)], axis=1)


def load_rows(data: Path, split: str, scaler: FeatureScaler | None, device, lag: int = 0,
              extra: Path | None = None, history: bool = False) -> dict[int, tuple]:
    """rows_<split> of an export by day, with the scaled row features when a scaler is given.

    Args:
        lag: if > 0, the features of the same account `lag` days earlier (features_lag<lag>_<split>) are appended
            after the current ones, scaled by the same scaler, so the model input is [x(t) ; x(t - lag)].
        extra: counterparty folder whose cp_* columns join the current features (not with lag).
        history: append the inputs of each HISTORY window as they were one window length earlier.
    """
    rows = pd.read_parquet(data / f"rows_{split}.parquet")
    if scaler is None:
        return rows_by_day(rows, device)
    if lag and extra is not None:
        raise ValueError("counterparty features have no lagged copy")
    # File -> model inputs to keep (None: all)
    names = {f"features_{split}": None} | ({f"features_lag{lag}_{split}": None} if lag else {})
    if history:
        groups, _ = role_groups(scaler.input_names)
        names |= {f"features_lag{d}_{split}": groups[w] for w, d in HISTORY.items()}
    parts = []
    for name, keep in names.items():
        current = name == f"features_{split}"
        feats = read_features(data, split, extra) if current else pd.read_parquet(data / f"{name}.parquet")
        # The export writes every feature file in the row order of rows_<split>; check it rather than trust it
        if not (np.array_equal(feats.acct_id.to_numpy(), rows.acct_id.to_numpy())
                and np.array_equal(feats.snapshot.to_numpy(), rows.snapshot.to_numpy())):
            raise ValueError(f"{name} is not in the row order of rows_{split}")
        z = scaler.transform(feats)
        parts.append(z if keep is None else z[:, keep])
    return rows_by_day(rows, device, np.concatenate(parts, axis=1))


def focal_loss(logits: torch.Tensor, y: torch.Tensor, gamma: float, alpha: float | None) -> torch.Tensor:
    """Mean sigmoid focal loss (Lin et al., 2017); alpha weights positives, None means no class weight."""
    bce = F.binary_cross_entropy_with_logits(logits, y, reduction="none")
    loss = (1 - torch.exp(-bce)) ** gamma * bce
    if alpha is not None:
        loss = loss * (alpha * y + (1 - alpha) * (1 - y))
    return loss.mean()


def balanced_pos_weight(train_rows: dict, negative_rate: float) -> float:
    """Kept negatives per positive in one epoch: negative_rate × train negatives / train positives."""
    labels = np.concatenate([r[1] for r in train_rows.values()])
    return float(negative_rate * (labels == 0).sum() / (labels == 1).sum())


def account_loss(cfg: dict, device):
    """Loss of the account head from cfg account_loss: bce (default), weighted_bce or focal; all on logits."""
    kind = cfg.get("account_loss", "bce")
    if kind == "bce":
        return BCEWithLogitsLoss()
    if kind == "weighted_bce":
        return BCEWithLogitsLoss(pos_weight=torch.tensor(float(cfg["pos_weight"]), device=device))
    if kind == "focal":
        return lambda logits, y: focal_loss(logits, y, cfg.get("focal_gamma", 2.0), cfg.get("focal_alpha", 0.25))
    raise ValueError(f"unknown account_loss {kind!r}")


def train_epoch(model, stream: Stream, train_rows: dict, last_day: int, cfg: dict, opt, rng, gen) -> float:
    """One training pass over days 0..last_day; returns the mean loss per day."""
    model.train()
    model.reset()
    seen = torch.zeros(model.deposit.numel(), dtype=torch.bool, device=model.deposit.device)
    # The link loss stays plain BCE; only the account head's loss follows the config
    loss_fn, total, steps = BCEWithLogitsLoss(), 0.0, 0
    acct_loss_fn = account_loss(cfg, seen.device)
    for d in range(last_day + 1):
        rows = stream.day(d)
        src, dst = stream.src[rows], stream.dst[rows]
        loss = torch.zeros((), device=seen.device)
        # 1. Link loss: predict the day's transfers from the state before them
        if model.use_graph and src.numel() and seen.any():
            pos = model.link_logits(src, dst, stream)
            neg = model.link_logits(src, sample_negatives(seen, src.numel(), gen), stream)
            loss = loss + cfg["link_weight"] * (loss_fn(pos, torch.ones_like(pos)) + loss_fn(neg, torch.zeros_like(neg)))
        # 2. The day's transfers enter memory only after their own prediction
        model.observe(rows, stream)
        seen[src] = True
        seen[dst] = True
        # 3. Account loss at the end of the day: all mules, a share of the others
        if d in train_rows:
            nodes, label, _, x = train_rows[d]
            # NaN labels (mules left out under label scarcity) are never kept; the draw is the same either way
            keep = ((label == 1) | (rng.random(len(label)) < cfg["train_negative_rate"])) & ~np.isnan(label)
            if keep.any():
                y = torch.as_tensor(label[keep], dtype=torch.float, device=nodes.device)
                k = torch.as_tensor(keep, device=nodes.device)
                logits = model.score(nodes[k], stream, None if x is None else x[k], d, (nodes, x))
                loss = loss + acct_loss_fn(logits, y)
        if loss.requires_grad:
            opt.zero_grad()
            loss.backward()
            opt.step()
            total, steps = total + loss.item(), steps + 1
        model.detach()
    return total / max(steps, 1)


@torch.no_grad()
def score_pass(model, stream: Stream, score_rows: dict[str, dict], last_day: int) -> dict[str, pd.DataFrame]:
    """Pass from day 0 to last_day without training; at the end of each day, score that day's rows of each split."""
    model.eval()
    model.reset()
    out = {name: [] for name in score_rows}
    role_r, role_alpha, gates = [], [], []
    for d in range(last_day + 1):
        model.observe(stream.day(d), stream)
        for name, rows in score_rows.items():
            if d in rows:
                nodes, label, acct, x = rows[d]
                frame = pd.DataFrame({"acct_id": acct, "snapshot": d,
                                      "score": model.score(nodes, stream, x, d).cpu().numpy()})
                out[name].append(frame if label is None else frame.assign(label=label))
                # Collapse check of the role branch on the validation rows: spread of r, window weights, gate
                if name == "val" and getattr(model, "role", None) is not None and x is not None:
                    role_r.append(model.role.last[0])
                    role_alpha.append(model.role.last[1])
                    if getattr(model, "fusion", None) is not None:
                        gates.append(model.fusion.last_gate)
    if role_r:
        r, alpha = torch.cat(role_r), torch.cat(role_alpha)
        model.role_log = {"r_std_mean": round(r.std(0).mean().item(), 4), "r_std_min": round(r.std(0).min().item(), 4),
                          "alpha_mean": [round(v, 4) for v in alpha.mean(0).tolist()],
                          "alpha_std": [round(v, 4) for v in alpha.std(0).tolist()]}
        if gates:
            # Mean gate: share of the fused vector taken from the graph branch (1 = graph only, 0 = roles only)
            g = torch.cat(gates)
            model.role_log |= {"gate_mean": round(g.mean().item(), 4), "gate_std": round(g.std().item(), 4)}
    return {name: pd.concat(f, ignore_index=True) if f else pd.DataFrame() for name, f in out.items()}


def pr_auc(scores: pd.DataFrame) -> float:
    """Average precision over labelled rows."""
    s = scores[scores.label.notna()]
    return float(average_precision_score(s.label, s.score))


def main() -> None:
    """Train with early stopping on validation PR-AUC, then write validation and test scores."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="export folder (manifest.json, events, nodes, rows_*)")
    parser.add_argument("--config", default="tgn.yaml")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--max-epochs", type=int)
    parser.add_argument("--lr", type=float, help="learning rate for a sweep; the run is logged as <run_name>_lr<X>")
    parser.add_argument("--out")
    parser.add_argument("--label-fraction", type=float, help="share of training cases that keep their mule labels")
    parser.add_argument("--label-cases", help="case map of the training mules (acct_id, alert_id)")
    parser.add_argument("--unlabeled", default="negative", choices=["negative", "drop"])
    parser.add_argument("--leave-out-typology", help="drop every training row of the mules of this typology")
    parser.add_argument("--counterparty", help="folder with features_cp_<split>.parquet to add to the row features")
    args = parser.parse_args()
    if (args.label_fraction is not None or args.leave_out_typology) and args.label_cases is None:
        parser.error("--label-fraction and --leave-out-typology need --label-cases")
    cfg = load_config(args.config)
    extra = Path(args.counterparty) if args.counterparty else None
    if extra is not None:
        if not cfg.get("account_features"):
            parser.error("--counterparty needs account_features in the config")
        cfg["run_name"] += "_cp"
    cfg["seed"] = cfg["seed"] if args.seed is None else args.seed
    cfg["max_epochs"] = args.max_epochs or cfg["max_epochs"]
    # Each swept rate gets its own run name, so its rows in experiments.csv stay apart from the default run
    if args.lr is not None:
        cfg["lr"], cfg["run_name"] = args.lr, f"{cfg['run_name']}_lr{args.lr:g}"
    set_seed(cfg["seed"])
    rng, gen = np.random.default_rng(cfg["seed"]), torch.Generator().manual_seed(cfg["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    start = time.time()

    # 1. Export tables; train labels end on the last train day, test rows carry no labels
    data = Path(args.data)
    manifest = json.loads((data / "manifest.json").read_text())
    splits = manifest["splits"]
    stream = Stream(pd.read_parquet(data / "events.parquet"), splits["train"][1], device)
    nodes = pd.read_parquet(data / "nodes.parquet")
    deposit = np.log1p(nodes.initial_deposit.to_numpy())
    deposit = torch.as_tensor((deposit - deposit.mean()) / deposit.std(), dtype=torch.float, device=device)
    # Feature scaling from train rows only, as LightGBM fits on train rows only
    scaler = None
    if cfg.get("account_features"):
        feats = read_features(data, "train", extra).drop(columns=["acct_id", "snapshot"])
        if not cfg.get("cross_window", True):
            feats = feats.drop(columns=[c for c in feats if "7d_over_30d" in c])
        scaler = FeatureScaler(feats)
        del feats
    # Temporal role transition reads the features of each row's account `transition_lag_days` earlier as well
    lag = cfg.get("transition_lag_days", 0)
    past = cfg.get("history_features", False)
    train_rows = load_rows(data, "train", scaler, device, lag, extra, past)
    if args.label_fraction is not None:
        kept = kept_mules(pd.read_csv(args.label_cases), args.label_fraction, cfg["seed"])
        train_rows = {d: (n, relabel(lab, acct, kept, args.unlabeled), acct, x)
                      for d, (n, lab, acct, x) in train_rows.items()}
        cfg |= {"label_fraction": args.label_fraction, "unlabeled": args.unlabeled, "labelled_mules": len(kept)}
        cfg["run_name"] += f"_lf{args.label_fraction:g}" + ("_drop" if args.unlabeled == "drop" else "")
    if args.leave_out_typology:
        # Whole accounts leave training, pre-onset rows too (NaN labels are never sampled), so the model never
        # sees this typology's mules; same rule as lightgbm_export
        gone = leave_out(pd.read_csv(args.label_cases), args.leave_out_typology)
        train_rows = {d: (n, np.where(np.isin(acct, gone), np.nan, lab.astype("float64")), acct, x)
                      for d, (n, lab, acct, x) in train_rows.items()}
        cfg |= {"left_out_typology": args.leave_out_typology, "left_out_mules": len(gone)}
        cfg["run_name"] += f"_wo_{args.leave_out_typology}"
    # Resolved before training so run_meta records the number used
    if cfg.get("pos_weight") == "balanced":
        cfg["pos_weight"] = round(balanced_pos_weight(train_rows, cfg["train_negative_rate"]), 3)
    val_rows = load_rows(data, "val", scaler, device, lag, extra, past)

    # 2. Train; keep the parameters of the epoch with the best validation PR-AUC
    # Role encoder: the window features enter through one MLP per window and attention over the windows
    role = None
    if cfg.get("role_encoder"):
        groups, rest = role_groups(scaler.input_names)
        role = RoleEncoder(groups, rest, cfg["role_dim"])
    kind = cfg.get("role_transition")
    if kind == "history" and not past:
        raise ValueError("role_transition: history needs history_features")
    transition = HistoryTransition(cfg["role_dim"]) if kind == "history" else \
        TransitionEncoder(cfg["role_dim"], temporal=bool(lag)) if kind else None
    width = scaler.width if scaler else 0
    if past:
        groups, _ = role_groups(scaler.input_names)
        width += sum(len(groups[w]) for w in HISTORY)
    fusion = GatedFusion(cfg["dim"], cfg["role_dim"], cfg["dim"]) if cfg.get("gated_fusion") else None
    model = TGNAccount(len(nodes), deposit, cfg["dim"], cfg["neighbors"], device, width,
                       cfg.get("use_graph", True), role, transition, fusion, cfg.get("sender_roles"),
                       cfg.get("sender_slots", 16), cfg.get("sender_window_days", 30), cfg.get("sender_dim", 32),
                       cfg.get("sender_pair", True), cfg.get("sender_day", "scored") == "before")
    model.tables = {d: (n, x) for part in (train_rows, val_rows) for d, (n, _, _, x) in part.items()}
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    best, best_epoch, best_state, epochs = -1.0, 0, None, []
    for epoch in range(1, cfg["max_epochs"] + 1):
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        loss = train_epoch(model, stream, train_rows, splits["train"][1], cfg, opt, rng, gen)
        t1 = time.time()
        val = pr_auc(score_pass(model, stream, {"val": val_rows}, splits["val"][1])["val"])
        epochs.append({"epoch": epoch, "loss": round(loss, 4), "val_pr_auc": round(val, 4),
                       "train_seconds": round(t1 - t0, 1), "val_seconds": round(time.time() - t1, 1),
                       "peak_mib": torch.cuda.max_memory_allocated() // 2**20 if device.type == "cuda" else None})
        print(epochs[-1], flush=True)
        if val > best:
            best, best_epoch, best_state = val, epoch, copy.deepcopy(model.state_dict())
        elif epoch - best_epoch >= cfg["patience"]:
            break

    # 3. Scores of the best epoch for validation and test, from one pass over all days
    model.load_state_dict(best_state)
    test_rows = load_rows(data, "test", scaler, device, lag, extra, past)
    model.tables |= {d: (n, x) for d, (n, _, _, x) in test_rows.items()}
    scores = score_pass(model, stream, {"val": val_rows, "test": test_rows}, splits["test"][1])

    # 4. Write scores and the run record; evaluation runs locally on these files
    commit, dirty = git_state()
    dataset = manifest["dataset"]
    run_name = cfg["run_name"] + ("" if dataset == load_paths().dataset else f"_{dataset}")
    out = Path(args.out) if args.out else run_dir(run_name, cfg["seed"])
    out.mkdir(parents=True, exist_ok=True)
    scores["val"].to_parquet(out / "scores_val.parquet", index=False)
    scores["test"].to_parquet(out / "scores_test.parquet", index=False)
    meta = {"run_name": run_name, "dataset": dataset, "export_commit": manifest["commit"], "commit": commit,
            "dirty": dirty, "seed": cfg["seed"], "config": cfg, "device": torch.cuda.get_device_name(0)
            if device.type == "cuda" else "cpu", "params": sum(p.numel() for p in model.parameters()),
            "best_epoch": best_epoch, "best_val_pr_auc": round(best, 4), "epochs": epochs, "seconds": round(time.time() - start, 1),
            "role": getattr(model, "role_log", None)}
    (out / "run_meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps({k: meta[k] for k in ["run_name", "best_val_pr_auc", "seconds"]} | {"out": str(out)}))


if __name__ == "__main__":
    main()
