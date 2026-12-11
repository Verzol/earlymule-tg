"""DyGFormer adapted to daily account scoring on an exported dataset (python -m earlymule.data.export_events).

DyGFormer (Yu et al., NeurIPS 2023) encodes a node by its most recent first-hop interactions: each interaction gives
a neighbour encoding, an edge encoding, a time encoding and a neighbour co-occurrence encoding; the sequence is cut
into patches, each patch is projected per encoding, and a Transformer reads the patches. Kept from the paper: the
four encodings, patching and the Transformer over patches with mean pooling. Changed for this task, and recorded in
the protocol: one account is encoded instead of a (source, destination) pair, so co-occurrence counts how often a
neighbour appears in the account's own sequence; interactions are the account's transfers in (t - window, t], both
directions, so no transfer after day t is read; the neighbour encoding reads the neighbour's deposit and window
statistics; the account head reads the embedding, the deposit and the row's LightGBM features, as the other daily
graph models do.
Run: python -m earlymule.models.dygformer --data <export folder> [--config dygformer.yaml] [--seed N] [--out DIR]
     [--max-epochs N] [--lr X] [--label-fraction F --label-cases CSV [--unlabeled negative|drop]]
Same outputs as earlymule.models.graphsage, whose training and scoring loop this module reuses.
"""

from __future__ import annotations

import torch
from torch.nn import Linear, TransformerEncoder, TransformerEncoderLayer

from earlymule.models.graphsage import WindowGraph, main
from earlymule.models.stagt import TimeEncoding

IN, OUT = 0, 1  # direction of an interaction seen from the account: received, sent


def recent_interactions(nodes: torch.Tensor, g: WindowGraph, num_nodes: int, length: int) -> dict:
    """For each query account, its `length` most recent window transfers (both directions) as padded tensors.

    Transfers on the same day keep the stream's fixed canonical order, newest row first, so the choice does not
    depend on how the export stored them.
    Returns:
        dict of [M, length] tensors: nb (partner id), dir (IN or OUT), day, amount (scaled log amount), dow (0-1),
        pad (True where padded).
    """
    s, rows = g.stream, g.rows
    src, dst, day, msg = s.src[rows], s.dst[rows], s.t[rows], s.msg[rows]
    idx = torch.arange(src.numel(), device=src.device)
    pos = torch.full((num_nodes,), -1, dtype=torch.long, device=nodes.device)
    pos[nodes] = torch.arange(nodes.numel(), device=nodes.device)
    # 1. Candidate rows from both sides of every transfer
    q = torch.cat([pos[dst], pos[src]])
    cand = {"nb": torch.cat([src, dst]), "dir": torch.cat([torch.full_like(src, IN), torch.full_like(src, OUT)]),
            "day": torch.cat([day, day]), "amount": torch.cat([msg[:, 0], msg[:, 0]]),
            "dow": torch.cat([msg[:, 1], msg[:, 1]])}
    row = torch.cat([idx, idx])
    sel = q >= 0
    q, row, cand = q[sel], row[sel], {k: v[sel] for k, v in cand.items()}
    # 2. Newest first within each query: higher row index is later (rows are in day order); keep the first `length`
    order = torch.argsort(q * (src.numel() + 1) + (src.numel() - row), stable=True)
    q, cand = q[order], {k: v[order] for k, v in cand.items()}
    if q.numel():
        _, counts = torch.unique_consecutive(q, return_counts=True)
        rank = torch.arange(q.numel(), device=q.device) - torch.repeat_interleave(counts.cumsum(0) - counts, counts)
    else:
        rank = q
    keep = rank < length
    slot = q[keep] * length + rank[keep]
    out = {}
    for k, v in cand.items():
        t = torch.zeros(nodes.numel() * length, dtype=v.dtype, device=nodes.device)
        t[slot] = v[keep]
        out[k] = t.view(-1, length)
    pad = torch.ones(nodes.numel() * length, dtype=torch.bool, device=nodes.device)
    pad[slot] = False
    out["pad"] = pad.view(-1, length)
    return out


def cooccurrence(nb: torch.Tensor, pad: torch.Tensor) -> torch.Tensor:
    """How often each slot's partner appears in the same account's sequence (0 for padded slots); [M, L] float."""
    same = (nb.unsqueeze(2) == nb.unsqueeze(1)) & ~pad.unsqueeze(1) & ~pad.unsqueeze(2)
    return same.sum(-1).float()


class DyGFormerAccount(torch.nn.Module):
    """DyGFormer encoder over each account's recent transfers with the shared account head.

    Args:
        length: transfers read per account (the paper's maximum input sequence length).
        patch: transfers per patch; length must be a multiple of it.
        channel: width of each of the four encodings; the Transformer width is 4 * channel.
    """

    def __init__(self, deposit: torch.Tensor, dim: int, length: int, patch: int, channel: int, layers: int,
                 heads: int, device, n_features: int = 0, dropout: float = 0.1):
        super().__init__()
        if length % patch:
            raise ValueError("length must be a multiple of patch")
        self.length, self.patch = length, patch
        self.node_enc = Linear(5, channel)      # neighbour: deposit and 4 scaled window statistics
        self.edge_enc = Linear(4, channel)      # transfer: amount, day of week, direction one-hot
        self.time_enc = TimeEncoding(channel)   # t minus the transfer day
        self.cooc_enc = torch.nn.Sequential(Linear(1, channel), torch.nn.ReLU(), Linear(channel, channel))
        self.patch_proj = torch.nn.ModuleList([Linear(patch * channel, channel) for _ in range(4)])
        width = 4 * channel
        layer = TransformerEncoderLayer(width, heads, 2 * width, dropout=dropout, batch_first=True)
        self.transformer = TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.out = Linear(width, dim)
        self.head = torch.nn.Sequential(Linear(dim + 1 + n_features, dim), torch.nn.ReLU(), Linear(dim, 1))
        self.register_buffer("deposit", deposit)
        self.to(device)

    def encode(self, nodes: torch.Tensor, g: WindowGraph, stats: torch.Tensor) -> torch.Tensor:
        """Embedding [M, dim] of the given accounts at the end of day g.t; stats = scaled window statistics."""
        seq = recent_interactions(nodes, g, self.deposit.numel(), self.length)
        nb, pad = seq["nb"], seq["pad"]
        # 1. Four encodings per slot; padded slots are zeroed so they add nothing to their patch
        node_x = torch.cat([self.deposit[nb].unsqueeze(-1), stats[nb]], dim=-1)
        edge_x = torch.stack([seq["amount"], seq["dow"], (seq["dir"] == IN).float(), (seq["dir"] == OUT).float()], -1)
        encs = [self.node_enc(node_x), self.edge_enc(edge_x), self.time_enc(g.t - seq["day"]),
                self.cooc_enc(cooccurrence(nb, pad).unsqueeze(-1))]
        keep = (~pad).unsqueeze(-1).float()
        encs = [e * keep for e in encs]
        # 2. Patches: each encoding's slots of a patch are flattened and projected, then the four are concatenated
        m, n_patch = nodes.numel(), self.length // self.patch
        tok = torch.cat([proj(e.reshape(m, n_patch, -1)) for proj, e in zip(self.patch_proj, encs)], dim=-1)
        patch_pad = pad.view(m, n_patch, self.patch).all(-1)
        # An account with no transfer in the window still needs one unmasked patch, or attention gives NaN
        patch_pad[:, 0] = False
        # 3. Transformer over patches, mean over the real ones
        h = self.transformer(tok, src_key_padding_mask=patch_pad)
        real = (~patch_pad).unsqueeze(-1).float()
        return self.out((h * real).sum(1) / real.sum(1))

    def score_day(self, nodes: torch.Tensor, g: WindowGraph, stats: torch.Tensor, x: torch.Tensor | None) -> torch.Tensor:
        """Mule logit of the given accounts at the end of day g.t (interface shared with graphsage.SAGEAccount)."""
        parts = [self.encode(nodes, g, stats), self.deposit[nodes].unsqueeze(-1)]
        return self.head(torch.cat(parts if x is None else [*parts, x], dim=-1)).squeeze(-1)


def build_dygformer(cfg: dict, deposit: torch.Tensor, n_features: int, device) -> DyGFormerAccount:
    """The DyGFormer model of a config."""
    return DyGFormerAccount(deposit, cfg["dim"], cfg["length"], cfg["patch"], cfg["channel"], cfg["layers"],
                            cfg["heads"], device, n_features, cfg["dropout"])


if __name__ == "__main__":
    main(build_dygformer, "dygformer.yaml")
