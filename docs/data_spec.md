# Data Spec v0.4: AMLSim-Mule dataset `80K-earlymule-mule`

Version 0.4, 2026-11-18 (v0.3: 2026-11-10, v0.2: 2026-11-09, v0.1: 2026-11-04). v0.4 adds the transfer-time features of the second task (section 7). Describes the dataset used for every experiment from 2026-11-03 on, how mule labels are derived, which columns a model may use, and the known limitations. It is the reference for the weekly reports. Every number can be reproduced with the commands in section 11.

## 1. Summary

| Item | Value |
|---|---|
| Simulator | IBM AMLSim, EarlyMule-TG fork, commit `926fa7f` (`AMLSim/EARLYMULE-TG.md`) |
| Configuration | `AMLSim/conf_80K-earlymule-mule.json`, random seed 0 |
| Period | 720 days, day 0 = 2017-01-01, last day 719 = 2018-12-21 |
| Time resolution | One day; every transfer is stamped 00:00 |
| Accounts | 96,344 (one bank); 31,560 take part in at least one transfer (sent or received), 15,416 in at least 20 |
| Transfers | 1,789,235, of which 3,059 illicit |
| Laundering cases (alerts) | 500 |
| Mule candidates (positive labels) | 942 accounts, 0.98% of all accounts |

## 2. How the data is generated

**Accounts and normal behaviour.** Six blocks of about 16,000 accounts with an initial balance drawn from 50,000–100,000 (before change 5 below). 24,000 normal models (4,000 each of single, fan-in, fan-out, forward, mutual, periodical) make the normal transfers; 99.98% of normal amounts lie between 100 and 1,000 (smaller ones occur when a balance runs low).

**Changes to AMLSim.** The original simulator could not produce the data the thesis needs. Each change is documented with before and after numbers in `AMLSim/EARLYMULE-TG.md`.

| # | Problem in the original | Change |
|---|---|---|
| 1 | Fan-in/fan-out cases stretched over most of the simulation (median 363 days) | Keep the case window planned by the generator |
| 2 | Half of the case members never made a normal transfer, so "no activity" revealed the label and mules had no normal phase | Draw case members from accounts with regular normal activity |
| 3 | Cycle members sent money before receiving it | Ordered schedule for cycles (parameter only) |
| 4 | No typology in which an intermediary both receives and forwards illicit money (fan-in and fan-out hubs are one-sided) | New layered mule typologies M1–M4 (section 3) |
| 5 | Accounts that send on two or more normal models ran out of money mid-simulation (62–99% of them), so a mule placed there could not forward | Multiply the initial balance of every such account by (number of models + 1) |

For change 5 a first approach, excluding those accounts from cases, was tried and rejected: mules then never came from busy accounts, and outgoing activity alone separated them (ROC-AUC 0.67 among regular accounts, against 0.53 before).

## 3. Laundering cases

Layered typologies move money from sources through one or more mule layers to exits. A mule forwards only after all its planned inflows have arrived, passes on the illicit amount it received minus a 10% margin, waits 0–2 days per transfer, and never sends more than its balance.

| Typology (code name) | Research plan | Cases | Accounts per case | Structure |
|---|---|---:|---|---|
| `mule_fan_in_out` | M1 fan-in, rapid fan-out | 150 | 5–10 | sources → 1 mule → exits |
| `mule_relay_chain` | M2 relay chain | 50 | 4–6 | 1 source → 2–4 mules in a chain → 1 exit |
| `mule_collect_exit` | M3 collector, single exit | 150 | 4–8 | sources → 1 collector mule → 1 exit |
| `mule_collect_disperse` | M4 collector, relays, dispersal | 50 | 7–12 | sources → collector → 2–3 relay mules → one exit each |
| `cycle` | M5 (optional) ring | 40 | 5–10 | closed loop, 5–20 days |
| `fan_in` | not a mule pattern | 30 | 5–10 | sources → one hub, 5–20 days |
| `fan_out` | not a mule pattern | 30 | 5–10 | one hub → destinations, 5–20 days |

Source transfers are 100–200 each and happen within 3–10 days (1–3 days for M2). M1 and M3 have one mule per case and M2 and M4 about three, so case counts were chosen to give each layered typology about 150 mules. `fan_in` and `fan_out` stay in the data as hard negatives: accounts involved in a laundering case that are not mules.

## 4. Mule label

**Definition (advisor, 2026-11-02).** A mule is an account that both receives and forwards money within a laundering case. Accounts that only send at the start of a case or only receive at its end are not mules.

**Rule.** An account is a mule candidate when it has at least one illicit inflow and at least one illicit outflow in the same case. Roles planned by the generator are used only to check this rule, never to set the label.

| Typology | Mules | Not mules |
|---|---|---|
| M1 | the hub: 150 | 468 sources, 549 exits, 1 member without illicit transfers |
| M2 | every chain member between source and exit: 151 | 50 sources, 50 exits |
| M3 | the collector: 150 | 601 sources, 150 exits, 3 without illicit transfers |
| M4 | collector and relays: 170 | 164 sources, 120 exits |
| cycle | every member: 321 | none |
| fan_in | none | 30 hubs (receive only), 184 sources, 8 without illicit transfers |
| fan_out | none | 30 hubs (send only), 181 destinations |
| **Total** | **942** | **2,589** of 3,531 case members |

**Checks** (`python -m earlymule.data.ground_truth_audit`):
- all 3,059 illicit transfers match the full transaction export;
- 621 of 621 planned layered mules have both directions; 2,373 of 2,377 planned transfers occurred (the rest belong to sources without funds); no illicit transfer outside the plan;
- no layered mule sends before it receives; no account belongs to two cases; every candidate has all four milestones.

## 5. Ground truth table

`data/processed/ground_truth.parquet`, one row per case member, built by `python -m earlymule.data.ground_truth`. Evaluation only: no column may become a model input.

| Column | Meaning |
|---|---|
| `alert_id`, `acct_id` | Case and account |
| `typology` | Case type (section 3) |
| `is_main` | Account that drives the case in the simulator |
| `role` | Structural role from illicit in/out counts: relay, collector, disperser, source, destination, no_illicit |
| `is_mule_candidate` | The label (section 4) |
| `n_illicit_in`, `n_illicit_out` | Illicit transfers received and sent in the case |
| `onset_day` | First illicit transfer of the account, either direction |
| `first_illicit_inflow_day`, `first_illicit_outflow_day` | First illicit transfer per direction; empty if that direction never occurs |
| `completion_day` | Last illicit transfer of the account, either direction |
| `upstream_accounts`, `downstream_accounts` | Case members it received from and sent to |
| `planned_layer` | Generator layer of layered typologies; for audits only |

Compared with the research plan's ground truth list, every field is available except the cash-out time: AMLSim records no cash withdrawals, so completion is the last illicit transfer.

**Timing of the 942 mules.** Onset to completion: median 2 days, 90th percentile 7, maximum 19; 174 mules start and finish on the same day. First inflow before first outflow for 720, same day for 182 (all of them receive before they forward, in execution order; see limitation 5), outflow first for 40 (the cycle initiators, which send and later receive the loop's return).

## 6. Columns a model may use

Full table with reasons: `reports/column_classification.md`. Enforced in code by `src/earlymule/data/leakage.py` and its tests. The research plan's 13 leakage checks, with evidence for each: `reports/data_leakage_audit.md`.

| Class | Columns |
|---|---|
| Input | `transactions.csv`: `orig_acct`, `bene_acct`, `base_amt`, `tran_timestamp` (as a day index); `tx_log.csv` balances; `accounts.csv`: `initial_deposit` |
| Key only | `acct_id`, `tran_id`. Low account IDs are more active, so the ID itself is not a feature. `tran_id` is the row number of `tx_log.csv` and gives the execution order within a day (column `seq` of `load_transactions`); it orders transfers and is never a feature value |
| Evaluation only | `is_sar`, `alert_id`, `alert_type`, `prior_sar_count` (equals case membership), the whole ground truth table, the alert files, the generator's member and normal-model files |
| Dropped | Constant or empty columns, and random personal and location data (names, addresses, birth dates, coordinates) |

Features at day t use only transfers dated on or before t. Illicit transfers are part of the input, as a bank would see them; only their labels are hidden.

## 7. How experiments use the data

| Item | Current choice |
|---|---|
| Split | By day: train 0–431, validation 432–539, test 540–719 (60/15/25%) |
| Feature windows | 1, 7 and 30 days, end of day t (advisor, 2026-11-02); the feature families are listed below |
| Scored population | Regular accounts: at least 20 transfers up to day t. Results on all accounts are reported alongside |
| Weekly scoring | Every 7 days; positive if the mule's onset falls in the last 7 days; earlier mules are left out |
| Daily scoring (early detection) | Every day; positive while the mule is active (onset to completion); after completion a mule has no label but stays in the ranking; top K new alerts per day with a 30-day cooldown |
| Transfer-time scoring (second task) | Every outgoing transfer of a regular sender, days 31–719, scored from transfers before it in execution order; positive if it is an illicit outflow of a mule; hold H new accounts a day with a 30-day cooldown (`docs/evaluation_protocol.md` section 10) |
| Uncertainty | 3 seeds; 95% intervals by resampling whole cases |

**Point-in-time features** (`src/earlymule/features/point_in_time.py`; every value uses transfers dated on or before day t only; "window" = (t − w, t] for w in 1, 7, 30). Families of the research plan (section 12.3) and their columns:

| Family | Columns per window | Definition |
|---|---|---|
| Activity | `n_out`, `n_in`, `amt_out`, `amt_in` | Transfers and amounts sent and received |
| Fan-in, fan-out | `peers_in`, `peers_out` | Distinct senders and receivers |
| Pass-through ratio | `out_in_ratio` | Amount sent / amount received (no value without receipts) |
| Flow imbalance | `imbalance` | (sent − received) / (sent + received), in [−1, 1] |
| Counterparty churn | `new_peers_out`, `new_peers_in`, `new_share_out`, `new_share_in` | Partners whose first transfer with the account falls inside the window, and their share |
| Burstiness (7 and 30 days) | `burst` | (σ − μ) / (σ + μ) of the day gaps between the account's consecutive transfers; at least two gaps |
| Rapid-forward ratio | `fwd_0d`, `fwd_1d`, `fwd_3d` (1-day window: `fwd_0d` only) | Share of the money received in the window that was sent on within the same day, the next day or the next 3 days, each receipt covered at most once, observed up to day t |
| Dwell time | `dwell_med`, `dwell_min` | Median and minimum days from a receipt day to the next day with any sending (0 = same day); no value until a sending day is observed |
| Two-hop flow intensity | `up_amt_in`, `down_amt_out` | Window inflow of the accounts that paid the account; window outflow of the accounts it paid |
| Counterparty entropy | `ent_in`, `ent_out` | Entropy of the amount split across senders and across receivers |
| Across windows | `<m>_7d_over_30d` for counts, peers and amounts | 7-day share of the 30-day value |
| History | `days_since_last_tx`, `days_since_last_out`, `days_since_last_in` | Recency of each direction; `n_tx_hist` and `days_since_first_tx` are computed but excluded from the models (`configs/lightgbm.yaml`) |
| Static | `initial_deposit` | Opening balance |

Days are the finest unit AMLSim records, so the plan's sub-day dwell and forwarding horizons become same-day, 1-day and 3-day horizons. The burstiness, rapid-forward, dwell, two-hop and entropy families were added on 2026-11-13 (72 model features; the runs logged before that commit used the 42 features of the other families).

**Transfer-time features** (`src/earlymule/features/transfer_time.py`; for a transfer x on day d, every value uses transfers strictly before x in the order (day, `seq`); the conservative variant cuts at the start of day d). 171 columns, plus two risk columns from daily scores:

| Group | Columns | Definition |
|---|---|---|
| Sender, previous day | `s_<point-in-time feature>`, `s_initial_deposit` | The 72 point-in-time features of the sender at the end of day d − 1 |
| Sender, earlier today | `s_in_amt_today`, `s_in_n_today`, `s_in_new_amt_today`, `s_out_n_today`, `s_out_amt_today` | Received, received from first-time senders, and sent on day d before x |
| Order | `amt`, `amt_over_in_since_last_out`, `amt_over_last_in`, `amt_over_balance`, `amt_over_mean_out`, `amt_over_max_out`, `days_since_last_in`, `tx_since_last_in` | Amount of x and its ratio to what came in since the sender's last outflow, to its last inflow, to its balance just before x (`tx_log.csv` old balance), to its mean and largest earlier outflow; days and transfers since its last inflow |
| Pair | `pair_n_before`, `pair_amt_before`, `first_to_payee`, `reverse_n_before` | Earlier transfers from the sender to the payee, and from the payee to the sender |
| Payee | `r_<point-in-time feature>`, `r_in_n_before`, `r_out_n_before`, `r_in_n_today`, `r_in_amt_today`, `r_out_n_today` | The payee's 72 point-in-time features at the end of day d − 1, its transfer counts before x, and its activity on day d before x |
| Risk | `r_risk`, `hot_in_share_7d` | The payee's daily LightGBM score of day d − 1 (out of fold on train days, `src/earlymule/models/oof_scores.py`); share of the sender's inflow over days d − 7 to d − 1 from accounts in the top 1% of day d − 1's scores |

`s_n_tx_hist`, `s_days_since_first_tx`, `r_n_tx_hist` and `r_days_since_first_tx` are left out of the models, as in the daily model. Columns that lean on the simulator's regularities (new counterparties, amounts near 90% of a receipt, pass-through and rapid-forward) are left out together in the "no shortcuts" variant of `configs/transfer_scoring.yaml`.

**Difficulty so far** (LightGBM, test, mean of 3 seeds, `experiments/experiments.csv`, commit `c62fa61`; early stopping on validation PR-AUC only, patience 1,000 rounds):
- weekly, regular accounts: PR-AUC 0.78 ± 0.02 (random ranking: 0.0006), Recall@100 0.97;
- daily, 10 new accounts alerted per day with a 30-day cooldown (`docs/evaluation_protocol.md`): 76% of mules alerted before their first forwarding (of those that leave a day for it), 96% by their completion day, 65% strictly before it; 30% of alerts land on sources, exits and one-sided hubs of cases. Over all accounts the same budget catches 63% before forwarding.

Weekly scoring is close to its ceiling; daily scoring is where early-detection methods can still be compared.

**Difficulty check** (`reports/difficulty_check.md`, weekly test, regular accounts): static input and activity level alone rank at random (PR-AUC 0.0006 and 0.0008, mule rate 0.0006); the best unlearned rule (distinct payees in the last 7 days) reaches 0.07; LightGBM 0.80. No label leakage was found.

**Confirmation draws** (`docs/evaluation_protocol.md` section 12). Five more AMLSim runs with the main configuration and `random_seed` 1–5 (`80K-earlymule-mule-g1` to `-g5`). Main conclusions come from g1–g3; g4–g5 run LightGBM only. Mules are split by onset day with the same day split; "best single feature" is the highest ROC-AUC of one whole-period activity column (shortcut audit).

| | main | g1 | g2 | g3 | g4 | g5 |
|---|---:|---:|---:|---:|---:|---:|
| Transactions | 1,789,235 | 1,790,258 | 1,789,949 | 1,789,239 | 1,789,416 | 1,790,836 |
| Cases | 500 | 500 | 500 | 500 | 500 | 500 |
| Case members | 3,531 | 3,498 | 3,528 | 3,479 | 3,517 | 3,538 |
| Mules (train / val / test) | 942 (564 / 154 / 224) | 911 (582 / 122 / 207) | 923 (600 / 116 / 207) | 919 (561 / 129 / 229) | 912 (595 / 115 / 202) | 938 (628 / 131 / 179) |
| Cycle / collect-disperse / collect-exit / fan-in-out / relay-chain | 321 / 170 / 150 / 150 / 151 | 286 / 174 / 150 / 150 / 151 | 286 / 181 / 150 / 150 / 156 | 304 / 175 / 150 / 150 / 140 | 294 / 169 / 150 / 150 / 149 | 303 / 171 / 150 / 150 / 164 |
| Best single feature, regular accounts | 0.525 | 0.553 | 0.522 | 0.543 | 0.526 | 0.523 |
| Best single feature, all accounts | 0.918 | 0.920 | 0.918 | 0.919 | 0.917 | 0.916 |
| Illicit transfers without a milestone | 0 | 0 | 0 | 0 | 0 | 0 |
| Processed at commit (clean tree) | `beb2a5d` | `ce5dd39` | `ce5dd39` | `ce5dd39` | `ce5dd39` | `ce5dd39` |

The draws match the main dataset in size, typology mix and shortcut level, so they test the same task on unseen data rather than a harder one.

## 8. Changes from the research plan

| Research plan | This dataset | Reason |
|---|---|---|
| Feature windows 1 h, 24 h, 7 d | 1, 7, 30 days | AMLSim records days, not times (advisor, 2026-11-02) |
| M1–M4 mule typologies | Implemented as layered typologies (section 3) | The original fan-in/fan-out hubs are one-sided and are not mules |
| M5 cycle optional | Included | Already available; 321 mules |
| Cash-out time | Not available | AMLSim records no cash withdrawals |

## 9. Known limitations

1. **Activity shortcut.** Case members are drawn from accounts with regular activity, while most accounts barely transact. Counting normal transfers alone separates mules with ROC-AUC 0.92 over all accounts, but only 0.51 over regular accounts (single-column screening, `reports/difficulty_check.md`); this is why the regular population is the main one. The cause is member selection, not hubs: inside the regular population mules have the same median activity as other accounts (111–114 against 110 normal transfers).
2. **Initial balance follows activity** because of change 5 (ROC-AUC 0.64 over all accounts, 0.50 over regular accounts).
3. **Normal behaviour is very regular.** Normal models pay fixed counterparties on fixed schedules, so "new counterparty" features are strong: 99% of mules meet a new counterparty in the week they start, against 10% of regular accounts. Real customers pay new people more often, so the task is likely easier than in practice. The same regularity sets the level of the transfer-time task: with every shortcut column removed, the timing of a transfer against the account's schedule still catches 98.5% of mules before their first outflow (`docs/evaluation_protocol.md` section 10).
4. **Mule behaviour is clean.** Mules forward exactly 90% (2 of 621 forward less, because a normal transfer took most of their balance), and illicit amounts are smaller than normal ones (median 156 against 550).
5. **Same-day activity.** 174 mules start and finish on one day; scored at the end of the day they cannot be caught before completion. Timestamps carry no time of day, but the execution order within a day is known: `tx_log.csv` lists transfers in the order the simulator ran them, and each transfer's old balance equals the new balance of the account's previous transfer in that order for all 3,546,910 consecutive pairs, 954,012 of them on the same day (`python -m earlymule.data.intraday_order`, 2026-11-15). `tran_id` is that row number (the 10K run drops one duplicated log row, tran_id 49053). End-of-day scoring does not use the order, so no reported number changes; scoring a transfer before it is executed can.
6. **One case per mule.** No account is reused across cases, so recruitment and repeated use over weeks are not represented.
7. **Small test set.** About 220 mules in the test period; 95% case-bootstrap intervals are about ±0.05 on weekly PR-AUC and ±0.07 on detection before forwarding.

## 10. Decisions

1. **Main early-detection target**: detection before the first illicit outflow, with detection before and by completion still reported. This changes the research plan's definition, so it was sent to the advisor for confirmation on 2026-11-09.
2. **Sources, exits and one-sided hubs of cases**: negatives in the main results, because a bank does not know which accounts belong to a case. They take about 30% of daily alerts, so results without them are reported alongside.
3. **Regular-population threshold**: at least 20 transfers up to the scoring day, because over all accounts activity alone separates mules (section 9, item 1). All-account results are reported alongside.
4. **Cycle initiators** (40 accounts that send before they receive): kept as mules, because they receive and forward within the case as the agreed definition requires; reported separately, since they cannot be caught before forwarding.
5. **More realistic data** is left for the evaluation phase (levels in section 12): a harder version with noisy normal behaviour (occasional new counterparties), legitimate pass-through accounts, mules with variable forwarding and amounts, and mules reused across cases over several weeks.

## 11. Reproduce

In WSL, AMLSim environment, in `AMLSim/` (after `mvn -q compile`):

```bash
python scripts/transaction_graph_generator.py conf_80K-earlymule-mule.json
bash scripts/run_AMLSim.sh conf_80K-earlymule-mule.json
python scripts/convert_logs.py conf_80K-earlymule-mule.json
```

In the repo root, `earlymule` environment (`configs/paths.yaml` selects the dataset):

```bash
python -m earlymule.data.ground_truth          # ground truth table
python -m earlymule.data.ground_truth_audit    # label checks
python -m earlymule.data.shortcut_audit        # single-feature shortcut screening
python -m earlymule.models.tabular --seed 0    # weekly LightGBM
python -m earlymule.models.daily_scoring --seed 0   # daily scoring and early detection
python -m earlymule.evaluation.summarize_runs  # mean and sd over seeds
```

Related records: `reports/ground_truth_check.md`, `reports/column_classification.md`, `AMLSim/EARLYMULE-TG.md`.

## 12. Harder data (draft, fixed before generation)

**Summary.** Decision 5 turned into two pre-registered levels, moderate and hard, one AMLSim run each (protocol section 12). Each level weakens the four simulator shortcuts of section 9 (items 3 and 4) and the blind spot of the error analysis (mules paid by a partner they already knew). All other settings stay as for `80K-earlymule-mule`. The numbers below are frozen at a tag before either level is generated. A level is regenerated only if its measured value misses the target (check table below), and that happens before any model is trained on it. Status: draft until the advisor's reply on the harder data; her answer may change the levels, not the procedure.

**Unchanged.** Population size and blocks, the 24,000 normal models, the seven case typologies and their counts, the 720-day horizon, the 60/15/25 time split, the regular-account threshold, the alert budget and cooldown, the label (section 4) and the ground-truth columns (section 5).

| Change | What it fixes | Main dataset (measured) | Moderate | Hard |
|---|---|---|---|---|
| 1. A share of normal transfers goes to an account drawn from the main accounts of the normal models instead of the scheduled partner (`earlymule.new_partner_share` in conf.json); timing, amount and volume stay as scheduled | New-partner features separate mules because normal behaviour has fixed partners (section 9, item 3) | 17.4% of regular account-days have a new partner in the previous 7 days (15.3% on the 10K run) | Share 0.13: 39.5% on the 10K test run | Share 0.55: 79.6% on the 10K test run |
| 2. Legitimate pass-through accounts: a new normal model where 3–8 senders pay one account, which sends 70–95% on to 1–3 receivers within 0–2 days, repeated every 7–30 days until the simulation ends; written as a `pass_through` alert that is never SAR and is dropped when the ground truth is read | Forwarding most of the inflow within days is unique to mules | 0 such accounts | 1,000 accounts (about the number of mules) | 2,500 accounts |
| 3a. Forwarded share drawn per mule (margin of `LayeredMuleTypology`) | Mules forward exactly 90% (section 9, item 4) | 99.7% of mules forward 89–91% | Margin uniform 5–40%: forward 60–95% | Margin uniform 5–70%: forward 30–95% |
| 3b. Source amounts in the normal range | Illicit amounts are smaller than normal ones (median 156 against 550) | 100–200 per source transfer | 100–1,000 | 100–1,000 |
| 4a. Grooming: 1–3 normal-looking transfers from one of the case's sources to the mule in the 30 days before onset | Mules paid by a known partner are the blind spot (39% and 52% caught, against 90%) | 14% of counted mules on G1–G3 (69 of 491) have a known upstream partner, by chance | 40% of mules | 80% of mules |
| 4b. Reuse: a mule joins a second case 7–30 days after its first case completes | One case per mule (section 9, item 6) | 0% | 10% of mules | 25% of mules |

The new-partner target is measured as in `reports/post_run_eda.md` finding 7: the share of regular account-days whose previous 7 days include a transfer with a counterparty the account had never transacted with (17.4% on the main dataset). Change 1 redirects existing transfers rather than adding new ones: added one-off transfers at 0.5 or 1.5 a week (the first draft) would also wake the accounts without normal activity and multiply the data several times (2.1 million transfers instead of 0.24 million on the 10K run), and the regular population with it. With the share at 0 the simulator writes the same transfers as before (checked on the 10K run, 2026-11-30 and 2026-12-10). The receiver is drawn from the main accounts of the normal models (14,251 on the main dataset, all regular). The first 80K runs drew it from all accounts: dormant accounts then received enough transfers to join the regular population without sending (15.4K to 26.9K regular accounts on the hard level, 26% of them with fewer than 5 outgoing transfers), and the outgoing count alone separated mules (ROC-AUC 0.60 against 0.50 on the main dataset). Both levels were regenerated with the narrower pool and the share recalibrated (2026-12-10) before any model was trained.

Dwell (0–2 days per transfer) is not changed: longer waits would give a model more days before forwarding and make the task easier, not harder.

**Parameters (fixed 2026-12-01, calibrated on 10K runs).** `AMLSim/conf_80K-harder-<level>.json` and `paramFiles/80K-harder-<level>/alertPatterns.csv`, otherwise the main configuration with the same random seed. Moderate / hard: `new_partner_share` 0.13 / 0.55 (0.2 / 0.7 before the pool change); pass-through accounts 1,000 / 2,500 (5–12 accounts, margin 5–30%, repeat every 7–30 days, 1–3-day source window, dwell 0–2); mule margin 5–40% / 5–70%; amounts 100–1,000 for every laundering typology; `groom_share` 0.3 / 0.8 and `reuse_share` 0.13 / 0.35, with 7–30 days between a reused mule's cases. The grooming and reuse shares differ from the targets because they act on picks, not on the measured shares: chance already gives some mules a known upstream partner, second cases bring new mules of their own, and second cases are groomed too. On the 10K calibration runs these values gave, moderate / hard: new partner 0.39 / 0.75, known upstream partner 0.38 / 0.78, reused mules 0.10–0.14 / 0.24; the 10K runs hold only 20 to 80 reused mules, so the 80K runs are checked against the targets again (`python -m earlymule.analysis.harder_targets`). The first 80K hard run (`reuse_share` 0.5) gave 31.2% reused mules, 24.8% above the target, so the hard level was regenerated with 0.35 before any model was trained (2026-12-08): the generator alone at 0.38 / 0.40 / 0.42 gave 26.5% / 27.7% / 28.4%, and 0.35 is the linear extrapolation to 25%.

**Measured on the 80K levels (2026-12-10, after the pool fix; `reports/figures/harder_targets/`).** Moderate / hard: new partner 39.1% / 74.9%; pass-through accounts 1,000 / 2,500, forwarding 71–94% (5th to 95th percentile) within 0–2 days; mules forward 62–93% / 34–92%; median illicit amount 480 / 445 against 550 for normal transfers; known upstream partner 37.1% / 79.5%; reused mules 10.2% / 24.9%. Every target is within 20% of its level's value. Label audit: 1,006 / 1,137 positive accounts, no missing milestone. Regular accounts: 15,416 on the main dataset, 15,355 / 19,525 on the levels. Single-feature ROC-AUC of the whole-period counts on regular accounts, counted on every transfer as a model sees them: distinct receivers 0.646 on the main dataset, 0.550 / 0.638; distinct senders 0.673, 0.573 / 0.662; outgoing transfers 0.47 / 0.46 on the levels. The shortcut audit counts non-SAR transfers only, so its `normal_out` (0.35 on moderate) reflects the pass-through accounts, which send many legitimate transfers; without them it is 0.54.

**Label for reused mules.** A reused mule has one ground-truth row per case. It stays a mule between its cases, so it is positive from its first onset to its last completion, and early detection is counted on its first case (`earlymule.data.ground_truth.mule_table`, used by `load_inputs` and the label-scarcity case map; on the main dataset it gives the same 942 mules as before). Label scarcity keeps or drops a reused mule with its first case. The transfer-time task's out-of-fold folds need one case per account, so that task does not run on these data.

**Checks after generation, before any model** (`ground_truth_audit`, `shortcut_audit`, and a new script for the targets):
- Each target of the table, measured on the generated data, within 20% (relative) of its level's value.
- The single-feature shortcut table of `reports/post_run_eda.md` (finding 7) and the best single-feature ROC-AUC on regular accounts, for both levels next to the main dataset; the new-partner gap and the forwarded-share gap must shrink from main to moderate to hard.
- No missing milestone, as for the draws (section 7).

**Implementation.** First in AMLSim: changes 1 and 2 in the generator and as a new normal model, 3a and 3b in `alertPatterns.csv` and `LayeredMuleTypology`, 4a and 4b in the generator, each marked `EarlyMule-TG:` and logged in `AMLSim/EARLYMULE-TG.md`. Timebox: 5 sessions. If it overruns, the changes are applied by a Python injector on the AMLSim output instead. That breaks the balance log, so the transfer-time task does not run on these data, and the thesis says so.

**Runs.** The core model set with three seeds on each level; 5% and 25% of labelled cases on the moderate level. All comparisons on these data are descriptive (protocol section 12, item 7).

## 13. Irregular payment schedule (2027-01-02)

**Summary.** The two harder levels with one more change: recurring normal payments no longer come exactly every 7 days. The reason, found after the third confirmation round, is in `reports/schedule_regularity.md`: on a fixed schedule the payment to a mule shows in the sender's own weekly count.

| Item | Value |
|---|---|
| Datasets | `80K-irregular-moderate`, `80K-irregular-hard`: section 12 levels, same seed and cases, for development |
| Change | Gaps between the payments of a recurring normal model follow a Weibull distribution with a mean of 7 days and shape 0.75 (`schedule_shape`, `AMLSim/EARLYMULE-TG.md` section 10) |
| Unchanged | Population, partners, amounts, redirected share, pass-through groups, laundering cases, splits, label |
| Targets | The targets of section 12 within 20% of the level with the fixed schedule, measured before any model |
| Regularity | At most half of the weeks with the account's usual number of payments; ROC-AUC of the off-schedule count below 0.6 (`analysis.schedule_regularity`) |
| Export | Finished mules stay in the train rows without a label; lagged features for 7 and 30 days |
