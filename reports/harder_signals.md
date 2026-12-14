# Signals left on the harder data

2026-12-14. `python -m earlymule.analysis.harder_signals --dataset <run> --model <model.txt> --scores <scores_test.parquet>`, with the seed-0 LightGBM of each dataset (`lgbm_abl_full` on the main dataset, `lgbm_full` on the levels, Kaggle outputs). Tables in `figures/harder_signals/`.

## Summary

Early detection falls from about 80% on the main dataset to under 20% on both harder levels (protocol section 12). The inflow signals that drive it are still there at the decision point, only slightly weaker; what changes is how many legitimate accounts look the same on the same day. On the harder levels the missed mules rank in the hundreds, below accounts of the legitimate pass-through groups.

## Findings

1. **The inflow signals survive.** At the decision point (end of the day before the first illicit outflow), against 20 random regular accounts outside every case per mule on the same days, the best single features are the same family as on the main dataset: the share and number of inflows from new partners in 7 and 30 days, the 7-to-30-day inflow ratio and the days since the last inflow. Best single-feature separation 0.86 on the main dataset, 0.80 on the moderate level and 0.78 on the hard level, as ROC-AUC or its mirror for features lower in mules (`*_univariate.csv`).

| Dataset | Mules at the decision point | Best single feature | ROC-AUC |
|---|---|---|---|
| Main | 807 | new_share_in_7d | 0.860 |
| Moderate | 868 | days_since_last_in (lower in mules) | 0.800 |
| Hard | 823 | days_since_last_in (lower in mules) | 0.783 |

2. **The mule's daily rank collapses.** On its decision day a test mule is in the top 10 of the LightGBM scores for 40% of mules on the main dataset and 6% on both levels. The median rank is 18 on the main dataset, 596 (moderate) and 958 (hard) among about 15,000 to 18,000 scored accounts (`*_outranked.csv`).

3. **Who outranks the missed mules.** Median number of accounts scored above a missed mule on its decision day:

| Group | Main | Moderate | Hard |
|---|---|---|---|
| Middle accounts of pass-through groups | 0 | 63 | 117 |
| Other accounts of pass-through groups (senders, receivers) | 0 | 401 | 897 |
| Mules active that day | 5 | 6 | 10 |
| Other case members | 44 | 120 | 161 |
| Every other account | 61 | 109 | 0 |

The pass-through groups recruit their senders and receivers from all accounts: 8,553 accounts on the moderate level and 21,252 on the hard level, so 55% and 83% of the regular accounts belong to one. Their receivers get money from partners who did not pay them the week before, and their middles forward most of it within days, which is the mule pattern the features describe.

4. **Mules against pass-through middles.** The features that still separate the two are the share of inflow from new partners over 30 days (ROC-AUC 0.79 on both levels) and the forwarded share over 3 days (0.20 to 0.25: middles forward more than mules) (`*_pass_through.csv`). Pass-through groups repeat with the same members every 7 to 30 days, so their partners are known over a longer history; a mule's case partners mostly are not.

5. **What the model leans on.** Mean |SHAP| on the mule rows: on the main dataset `new_share_in_7d` alone carries 24% of the attribution; on the moderate level `days_since_last_in` leads with 13% and no feature exceeds it; on the hard level `n_in_30d` (10%) and `new_share_in_30d` (9%) lead (`*_shap.csv`). The model spreads over weaker inflow features once the 7-day novelty signal is shared by normal accounts.

## What this suggests

- Partner history longer than the 30-day windows: a partner first seen ever, against one seen in a recurring pattern, would separate a case partner from a recurring pass-through partner (finding 4).
- Counterparty features: whether the accounts paying an account are themselves paying several fresh accounts at once, as a case source does, or one middle on a schedule, as a pass-through sender does. This is two-hop graph information the features do not hold and the graph models have not turned into better ranking so far.
