# Regular payment schedules and the model that reads the senders

2027-01-02. `python -m earlymule.analysis.schedule_regularity --datasets <run> ...`, training days only (0 to 431). Numbers in `figures/schedule_regularity/`.

## Summary

The third confirmation round showed that a model that reads the senders of an account alerts mules much earlier (protocol section 14). A review of that result found that part of the lead can come from the simulator: normal accounts pay on an exact 7-day schedule, so the extra payment to a mule stands out in the sender's own counts. A stand-in experiment puts that part at about half of the gain on the moderate level. The simulator now has an irregular schedule, and the models are compared again on data generated with it.

## How it was found

| Step | What was done | What it showed |
|---|---|---|
| 1 | Third confirmation round, eight new draws (2027-01-02, 12:12) | New model +34.7 and +24.7 points over the previous one, +40.4 and +19.7 over LightGBM |
| 2 | Attempt to improve the role transition: change of role of the senders over 7 and 30 days, LightGBM stand-in on training days | Large gain over the sender's present state (+8.5 and +6.7 points) |
| 3 | Critical review of step 2 before building it | The sender's "change" is mostly the payment to the mule itself, visible because all other payments are on schedule |
| 4 | Own check with the senders' counts recomputed (table below) | Confirmed in part: the gain shrinks on the moderate level but does not disappear |
| 5 | Measurement of the schedule on every dataset | 93% to 100% of the weeks have the account's usual number of payments |
| 6 | Irregular schedule in the simulator, small test run | The trace disappears: ROC-AUC 0.93 before, 0.51 after |

The problem was found after the third round was read, so that round keeps its pre-registered verdicts and this report is added to them.

## Findings

1. **Normal payments are almost perfectly regular.** Senders with at least 20 payments:

| Dataset | Weeks with the account's usual number of payments | Variation of the gaps between payments, median account |
|---|---:|---:|
| Main | 99.6% | 0.00 |
| Moderate | 95.4% | 0.10 |
| Hard | 93.4% | 0.13 |
| Irregular schedule, 10K test | 38.7% | 1.23 |

   A Poisson process has a variation of 1. Transfers of about 24,000 users of a community currency in Kenya are described with a Weibull distribution of shape 0.75, which is burstier than Poisson (Mattsson et al., 2026, arXiv 2602.20713).

2. **One extra payment is visible.** The harder levels redirect a scheduled payment to a new partner instead of adding one, so the sender's count stays the same. A laundering payment is added on top. The sender's 7-day count minus 7/30 of its 30-day count separates payments to mules before their first outflow from payments between accounts outside every case:

| Dataset | Payment counted (ROC-AUC) | Payment to the same receiver not counted |
|---|---:|---:|
| Main | 0.998 | 0.813 |
| Moderate | 0.961 | 0.839 |
| Hard | 0.918 | 0.893 |
| Irregular schedule, 10K test | 0.512 | 0.521 |

   Without the payment itself a signal remains on the fixed schedule, because a source pays several accounts of its case.

3. **Effect on early detection, stand-in.** LightGBM with the 72 features of the account plus the counts and amounts of its latest senders, fitted on days 60 to 289 and evaluated on days 330 to 431 of the training period. Share of mules alerted before their first illicit outflow, 10 alerts a day, mean of three seeds:

| Information about the senders | Moderate (110 mules) | Hard (85 mules) |
|---|---:|---:|
| None | 21.2% | 21.6% |
| As they are | 59.1% | 31.0% |
| Without their payments to the scored account | 53.0% | 33.3% |
| After dropping 20% of the normal transfers at random | 48.5% | 29.0% |
| Both | 39.7% | 30.6% |

   With both removed, the lead over no sender information is +20.0, +21.8 and +13.6 points on the moderate level, every interval above 0, and +4.7, +10.6 and +11.8 on the hard level, where one interval includes 0. The stand-in is not the trained model, and only the sender features were made irregular, so these numbers show that the question is real and not how large the effect is.

4. **The change of role of the senders is not separate evidence.** On the moderate level, the contrast between two windows of the same day gives the same result as the change over 7 and 30 days (59.1% against 58.8%).

## What changed

- **Simulator:** `schedule_shape` in the AMLSim fork (`AMLSim/EARLYMULE-TG.md` section 10). The gaps between normal payments follow a Weibull distribution with the same mean as before; volume changes by less than 1%.
- **Datasets:** `80K-irregular-moderate` and `80K-irregular-hard`, the harder levels with shape 0.75 (`docs/data_spec.md` section 13). They are for development; any claim is confirmed on draws generated after the models are fixed.
- **Export:** finished mules now stay in the train rows without a label. They were missing there and present in validation and test, so a sender could be "unknown" in training only because it was a mule that had finished.

## Limits

- The shape 0.75 comes from a community currency, not from a bank. Bank accounts also have standing orders, which are regular, so real data probably lie between the two schedules.
- The stand-in experiment was designed after the problem was seen. It is descriptive.
