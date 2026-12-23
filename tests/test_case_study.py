"""Tests for the case-study selection: the rules pick the intended accounts and break ties by acct_id."""

import pandas as pd

from earlymule.analysis.case_study import pick_cases


def test_cases_follow_the_rules():
    """One account fits each mule rule best; false alarms need every run of both models on the same day."""
    hits = pd.DataFrame({"Role transition": [3, 3, 3, 0, 0, 0], "LightGBM": [3, 3, 0, 0, 0, 0], "TGN + features": [3, 3, 1, 0, 0, 0],
                         "GraphSAGE": [3, 3, 2, 0, 0, 0], "typology": ["cycle", "relay", "exit", "relay", "relay", "cycle"],
                         "known": [False, False, True, True, True, False], "first_illicit_outflow_day": [9.0, 8.0, 7.0, 6.0, 5.0, 4.0]},
                        index=[1, 2, 3, 5, 4, 6])
    runs = [(r, s) for r in ("Role transition", "LightGBM") for s in range(3)]
    rows = [(20, 50, "ordinary account", *r) for r in runs] + [(21, 51, "ordinary account", *r) for r in runs * 1]
    rows += [(21, 90, "ordinary account", "LightGBM", 0)] + [(30, 60, "member destination, during case", *r) for r in runs[:5]]
    rows += [(31, 61, "member destination, during case", *r) for r in runs]
    alerts = pd.DataFrame(rows, columns=["acct_id", "snapshot", "kind", "run", "seed"])
    assert pick_cases(hits, alerts) == {
        "Typical catch": (2, 7), "Timely with the role transition only": (3, 6), "Missed, known partner": (4, 4),
        "Missed, new partner": (6, 3), "False alarm, ordinary account": (21, 51), "False alarm, destination of a case": (31, 61)}
