import numpy as np
import pandas as pd

from rul.alerts import choose_threshold, evaluate_rule, first_alert, sweep_thresholds
from rul.metrics import nasa_score, rmse


def test_rmse():
    assert rmse([0, 0], [3, 4]) == np.sqrt(12.5)


def test_nasa_score_penalises_late_more_than_early():
    late = nasa_score([50], [60])    # predicted 10 cycles too late
    early = nasa_score([50], [40])   # predicted 10 cycles too early
    assert late > early > 0
    assert nasa_score([50], [50]) == 0


def _toy():
    cycles = np.arange(1, 101)
    truth = pd.DataFrame({"unit": 1, "cycle": cycles, "rul_true": 100 - cycles})
    pred = truth.assign(rul_pred=truth["rul_true"].astype(float))
    return truth, pred


def test_first_alert_with_persistence():
    pred = pd.DataFrame({"unit": 1, "cycle": range(1, 8), "rul_pred": [50, 20, 50, 20, 20, 20, 10]})
    assert first_alert(pred, 30, persistence=1)["alert_cycle"].iloc[0] == 2
    assert first_alert(pred, 30, persistence=3)["alert_cycle"].iloc[0] == 6  # cycles 4,5,6


def test_rule_lead_time_and_choice():
    truth, pred = _toy()
    summary, detail = evaluate_rule(pred, truth, threshold=30, persistence=1, min_lead=10, max_lead=60)
    assert detail["lead_time"].iloc[0] == 30 and summary["on_time_rate"] == 1.0
    sweep = sweep_thresholds(pred, truth, [5, 30, 80], 1, 10, 60)
    assert choose_threshold(sweep) == 30  # 5 is too late, 80 too early


def test_choose_threshold_takes_middle_of_plateau():
    truth, pred = _toy()
    sweep = sweep_thresholds(pred, truth, [5, 15, 25, 35, 45, 80], 1, 10, 60)
    assert choose_threshold(sweep) == 25  # 15..45 all on time -> middle
