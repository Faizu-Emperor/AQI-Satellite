import numpy as np

from aqi.eval.metrics import category_accuracy, regression_metrics, within_one_category_accuracy


def test_category_metrics_perfect_and_near():
    y = np.array([10.0, 40.0, 100.0])
    assert category_accuracy(y, y) == 1.0
    # 40 -> Satisfactory;预测 35 also Satisfactory
    assert category_accuracy(np.array([40.0]), np.array([35.0])) == 1.0
    # 40 vs 65 (Moderate) is within one category
    assert within_one_category_accuracy(np.array([40.0]), np.array([65.0])) == 1.0


def test_regression_metrics_keys():
    y = np.array([1.0, 2.0, 3.0])
    pred = np.array([1.1, 1.9, 3.2])
    m = regression_metrics(y, pred)
    assert m["rmse"] >= 0
    assert "within_1_category_accuracy" in m