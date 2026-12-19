import numpy as np
import pandas as pd

from dmalgos.preparation import MONTHLY_MEASURES, prepare


def make_records():
    records = pd.DataFrame({
        "PURCHASED_DEVICE": ["X1_ACME PHONE 5 BLACK", "X2_OTHER ONE", None],
        "DEVICE_VALUE": [100.0, 200.0, 300.0],
        "PREVIOUS_DEVICE_MODEL": ["M", "M", "M"],
        "PREVIOUS_DEVICE_BRAND": ["B", "B", "B"],
        "LAST_DEVICE_CHANGE": [20190101.0, 20190201.0, 20190301.0],
        "LINE_ACTIVATION_DATE": [20180101.0, np.nan, 20180101.0],
    })
    for measure in MONTHLY_MEASURES:
        for month in range(1, 7):
            records[f"{measure}_MONTH_{month}"] = [float(month), np.nan, 1.0]
    return records


def test_prepare():
    raw = make_records()
    result = prepare(raw)
    assert len(result) == 2  # the row without a device is dropped
    assert list(result["BILLING_MEAN"]) == [3.5, 0]
    assert list(result["BILLING_RANGE"]) == [5, 0]
    assert list(result["PURCHASED_DEVICE_CODE"]) == ["X1", "X2"]
    assert list(result["PURCHASED_DEVICE_MANUFACTURER"]) == ["ACME", "OTHER"]
    assert list(result["PURCHASED_DEVICE_MODEL"]) == ["PHONE 5 BLACK", "ONE"]
    # Reference date: 1 February 2019 + 30 days.
    assert list(result["DURATION_LINE"]) == [426, 30]
    assert raw["BILLING_MONTH_1"].isna().sum() == 1  # the input is not modified
