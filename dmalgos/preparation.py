"""Cleaning and feature engineering for a table of mobile-phone contracts."""

from __future__ import annotations

import pandas as pd

MONTHLY_MEASURES = ("DATA_TRAFFIC", "VOICE_TRAFFIC", "BILLING", "DEVICE_COST")
REQUIRED = ["PURCHASED_DEVICE", "DEVICE_VALUE", "PREVIOUS_DEVICE_MODEL", "PREVIOUS_DEVICE_BRAND"]


def _months(measure: str) -> list[str]:
    return [f"{measure}_MONTH_{month}" for month in range(1, 7)]


def _to_date(column: pd.Series) -> pd.Series:
    """Convert YYYYMMDD numbers (stored as floats because of gaps) to dates."""
    return pd.to_datetime(column.astype("Int64").astype("string"), format="%Y%m%d")


def handle_missing(records: pd.DataFrame) -> pd.DataFrame:
    """Drop unusable rows and impute the remaining gaps.

    Rows without device information are dropped. Missing monthly measures mean
    "no activity" and become 0. A missing activation date falls back to the
    date of the last device change.
    """
    records = records.dropna(subset=REQUIRED)
    records = records.fillna({c: 0 for m in MONTHLY_MEASURES for c in _months(m)})
    activation = records["LINE_ACTIVATION_DATE"].fillna(records["LAST_DEVICE_CHANGE"])
    return records.assign(LINE_ACTIVATION_DATE=activation)


def add_monthly_aggregates(records: pd.DataFrame) -> pd.DataFrame:
    """Summarise each six-month series by its mean, maximum, minimum and range."""
    new = {}
    for measure in MONTHLY_MEASURES:
        series = records[_months(measure)]
        new[f"{measure}_MEAN"] = series.mean(axis=1)
        new[f"{measure}_MAX"] = series.max(axis=1)
        new[f"{measure}_MIN"] = series.min(axis=1)
        new[f"{measure}_RANGE"] = new[f"{measure}_MAX"] - new[f"{measure}_MIN"]
    return records.assign(**new)


def add_line_age(records: pd.DataFrame, margin_days: int = 30) -> pd.DataFrame:
    """Recompute the age of the line in days.

    The reference date is `margin_days` after the last device change in the data.
    """
    last_change = _to_date(records["LAST_DEVICE_CHANGE"])
    activated = _to_date(records["LINE_ACTIVATION_DATE"])
    now = last_change.max() + pd.Timedelta(days=margin_days)
    return records.assign(DURATION_LINE=(now - activated).dt.days)


def split_device_name(records: pd.DataFrame) -> pd.DataFrame:
    """Split "CODE_MANUFACTURER MODEL ..." into three separate columns."""
    parts = records["PURCHASED_DEVICE"].str.extract(r"^([^_]*)_(\S+)\s*(.*)$")
    return records.assign(
        PURCHASED_DEVICE_CODE=parts[0],
        PURCHASED_DEVICE_MANUFACTURER=parts[1],
        PURCHASED_DEVICE_MODEL=parts[2],
    )


def prepare(records: pd.DataFrame) -> pd.DataFrame:
    """Run the whole preparation pipeline."""
    return split_device_name(add_line_age(add_monthly_aggregates(handle_missing(records))))
