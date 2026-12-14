"""Create local-time weekday and Saturday curves from the shifted Fig. 2 data."""

from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "output"
SOURCE = OUTPUT / "DynamoLLM_Fig2_combined_hourly.csv"
VALUE_COLUMNS = [
    "coding_normalized_tps",
    "conversation_normalized_tps",
    "combined_normalized_tps",
]


def with_local_hour(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    result["local_hour"] = result["hour"] % 24
    return result


def main() -> None:
    data = pd.read_csv(SOURCE)
    required = {"hour", *VALUE_COLUMNS, "local_utc_offset_hours"}
    if len(data) != 168 or not required.issubset(data.columns):
        raise ValueError("Expected the 168-hour, time-shifted combined Fig. 2 CSV.")
    if data["local_utc_offset_hours"].nunique() != 1:
        raise ValueError("The source CSV must use one consistent local UTC offset.")

    data = with_local_hour(data)
    # Local Monday-Friday: hours 0--119 after the already-applied timezone shift.
    weekday = data[data["hour"] < 5 * 24]
    weekday_curve = weekday.groupby("local_hour", as_index=False)[VALUE_COLUMNS].mean()
    weekday_curve.insert(0, "day_type", "weekday_mean_mon_fri")

    # Local Saturday: hours 120--143. This is retained rather than averaged.
    saturday = data[(data["hour"] >= 5 * 24) & (data["hour"] < 6 * 24)]
    holiday_curve = saturday[["local_hour", *VALUE_COLUMNS]].copy()
    holiday_curve.insert(0, "day_type", "saturday")

    if len(weekday_curve) != 24 or len(holiday_curve) != 24:
        raise ValueError("Expected exactly 24 local-hour values in each output curve.")
    weekday_curve.to_csv(OUTPUT / "DynamoLLM_Fig2_typical_weekday_curve.csv", index=False, float_format="%.6f")
    holiday_curve.to_csv(OUTPUT / "DynamoLLM_Fig2_typical_saturday_curve.csv", index=False, float_format="%.6f")

    print("weekday rows:", len(weekday_curve), "saturday rows:", len(holiday_curve))
    print("timezone offset:", int(data["local_utc_offset_hours"].iloc[0]))


if __name__ == "__main__":
    main()
