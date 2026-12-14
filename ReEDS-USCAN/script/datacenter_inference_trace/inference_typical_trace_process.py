"""Extract weekday and weekend inference traces from the supplied Excel workbook.

The script writes one plot-ready CSV file per day type to ``data/``.  Keeping this
step separate from plotting makes the plotted inputs explicit and reproducible.
"""

from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent
INPUT_FILE = ROOT / "inference_typical_trace.xlsx"
OUTPUT_DIR = ROOT / "data"
SHEET_NAME = "inference_typical_trace"
DAY_TYPES = ("weekday", "weekend")


def read_day_type_blocks(path: Path) -> dict[str, pd.DataFrame]:
    """Read the two day-type blocks in the worksheet and validate their totals."""
    raw = pd.read_excel(path, sheet_name=SHEET_NAME)
    blocks: dict[str, pd.DataFrame] = {}

    for day_type, columns in {
        "weekday": ["day_type", "h.1", "conversation", "coding", "combined"],
        "weekend": ["day_type.1", "h.2", "conversation.1", "coding.1", "combined.1"],
    }.items():
        block = raw.loc[:, columns].copy()
        block.columns = ["day_type", "hour", "conversation", "coding", "combined"]
        block = block.dropna(subset=["hour"]).sort_values("hour").reset_index(drop=True)
        block["hour"] = block["hour"].astype(int)
        block["day_type"] = block["day_type"].fillna(day_type)

        if not block["day_type"].eq(day_type).all():
            raise ValueError(f"Unexpected day_type values in the {day_type!r} block.")
        if block["hour"].tolist() != list(range(24)):
            raise ValueError(f"The {day_type!r} block must contain each hour from 0 to 23.")
        if not (block["conversation"] + block["coding"]).round(10).eq(
            block["combined"].round(10)
        ).all():
            raise ValueError(f"Component values do not sum to combined for {day_type!r}.")

        blocks[day_type] = block

    return blocks


def main() -> None:
    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"Input workbook not found: {INPUT_FILE}")

    OUTPUT_DIR.mkdir(exist_ok=True)
    for day_type, data in read_day_type_blocks(INPUT_FILE).items():
        output_file = OUTPUT_DIR / f"inference_typical_trace_{day_type}.csv"
        data.to_csv(output_file, index=False, float_format="%.9f")
        print(f"Wrote {output_file}")


if __name__ == "__main__":
    main()
