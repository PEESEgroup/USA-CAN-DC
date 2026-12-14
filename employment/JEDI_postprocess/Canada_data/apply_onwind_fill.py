"""One-time migration: copy the StatCan-filled onwind_multipliers/onwind_household_exp
values from each province's can_source_data/filled/<abbr>/CA_<abbr>_filled_preview.xlsx
into the live Canada_data/CA_<abbr>.xlsx, leaving every other sheet untouched.

Companion to add_onwind_economic_sheets.py (which created the two blank sheets) and
can_source_data/build_canada_statcan_fill.py --write-workbook (which computed the
values into the preview copies). Run after both, before merge_canada_into_jedi.py.
"""

from __future__ import annotations

from canada_workbook_utils import CANADA_DATA_DIR, load_workbook

PREVIEW_DIR = CANADA_DATA_DIR / "can_source_data" / "filled"
SHEETS = ("onwind_multipliers", "onwind_household_exp")


def main() -> None:
    for path in sorted(CANADA_DATA_DIR.glob("CA_*.xlsx")):
        abbr = path.stem.removeprefix("CA_")
        preview_path = PREVIEW_DIR / abbr / f"CA_{abbr}_filled_preview.xlsx"
        if not preview_path.exists():
            print(f"skip {path.name}: no preview at {preview_path}")
            continue

        preview_wb = load_workbook(preview_path, read_only=True)
        live_wb = load_workbook(path, read_only=False)

        copied = 0
        missing = []
        for sheet_name in SHEETS:
            preview_ws = preview_wb[sheet_name]
            live_ws = live_wb[sheet_name]
            for row in range(2, live_ws.max_row + 1):
                value = preview_ws.cell(row, 2).value
                if value is None:
                    missing.append((sheet_name, row, live_ws.cell(row, 1).value))
                    continue
                live_ws.cell(row, 2).value = value
                copied += 1

        if missing:
            raise ValueError(f"{path.name}: {len(missing)} rows still blank after fill: {missing[:5]}")

        live_wb.save(path)
        live_wb.close()
        preview_wb.close()
        print(f"updated {path.name}: copied {copied} values across {SHEETS}")


if __name__ == "__main__":
    main()
