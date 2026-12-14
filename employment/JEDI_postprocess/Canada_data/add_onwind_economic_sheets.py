"""One-time migration: append blank onwind_multipliers/onwind_household_exp template
sheets to every existing CA_*.xlsx, preserving all other sheets (including the already
StatCan-filled standard_multipliers/pv_multipliers/etc. and the transmission_wages/
provincial_wage_index sheets added later by Canada_data_patch) untouched.

Not part of the regular build flow -- build_canada_templates.py's main() already emits
these two sheets for a from-scratch template, but re-running it against the live
Canada_data/CA_*.xlsx directory would discard their already-verified StatCan fills and
the Canada_data_patch-added sheets. Run this once, then fill the two new sheets with
`build_canada_statcan_fill.py --all-provinces --write-workbook --output-audit` followed
by `apply_onwind_fill.py` (copies the preview values into the live templates).
"""

from __future__ import annotations

from canada_workbook_utils import CANADA_DATA_DIR, extract_family_row_specs, load_workbook
from build_canada_templates import write_template_data_sheet


def main() -> None:
    family_specs = extract_family_row_specs()
    onwind_specs = family_specs["onwind"]

    for path in sorted(CANADA_DATA_DIR.glob("CA_*.xlsx")):
        wb = load_workbook(path, read_only=False)
        if "onwind_multipliers" in wb.sheetnames or "onwind_household_exp" in wb.sheetnames:
            print(f"skip {path.name}: onwind economic sheets already present")
            wb.close()
            continue
        mult_ws = wb.create_sheet("onwind_multipliers")
        write_template_data_sheet(mult_ws, onwind_specs["onwind_multipliers"], with_values=False)
        household_ws = wb.create_sheet("onwind_household_exp")
        write_template_data_sheet(household_ws, onwind_specs["onwind_household_exp"], with_values=False)
        wb.save(path)
        wb.close()
        print(f"updated {path.name}: added onwind_multipliers ({len(onwind_specs['onwind_multipliers'])} rows), "
              f"onwind_household_exp ({len(onwind_specs['onwind_household_exp'])} rows)")


if __name__ == "__main__":
    main()
