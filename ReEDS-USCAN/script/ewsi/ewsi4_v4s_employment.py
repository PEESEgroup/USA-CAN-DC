"""EWSI4 V4 sensitivities: employment post-processing of one finished EWSI4V4S case, exactly as for V4
(ewsi4_v4_employment.py: V4 output check, AIDC, JEDI with serial Excel, merge, QA; one JEDI rerun on a QA FAIL).

    python script/ewsi/ewsi4_v4s_employment.py --case C5S25     # started by ewsi4_v4s_scheduler.py

Results: employment/results/E4V4S_<case>/ (git-ignored), status in v4_postprocess_status.json there.
"""

import importlib.util
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ewsi4_v4s_cases as cases  # noqa: E402

_spec = importlib.util.spec_from_file_location("ewsi4_v4_employment_for_v4s", HERE / "ewsi4_v4_employment.py")
emp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(emp)

emp.NAMES = dict(cases.case_names())
emp.BATCH = cases.BATCH
batch_case, process, main = emp.batch_case, emp.process, emp.main

if __name__ == "__main__":
    sys.exit(main())
