"""EWSI4 V4: employment post-processing of one finished V4 case (AIDC + JEDI), as for V3 (session "V3 就业评估",
employment/results/V3_EMPLOYMENT_SUMMARY.md), plus the V4 output check.

    python script/ewsi/ewsi4_v4_employment.py --case C0          # one case; started by ewsi4_v4_dual_scheduler.py

Steps (same tools and settings as V3):
  0. V4 output check (ewsi4_v4_case_check.py --stage outputs): the V4 report items exist in the case results.
     Recorded only; it does not stop the employment run.
  1. AIDC: <reeds2> -m employment.run_employment_case --case-dir runs/<case> --run-aidc-only
  2. JEDI: <base Anaconda> -m employment.JEDI_postprocess.case_construction_jedi --nameplate-scenario mid
     --money-year 2024 --static-workers 1 --macro-workers 1 --offshore-direct-runtime --include-transmission,
     with the Excel popup monitor; written to a staging folder and promoted only on success. The 50 MW hydro
     reference plant (user decision 2026-11-12) is in the tracked code since f64a081, so no wrapper is needed.
  3. merge: <base Anaconda> -m employment.run_employment_case --skip-aidc-run --skip-jedi-run
  4. QA: ewsi4_v4_jedi_qa.py (Office/COM error checks). A QA FAIL reruns JEDI + merge once (as V3).

Results: employment/results/E4V4_<case>/ (git-ignored), status in v4_postprocess_status.json there.
Runs at below-normal priority on the CPUs the scheduler gives it (no optimization slot); Excel processes that start
during the JEDI step get the same CPUs and priority. Never writes into runs/, never starts gams/cplex/julia.
"""

import argparse
import os
import json
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import psutil

REEDS = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
RES = REEDS / "employment" / "results"
REEDS2 = os.environ.get("REEDS2_PYTHON", sys.executable)  # Python of the reeds2 environment
BASE = os.environ.get("EMPLOYMENT_PYTHON", sys.executable)  # Python with Excel automation (pywin32)
MONITOR_PS1 = REEDS / "employment" / "JEDI_postprocess" / "excel_popup_monitor.ps1"
CHECKER = HERE / "ewsi4_v4_case_check.py"
QA = HERE / "ewsi4_v4_jedi_qa.py"
NAMES = {"C0": "EWSI4V4_C0_E0_W0_Sfix", "C1": "EWSI4V4_C1_E1_W0_Sfix", "C2": "EWSI4V4_C2_E0_W1_Sfix",
         "C3": "EWSI4V4_C3_E1_W1_Sfix", "C4": "EWSI4V4_C4_E1_W1_Sdom", "C5": "EWSI4V4_C5_E1_W1_Scb",
         "C6": "EWSI4V4_C6_E0_W1_Scb"}
BATCH = "E4V4"                 # case folders runs/<BATCH>_<case>, results employment/results/<BATCH>_<case>
JEDI_ARGS = ["--nameplate-scenario", "mid", "--money-year", "2024", "--static-workers", "1", "--macro-workers", "1",
             "--offshore-direct-runtime", "--include-transmission"]


def ts():
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def batch_case(cid):
    return f"{BATCH}_{NAMES[cid]}"


class Excel:
    """While active, give EXCEL.EXE processes started after `since` this process's CPUs and below-normal priority
    (Excel is started by COM, outside this process tree, so it would otherwise not inherit them)."""

    def __init__(self):
        self.since, self.stop = time.time() - 1, threading.Event()
        me = psutil.Process()
        self.cpus, self.done = me.cpu_affinity(), set()
        self.t = threading.Thread(target=self.loop, daemon=True)

    def loop(self):
        while not self.stop.wait(5):
            for p in psutil.process_iter(["name", "create_time"]):
                try:
                    if (p.info["name"] or "").lower() == "excel.exe" and p.info["create_time"] >= self.since \
                            and p.pid not in self.done:
                        p.cpu_affinity(self.cpus)
                        p.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
                        self.done.add(p.pid)
                except psutil.Error:
                    pass

    def __enter__(self):
        self.t.start()
        return self

    def __exit__(self, *exc):
        self.stop.set()
        self.t.join(timeout=10)


def git_clean():
    return subprocess.run(["git", "-C", str(REEDS), "status", "--porcelain", "--untracked-files=no"],
                          capture_output=True, text=True).stdout.strip() == ""


def run_logged(cmd, log):
    with open(log, "w", encoding="utf-8") as fh:
        return subprocess.run(cmd, cwd=REEDS, stdout=fh, stderr=subprocess.STDOUT,
                              creationflags=subprocess.CREATE_NO_WINDOW).returncode


def output_check(cid, out):
    rep = out / "v4_output_check.json"
    rc = run_logged([REEDS2, str(CHECKER), "--casedir", str(REEDS / "runs" / batch_case(cid)), "--stage", "outputs",
                     "--out", str(rep)], out / "v4_output_check.log")
    try:
        return json.loads(rep.read_text(encoding="utf-8")).get("status", f"exit {rc}")
    except (OSError, ValueError):
        return f"exit {rc} (no report)"


def run_aidc(cid, out):
    if (out / "aidc" / "datacenter_operating_impacts_annual.csv").exists():
        return 0
    return run_logged([REEDS2, "-m", "employment.run_employment_case", "--case-dir", f"runs/{batch_case(cid)}",
                       "--run-aidc-only"], out / "run_aidc_only.log")


def run_jedi(cid, out):
    staging = Path(tempfile.mkdtemp(prefix="jedi_tmp_", dir=str(out)))
    mon = subprocess.Popen(["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(MONITOR_PS1),
                            "-LogPath", str(staging / "excel_popup_monitor.log"), "-PollSeconds", "0.5"],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                           creationflags=subprocess.CREATE_NO_WINDOW)
    cmd = [BASE, "-m", "employment.JEDI_postprocess.case_construction_jedi", "--case-dir", f"runs/{batch_case(cid)}",
           "--output-dir", str(staging)] + JEDI_ARGS
    try:
        with Excel():
            rc = run_logged(cmd, out / "run_jedi.log")
    finally:
        mon.terminate()
        try:
            mon.wait(timeout=10)
        except subprocess.TimeoutExpired:
            mon.kill()
    if rc:
        return rc
    if (out / "jedi").exists():
        shutil.rmtree(out / "jedi")
    shutil.move(str(staging), str(out / "jedi"))
    # marks the method for the QA cross-case comparison (same file name as V3)
    (out / "jedi" / "hydro_cap_provenance.json").write_text(json.dumps({
        "method": "tracked code employment/JEDI_postprocess/case_construction_jedi.py (cap_hydro_nameplates, f64a081)",
        "hydro_nameplate_cap_mw": 50.0, "command": cmd, "finished": ts()}, indent=1), encoding="utf-8")
    return 0


def merge(cid, out):
    return run_logged([BASE, "-m", "employment.run_employment_case", "--case-dir", f"runs/{batch_case(cid)}",
                       "--skip-aidc-run", "--skip-jedi-run"], out / "run_merge.log")


def qa(out):
    p = subprocess.run([REEDS2, str(QA), str(out)], capture_output=True, text=True,
                       creationflags=subprocess.CREATE_NO_WINDOW)
    first = (p.stdout.strip().splitlines() or ["?"])[0]
    return p.returncode, first.split(": ", 1)[-1]


def process(cid):
    out = RES / batch_case(cid)
    out.mkdir(parents=True, exist_ok=True)
    status = {"case": batch_case(cid), "started": ts(), "steps": [], "git_clean_before": git_clean()}

    def step(name, value):
        status["steps"].append({"step": name, "result": value, "t": ts()})
        (out / "v4_postprocess_status.json").write_text(json.dumps(status, indent=1), encoding="utf-8")

    step("v4_output_check", output_check(cid, out))
    rc = run_aidc(cid, out)
    step("aidc", f"exit {rc}")
    result = "FAILED"
    if rc == 0:
        for attempt in (1, 2):
            rc = run_jedi(cid, out)
            step(f"jedi_{attempt}", f"exit {rc}")
            if rc:
                break
            rc = merge(cid, out)
            step(f"merge_{attempt}", f"exit {rc}")
            if rc:
                break
            qrc, verdict = qa(out)
            step(f"qa_{attempt}", verdict)
            if qrc == 0:
                result = "COMPLETED"
                break
            rep = out / "jedi_qa_report.md"
            if attempt == 1 and rep.exists():
                rep.replace(out / f"jedi_qa_report_FAILED_{time.strftime('%Y%m%dT%H%M')}.md")
            result = "QA_FAIL"
    status["result"] = result
    status["git_clean_after"] = git_clean()
    status["finished"] = ts()
    step("end", result)
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", required=True, choices=sorted(NAMES))
    a = ap.parse_args()
    try:
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    except psutil.Error:
        pass
    print(f"{ts()} {a.case} {process(a.case)}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
