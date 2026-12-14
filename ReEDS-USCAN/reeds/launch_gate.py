"""
Fail-closed launch gate and shared concurrency lease for the EWSI C0-C8 study.

DEFAULT STATE: RUN_NOT_AUTHORIZED. A gated case (Sw_RunApprovalGate=1) may only be
launched when ``current_work_package/ewsi_run_approval.json`` holds an explicit
PI approval that names the case, the exact commit SHA and the case-manifest
hash, a concurrency ceiling of 1-4 and the execution host, AND that approval
record is committed (unmodified in the working tree). The executor cannot
self-approve: any missing, incomplete or inconsistent field fails closed.

Concurrency: at most four optimization cases may run at once on a host,
counted across every launcher. ``CaseLeaseManager`` implements one shared
lease directory with atomic slot files; a case holds its slot until its whole
process tree has exited. Stale slots are reclaimed only when the recorded
owner is on this host and its PID is confirmed dead.
"""

import contextlib
import datetime
import hashlib
import json
import os
import socket
import subprocess
import time

HARD_MAX_ACTIVE_CASES = 4
APPROVAL_RELPATH = os.path.join("current_work_package", "ewsi_run_approval.json")
CASES_FILENAME = "cases_usacan_ewsi_v3.csv"   # Phase 3 manifest; rev2 C0-C8 is archived
# The only manifests a gated case may come from (G2 revision). Any non-legacy manifest must be named
# explicitly in the approval record's case_manifest_filename; no paths, fallbacks or wildcards.
# EWSI4 (PI decision 2026-10-29, final pre-launch checks, item 3): exactly the approved origin-decoupled C0-C6
# manifest, recognised only at exactly this content; its cases are named EWSI4_C<n>_*.
EWSI4_MANIFEST = "cases_usacan_ewsi_v4_origin_decoupled_fast_cc.csv"
EWSI4_MANIFEST_SHA256 = "582d05d61e29010a77055df0e388f284494833759ec6d5a6b51697a704581011"
# Canadian queue diagnostic (PI decision on Step 2): C4 and C5 only, one active case at a time, recognised only at
# exactly this content. Listing it makes the manifest eligible; a launch still needs a committed PI approval naming it.
EWSI4_QUEUE_DIAG_MANIFEST = "cases_usacan_ewsi4_can_queue_diag.csv"
EWSI4_QUEUE_DIAG_MANIFEST_SHA256 = "1c1de256360bcf9a1c4d70b8c138f13f40a6d43738fca3ebcafb16690d78a67c"
# EWSI4 V2 corrected baseline (PI work order, 2026-11): Canadian capacity repair and no generation queues.
EWSI4_V2_MANIFEST = "cases_usacan_ewsi4_v2_can_capacity_noqueue.csv"
EWSI4_V2_MANIFEST_SHA256 = "9df4487aa9052319835c5029de58dd293605fc3dab0e4e7ad1a85496ea12204e"
# EWSI4 V2 F2 (PI decision 2026-11-09): exactly one corrected-gas baseline C0' (ngscen AEO_2025_reference_CANF1PA),
# one active case, recognised only at exactly this content; its case is named EWSI4V2F2_C0_*.
EWSI4_V2F2_MANIFEST = "cases_usacan_ewsi4_v2f2_c0_gasfix.csv"
EWSI4_V2F2_MANIFEST_SHA256 = "9f22f8b9fe7d17ad98d51ca098e8bd8daa5e1aad79191bbc06d19bc1f7e06f41"
# EWSI4 V3 (PI decisions 2026-11-09 on the Canadian data audit and re-check): exactly one baseline case C0
# (GSw_CapExogDir ewsi4_v3, ngscen AEO_2025_reference_CANF1PA), one active case, recognised only at exactly this
# content; its case is named EWSI4V3_C0_*. Listing it makes the manifest eligible; a launch still needs a committed
# PI approval naming it.
EWSI4_V3_MANIFEST = "cases_usacan_ewsi4_v3_c0.csv"
EWSI4_V3_MANIFEST_SHA256 = "a4f5f0d86694a98eb4c9429d8cbff391783e11897e3d258486b715e4e0567ac9"
# EWSI4 V3 C1-C6 (PI instruction 2026-11-09, preparation only): the six remaining cases with the same V3 baseline
# changes as C0, recognised only at exactly this content; cases are named EWSI4V3_C1_* ... EWSI4V3_C6_*.
EWSI4_V3_C1C6_MANIFEST = "cases_usacan_ewsi4_v3_c1_c6.csv"
EWSI4_V3_C1C6_MANIFEST_SHA256 = "e9e9a664a1666d1e422745f79968bca410ad761f730752b88be03cdf1048f459"
# EWSI4 V4 (user instruction 2026-11-14): V3 C0-C6 with GSw_CapExogDir ewsi4_v4 (Canada-US border transmission
# corrections), recognised only at exactly this content; cases are named EWSI4V4_C0_* ... EWSI4V4_C6_*. Listing it
# makes the manifest eligible; a launch still needs a committed PI approval naming it.
EWSI4_V4_MANIFEST = "cases_usacan_ewsi4_v4.csv"
# 2026-11-15 (user instruction "Switch to 0.5 now"): C4-C6 Sw_DatacenterEndogenousShare 1 -> 0.5. The first V4
# manifest (sha256 78d6a564b0ac6a3b31406305e678bfe58d09328b282c1897da5040a4323543b3) is the one V4 C0 was launched with; C0 is unaffected (fixed siting).
EWSI4_V4_MANIFEST_SHA256 = "3bbfb8e84e597139daab9bb1ecaa0a070e7d66cb4e75f186c6d7281ed49d844d"
# EWSI4 V4 sensitivities (user instructions 2026-11-21): one append-only manifest for every V4 sensitivity case, each
# column = a V4 case with declared switch changes (script/ewsi/ewsi4_v4s_cases.py). Case ids are the base id plus a
# suffix (C5S25 = C5 at endogenous share 0.25); cases are named EWSI4V4S_<id>_*. Adding a sensitivity appends columns
# and updates the sha256 and the id set below in one commit; columns of launched cases are never changed or removed.
# Listing it makes the manifest eligible; a launch still needs a committed PI approval naming the cases.
EWSI4_V4_SENS_MANIFEST = "cases_usacan_ewsi4_v4_sens.csv"
EWSI4_V4_SENS_MANIFEST_SHA256 = "1a68ed4d22db5f5f36ede34477b4ca6d0ec15fc990d1d64d6e3c896490f2b1df"
EWSI4_V4_SENS_CASE_IDS = {"C5S25", "C5S75", "C5CW4", "C4CW4", "C0CW4", "C0LO", "C0HI", "C5LO", "C5HI",
                          "C5SC50", "C4SC50", "C2PM", "C4PM",
                          "C4PMSC32", "C4SC32",   # E1 near-twin and its 2012-rule control, to 2030 (prepared 2026-12-01)
                          "C4PMSC32R", "C4SC32R"}  # E1 rerun, same columns (killed by the inputs check 2026-12-02)
GATED_MANIFESTS = (
    CASES_FILENAME,
    "cases_usacan_ewsi_v3_fast_cc.csv",
    "cases_usacan_ewsi_v3_sp_regional.csv",
    EWSI4_MANIFEST,
    EWSI4_QUEUE_DIAG_MANIFEST,
    EWSI4_V2_MANIFEST,
    EWSI4_V2F2_MANIFEST,
    EWSI4_V3_MANIFEST,
    EWSI4_V3_C1C6_MANIFEST,
    EWSI4_V4_MANIFEST,
    EWSI4_V4_SENS_MANIFEST,
)
PINNED_MANIFEST_SHA256 = {EWSI4_MANIFEST: EWSI4_MANIFEST_SHA256,
                          EWSI4_QUEUE_DIAG_MANIFEST: EWSI4_QUEUE_DIAG_MANIFEST_SHA256,
                          EWSI4_V2_MANIFEST: EWSI4_V2_MANIFEST_SHA256,
                          EWSI4_V2F2_MANIFEST: EWSI4_V2F2_MANIFEST_SHA256,
                          EWSI4_V3_MANIFEST: EWSI4_V3_MANIFEST_SHA256,
                          EWSI4_V3_C1C6_MANIFEST: EWSI4_V3_C1C6_MANIFEST_SHA256,
                          EWSI4_V4_MANIFEST: EWSI4_V4_MANIFEST_SHA256,
                          EWSI4_V4_SENS_MANIFEST: EWSI4_V4_SENS_MANIFEST_SHA256}
CASE_NAME_PREFIX = {EWSI4_MANIFEST: "EWSI4", EWSI4_QUEUE_DIAG_MANIFEST: "EWSI4QD", EWSI4_V2_MANIFEST: "EWSI4V2",
                    EWSI4_V2F2_MANIFEST: "EWSI4V2F2", EWSI4_V3_MANIFEST: "EWSI4V3",
                    EWSI4_V3_C1C6_MANIFEST: "EWSI4V3",
                    EWSI4_V4_MANIFEST: "EWSI4V4",
                    EWSI4_V4_SENS_MANIFEST: "EWSI4V4S"}  # every other gated manifest: EWSI3
LIVE_CASE_IDS = {f"C{i}" for i in range(7)}       # C0-C6 only; C7/C8 are retired
MANIFEST_CASE_IDS = {EWSI4_QUEUE_DIAG_MANIFEST: {"C4", "C5"},
                     EWSI4_V2F2_MANIFEST: {"C0"},
                     EWSI4_V3_MANIFEST: {"C0"},
                     EWSI4_V3_C1C6_MANIFEST: {f"C{i}" for i in range(1, 7)},
                     EWSI4_V4_SENS_MANIFEST: EWSI4_V4_SENS_CASE_IDS}   # every other gated manifest: LIVE_CASE_IDS
# Manifests whose case ids are not Phase 3 C0-C6 ids; their explicit MANIFEST_CASE_IDS set is the only id check.
NON_PHASE3_ID_MANIFESTS = {EWSI4_V4_SENS_MANIFEST}
MANIFEST_MAX_ACTIVE = {EWSI4_QUEUE_DIAG_MANIFEST: 1,
                       EWSI4_V2F2_MANIFEST: 1,
                       EWSI4_V3_MANIFEST: 1,
                       EWSI4_V4_SENS_MANIFEST: 2}   # every other gated manifest: HARD_MAX_ACTIVE_CASES
STAMP_FILENAME = "ewsi_run_approved.txt"
LEASE_RELDIR = os.path.join("runs", ".ewsi_leases")
AUDIT_RELPATH = os.path.join("runs", ".ewsi_leases", "gate_audit.log")
REQUIRED_FIELDS = [
    "approval_state",
    "approved_case_ids",
    "approved_commit_sha",
    "case_manifest_sha256",
    "max_active_cases",
    "approved_by",
    "approved_at",
    "execution_location",
    "pi_instruction_reference",
]


class RunNotAuthorized(SystemExit):
    """Raised whenever a gated EWSI launch is not explicitly approved."""

    def __init__(self, reason):
        super().__init__(
            "RUN_NOT_AUTHORIZED -- EWSI production optimization is blocked: "
            f"{reason}\nSee current_work_package/04_STOP_GATE_PARALLELISM_AND_HANDOFF.md."
        )
        self.reason = reason


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git(reeds_path, *args):
    result = subprocess.run(
        ["git", "-C", reeds_path, *args], capture_output=True, text=True, check=False
    )
    if result.returncode != 0:
        raise RunNotAuthorized(f"git {' '.join(args)} failed: {result.stderr.strip()}")
    return result.stdout.strip()


def current_commit(reeds_path):
    return _git(reeds_path, "rev-parse", "HEAD")


def make_commit_check(reeds_path, relpath=APPROVAL_RELPATH):
    """Return check(approved_sha) -> (ok, reason) against the live repository.

    The approval record must itself be committed, so HEAD is normally one
    commit after the approved code commit. A launch is allowed only if the
    approved commit is HEAD or an ancestor of HEAD, nothing but the approval
    record changed since then, and no tracked file has uncommitted edits.
    """
    def check(approved_sha):
        if not approved_sha:
            return False, "approved_commit_sha is empty"
        ancestor = subprocess.run(
            ["git", "-C", reeds_path, "merge-base", "--is-ancestor", approved_sha, "HEAD"],
            capture_output=True, text=True, check=False)
        if ancestor.returncode != 0:
            return False, f"approved_commit_sha {approved_sha!r} is not HEAD or an ancestor of HEAD"
        changed = [p for p in _git(reeds_path, "diff", "--name-only", approved_sha, "HEAD").splitlines() if p]
        extra = sorted(set(changed) - {relpath.replace(os.sep, "/")})
        if extra:
            return False, f"files changed after the approved commit: {extra[:10]}"
        dirty = _git(reeds_path, "status", "--porcelain", "--untracked-files=no")
        if dirty:
            return False, "tracked files have uncommitted modifications"
        return True, ""
    return check


def approval_is_committed(reeds_path, relpath=APPROVAL_RELPATH):
    """True only if the approval file is tracked and unmodified at HEAD."""
    tracked = _git(reeds_path, "ls-files", "--", relpath)
    if not tracked:
        return False
    status = _git(reeds_path, "status", "--porcelain", "--", relpath)
    return status == ""


def load_approval(path):
    if not os.path.exists(path):
        raise RunNotAuthorized(f"approval record {path} does not exist")
    try:
        with open(path, encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, ValueError) as err:
        raise RunNotAuthorized(f"approval record {path} is unreadable: {err}") from err


def validate_approval(approval, requested_case_ids, commit_check, manifest_sha, hostname,
                      manifest_filename=CASES_FILENAME):
    """Return the approved concurrency ceiling or raise RunNotAuthorized.

    ``commit_check(approved_sha) -> (ok, reason)``; see make_commit_check.
    ``manifest_filename`` is the requested manifest and ``manifest_sha`` its sha256.
    """
    missing = [key for key in REQUIRED_FIELDS if key not in approval]
    if missing:
        raise RunNotAuthorized(f"approval record lacks fields {missing}")
    if manifest_filename not in GATED_MANIFESTS:
        raise RunNotAuthorized(f"manifest {manifest_filename!r} is not a gated EWSI manifest")
    pinned = PINNED_MANIFEST_SHA256.get(manifest_filename)
    if pinned is not None and manifest_sha != pinned:
        raise RunNotAuthorized(f"{manifest_filename} is not the approved content (sha256 {manifest_sha} != {pinned})")
    approved_manifest = approval.get("case_manifest_filename")
    if manifest_filename != CASES_FILENAME and approved_manifest != manifest_filename:
        raise RunNotAuthorized(
            f"manifest {manifest_filename} requires case_manifest_filename={manifest_filename!r} "
            f"in the approval record (found {approved_manifest!r})")
    if approved_manifest is not None and approved_manifest != manifest_filename:
        raise RunNotAuthorized(
            f"approval is for manifest {approved_manifest!r}, not the requested {manifest_filename!r}")
    if approval["approval_state"] != "APPROVED":
        raise RunNotAuthorized(f"approval_state is {approval['approval_state']!r}")
    approved = approval["approved_case_ids"]
    if not isinstance(approved, list) or not approved:
        raise RunNotAuthorized("approved_case_ids must be a non-empty explicit list")
    if any(str(case).strip().lower() in {"all", "*"} for case in approved):
        raise RunNotAuthorized("approved_case_ids may not use an implicit 'all'")
    retired = [] if manifest_filename in NON_PHASE3_ID_MANIFESTS else sorted(set(map(str, approved)) - LIVE_CASE_IDS)
    if retired:
        raise RunNotAuthorized(f"approved_case_ids contains cases outside Phase 3 C0-C6: {retired}")
    outside = sorted(set(map(str, approved)) - MANIFEST_CASE_IDS.get(manifest_filename, LIVE_CASE_IDS))
    if outside:
        raise RunNotAuthorized(f"approved_case_ids contains cases outside {manifest_filename}: {outside}")
    if not requested_case_ids:
        raise RunNotAuthorized("no case IDs were requested")
    not_approved = sorted(set(requested_case_ids) - set(approved))
    if not_approved:
        raise RunNotAuthorized(f"cases not approved by the PI: {not_approved}")
    ok, reason = commit_check(str(approval["approved_commit_sha"]))
    if not ok:
        raise RunNotAuthorized(reason)
    if approval["case_manifest_sha256"] != manifest_sha:
        raise RunNotAuthorized(f"case_manifest_sha256 does not match {manifest_filename}")
    limit = approval["max_active_cases"]
    ceiling = MANIFEST_MAX_ACTIVE.get(manifest_filename, HARD_MAX_ACTIVE_CASES)
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= ceiling:
        raise RunNotAuthorized(f"max_active_cases must be an integer from 1 to {ceiling}")
    for key in ["approved_by", "approved_at", "execution_location", "pi_instruction_reference"]:
        if not str(approval[key]).strip():
            raise RunNotAuthorized(f"{key} is empty")
    if str(approval["execution_location"]).strip().lower() != hostname.lower():
        raise RunNotAuthorized(
            f"execution_location {approval['execution_location']!r} is not this host ({hostname})"
        )
    return limit


def case_id_from_name(case_name, manifest_filename=None):
    """EWSI3_C3_E1_W1_Sfix -> C3. Archived revision-2 names (EWSI_C*) and
    retired cases C7/C8 are refused. EWSI4_C<n>_* names are accepted only together
    with the EWSI4 manifest, and EWSI3 names only with the v3 manifests."""
    prefix = CASE_NAME_PREFIX.get(manifest_filename, "EWSI3")
    parts = str(case_name).split("_")
    if len(parts) < 2 or parts[0] != prefix or parts[1] not in MANIFEST_CASE_IDS.get(manifest_filename, LIVE_CASE_IDS):
        raise RunNotAuthorized(f"{case_name} is not a live {prefix} C0-C6 case name for {manifest_filename or 'the v3 manifests'}")
    return parts[1]


def _audit(reeds_path, message):
    path = os.path.join(reeds_path, AUDIT_RELPATH)
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "a", encoding="utf-8") as handle:
            stamp = datetime.datetime.now().isoformat(timespec="seconds")
            handle.write(f"{stamp}\t{socket.gethostname()}\t{os.getpid()}\t{message}\n")
    except OSError:
        pass


def enforce_launch_gate(reeds_path, cases_filename, case_names, hpc=False, aws=False,
                        approval_path=None):
    """Validate an explicit PI approval for the requested gated cases.

    Returns the approved concurrency ceiling. Raises RunNotAuthorized
    otherwise. Never writes or modifies the approval record.
    """
    try:
        if cases_filename not in GATED_MANIFESTS:
            raise RunNotAuthorized(
                f"gated cases must come from one of {list(GATED_MANIFESTS)} (repository root, "
                f"no path), not {cases_filename}"
            )
        manifest_path = os.path.join(reeds_path, cases_filename)
        if not os.path.isfile(manifest_path):
            raise RunNotAuthorized(f"manifest {cases_filename} does not exist")
        if hpc or aws:
            raise RunNotAuthorized(
                "HPC/AWS submission is not covered by the shared host lease; "
                "it needs its own PI-approved scheduler plan"
            )
        approval_path = approval_path or os.path.join(reeds_path, APPROVAL_RELPATH)
        approval = load_approval(approval_path)
        if approval_path == os.path.join(reeds_path, APPROVAL_RELPATH) and not approval_is_committed(reeds_path):
            raise RunNotAuthorized("approval record is not committed or has local modifications")
        limit = validate_approval(
            approval,
            [case_id_from_name(name, cases_filename) for name in case_names],
            make_commit_check(reeds_path),
            sha256_file(manifest_path),
            socket.gethostname(),
            manifest_filename=cases_filename,
        )
    except RunNotAuthorized as err:
        _audit(reeds_path, f"DENIED {list(case_names)}: {err.reason}")
        raise
    _audit(reeds_path, f"APPROVED {list(case_names)} max_active={limit}")
    return limit


def write_approval_stamp(inputs_case, case_name, commit_sha):
    """Stamp read by b_inputs.gms; written only after enforce_launch_gate passed."""
    os.makedirs(inputs_case, exist_ok=True)
    with open(os.path.join(inputs_case, STAMP_FILENAME), "w", encoding="utf-8") as handle:
        handle.write(f"case={case_name}\ncommit={commit_sha}\n")


class CallScriptFailed(RuntimeError):
    """The gated case's call script exited with a nonzero status."""

    def __init__(self, batch_case, returncode):
        super().__init__(f"call script for {batch_case} exited with status {returncode}")
        self.returncode = returncode


RETIRED_SUFFIX = ".RETIRED"


def retire_approval_stamps(casedir, reeds_path=None):
    """Make every stamp under casedir unusable once its authorized process tree has ended.

    Each ``ewsi_run_approved.txt`` (the authoritative one in inputs_case and any non-authoritative
    copy such as inputs_case_original) is renamed, never deleted, to
    ``ewsi_run_approved.txt.RETIRED-<timestamp>``; b_inputs.gms only accepts the exact stamp name,
    so a retired stamp cannot authorize a later compile. Returns the retired paths.
    """
    retired = []
    if not casedir or not os.path.isdir(casedir):
        return retired
    stamp_time = datetime.datetime.now().strftime("%Y%m%dT%H%M%S")
    for root, _, files in os.walk(casedir):
        if STAMP_FILENAME in files:
            src = os.path.join(root, STAMP_FILENAME)
            dst = f"{src}{RETIRED_SUFFIX}-{stamp_time}"
            os.replace(src, dst)
            retired.append(dst)
    if reeds_path and retired:
        _audit(reeds_path, f"RETIRED {len(retired)} stamp(s) under {os.path.basename(casedir)}")
    return retired


def _pid_alive(pid):
    try:
        import psutil  # noqa: WPS433

        return psutil.pid_exists(int(pid))
    except ImportError:
        pass
    if os.name == "nt":
        import ctypes

        handle = ctypes.windll.kernel32.OpenProcess(0x1000, False, int(pid))
        if not handle:
            return False
        ctypes.windll.kernel32.CloseHandle(handle)
        return True
    try:
        os.kill(int(pid), 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _try_lock_fd(fd):
    """Non-blocking exclusive OS lock on byte 0 of an open file descriptor."""
    if os.name == "nt":
        import msvcrt

        os.lseek(fd, 0, os.SEEK_SET)
        msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
    else:
        import fcntl

        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)


def _unlock_fd(fd):
    if os.name == "nt":
        import msvcrt

        os.lseek(fd, 0, os.SEEK_SET)
        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
    else:
        import fcntl

        fcntl.flock(fd, fcntl.LOCK_UN)


class CaseLeaseManager:
    """One shared, host-wide slot pool for gated optimization cases.

    Admission is atomic: reclaiming stale slots, counting active leases and
    creating the new lease all happen while holding one exclusive OS lock on
    ``admission.mutex`` in the lease directory. Every launcher on the host
    uses the same directory, so the active count can never exceed the
    approved ceiling (itself capped at four) regardless of how launches
    interleave. The OS releases the lock automatically if a launcher dies,
    so the mutex itself can never go stale.
    """

    MUTEX_NAME = "admission.mutex"

    def __init__(self, lease_dir, max_active, pid_alive=_pid_alive, hostname=None,
                 lock_timeout=300.0):
        if (isinstance(max_active, bool) or not isinstance(max_active, int)
                or not 1 <= max_active <= HARD_MAX_ACTIVE_CASES):
            raise ValueError("max_active must be an integer from 1 to 4")
        self.lease_dir = lease_dir
        # Slot names are fixed to 1..4 so every launcher shares the same pool;
        # four slot files is a physical upper bound independent of approvals.
        self.max_active = max_active
        self.pid_alive = pid_alive
        self.hostname = hostname or socket.gethostname()
        self.lock_timeout = lock_timeout
        os.makedirs(lease_dir, exist_ok=True)

    @contextlib.contextmanager
    def admission_lock(self):
        """Hold the host-wide admission mutex (blocks up to lock_timeout)."""
        path = os.path.join(self.lease_dir, self.MUTEX_NAME)
        fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o644)
        try:
            deadline = time.monotonic() + self.lock_timeout
            while True:
                try:
                    _try_lock_fd(fd)
                    break
                except OSError:
                    if time.monotonic() > deadline:
                        raise TimeoutError(f"could not obtain {path} within {self.lock_timeout} s")
                    time.sleep(0.01)
            try:
                yield
            finally:
                _unlock_fd(fd)
        finally:
            os.close(fd)

    def _slot_path(self, slot):
        return os.path.join(self.lease_dir, f"slot_{slot}.lock")

    def active_leases(self):
        leases = []
        for slot in range(1, HARD_MAX_ACTIVE_CASES + 1):
            path = self._slot_path(slot)
            if os.path.exists(path):
                try:
                    with open(path, encoding="utf-8") as handle:
                        leases.append(json.load(handle))
                except (OSError, ValueError):
                    leases.append({"slot": slot, "unreadable": True})
        return leases

    def _reclaim_if_stale(self, slot):
        path = self._slot_path(slot)
        try:
            with open(path, encoding="utf-8") as handle:
                holder = json.load(handle)
        except (OSError, ValueError):
            return False  # unreadable: never guess, leave it held
        if holder.get("hostname") != self.hostname:
            return False
        if self.pid_alive(holder.get("pid")):
            return False
        os.remove(path)
        return True

    def acquire(self, case_name, pid=None):
        """Atomically take a free slot; return its lease dict or None if full.

        The whole check-and-take sequence runs under the admission mutex, so
        two launchers can never both observe a free slot and exceed the
        approved ceiling. Unreadable slot files count as held (fail closed).
        """
        with self.admission_lock():
            for slot in range(1, HARD_MAX_ACTIVE_CASES + 1):
                if os.path.exists(self._slot_path(slot)):
                    self._reclaim_if_stale(slot)
            held = [s for s in range(1, HARD_MAX_ACTIVE_CASES + 1)
                    if os.path.exists(self._slot_path(s))]
            if len(held) >= min(self.max_active, HARD_MAX_ACTIVE_CASES):
                return None
            slot = next(s for s in range(1, HARD_MAX_ACTIVE_CASES + 1) if s not in held)
            lease = {
                "slot": slot,
                "case": case_name,
                "pid": pid if pid is not None else os.getpid(),
                "hostname": self.hostname,
                "start": datetime.datetime.now().isoformat(timespec="seconds"),
            }
            path = self._slot_path(slot)
            # Write a complete record before it becomes visible under its
            # slot name, so no reader ever sees a partial lease.
            tmp = f"{path}.{os.getpid()}.tmp"
            with open(tmp, "w", encoding="utf-8") as handle:
                json.dump(lease, handle)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp, path)
            return lease

    def release(self, lease):
        with self.admission_lock():
            path = self._slot_path(lease["slot"])
            try:
                with open(path, encoding="utf-8") as handle:
                    holder = json.load(handle)
            except (OSError, ValueError):
                return
            if holder.get("case") == lease["case"] and holder.get("pid") == lease["pid"]:
                os.remove(path)
