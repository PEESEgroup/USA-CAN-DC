"""Process entry points for tests/test_ewsi_gate.py multiprocessing tests.

Kept in a plain importable module so spawned (Windows) child processes can
load them. Workers only take and release lease files; nothing is launched.
"""

import time

from reeds import ewsi_gate as gate


def churn(lease_dir, limit, iterations, active, peak, guard, done):
    """Repeatedly acquire/hold/release a slot while tracking true concurrency."""
    pool = gate.CaseLeaseManager(lease_dir, limit)
    completed = 0
    deadline = time.monotonic() + 120
    while completed < iterations and time.monotonic() < deadline:
        lease = pool.acquire("churn")
        if lease is None:
            time.sleep(0.002)
            continue
        with guard:
            active.value += 1
            peak.value = max(peak.value, active.value)
        time.sleep(0.005)
        with guard:
            active.value -= 1
        pool.release(lease)
        completed += 1
    with guard:
        done.value += completed


def hold_once(lease_dir, limit, start, finish, results):
    """All processes try to admit at the same instant, then hold until told."""
    pool = gate.CaseLeaseManager(lease_dir, limit)
    start.wait()
    lease = pool.acquire("burst")
    results.put(lease is not None)
    finish.wait()
    if lease is not None:
        pool.release(lease)
