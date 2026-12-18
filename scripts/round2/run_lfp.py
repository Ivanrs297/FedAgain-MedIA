"""Runner of the FSi label-flip protocol study (build_queue.lfp_jobs, 150 jobs).

Runs the jobs with N parallel workers on this machine (default 3), skips the
completed ones, retries a failed job up to MAX_ATTEMPTS times, and writes
results_v2/LFP_STATUS.md. Idempotent: run it again after a reboot.
    setsid nohup python scripts/round2/run_lfp.py >> results_v2/logs/lfp_runner.log 2>&1 &
When every job is completed it runs analysis/analyze_lf_protocol.py.
"""
import json
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import build_queue as BQ  # noqa: E402
import run_queue as RQ  # noqa: E402

N_WORKERS = int(os.environ.get("LFP_WORKERS", "3"))
MAX_ATTEMPTS = 3
STATUS = os.path.join(RQ.V2, "LFP_STATUS.md")
lock = threading.Lock()
log_lines = []


def done(key):
    try:
        return json.load(open(os.path.join(RQ.V2, "runs", f"{key}.json"))).get("status") == "completed"
    except (OSError, ValueError):
        return False


def status(jobs, note=""):
    n_done = sum(done(k) for k in jobs)
    with open(STATUS, "w") as f:
        f.write(f"# FSi label-flip protocol study\n\n{RQ.now()}: {n_done}/{len(jobs)} completed {note}\n\n")
        f.write("\n".join(log_lines[-30:]) + "\n")


def work(key, o, jobs):
    for attempt in range(1, MAX_ATTEMPTS + 1):
        if done(key):
            return True
        rc, dt = RQ.run_job({"key": key, "overrides": o})
        ok = rc == 0 and done(key)
        with lock:
            log_lines.append(f"- {RQ.now()} {'OK ' if ok else 'FAIL'} {key} ({dt / 60:.1f} min, attempt {attempt})")
            print(log_lines[-1], flush=True)
            status(jobs)
        if ok:
            return True
    return False


def main():
    jobs = BQ.lfp_jobs()
    todo = [(k, o) for k, (ph, o) in sorted(jobs.items(), key=lambda kv: kv[0]) if not done(k)]
    print(f"[{RQ.now()}] FSi runner: {len(jobs)} jobs, {len(todo)} to run, {N_WORKERS} workers", flush=True)
    status(jobs)
    with ThreadPoolExecutor(N_WORKERS) as ex:
        list(ex.map(lambda kv: work(kv[0], kv[1], jobs), todo))
    missing = [k for k in jobs if not done(k)]
    status(jobs, note=f"(finished; {len(missing)} not completed)")
    if not missing:
        env = dict(os.environ, FEDAGAIN_RESULTS_DIR="results_v2")
        subprocess.run([sys.executable, os.path.join(RQ.ROOT, "analysis", "analyze_lf_protocol.py")],
                       cwd=RQ.ROOT, env=env)
    print(f"[{RQ.now()}] FSi runner done, {len(missing)} missing", flush=True)


if __name__ == "__main__":
    main()
