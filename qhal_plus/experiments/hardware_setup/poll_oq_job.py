#!/usr/bin/env python3
"""Poll an Open Quantum job until it finishes, then print the result.

Usage:
  python3 poll_oq_job.py <job_id>
Or leave the id out — it grabs the most recent job from your org.
"""
import os, sys, json, time
from openquantum_sdk.auth import ClientCredentials, ClientCredentialsAuth
from openquantum_sdk.clients import SchedulerClient

def _auth_from_env_or_file():
    cid = os.environ.get("OPENQUANTUM_CLIENT_ID")
    sec = os.environ.get("OPENQUANTUM_CLIENT_SECRET")
    if not cid or not sec:
        import json, pathlib
        d = json.loads((pathlib.Path.home() / ".openquantum_sdk_key.json").read_text())
        cid, sec = d["client_id"], d["client_secret"]
    return ClientCredentialsAuth(creds=ClientCredentials(client_id=cid, client_secret=sec))

def main():
    auth = _auth_from_env_or_file()
    sched = SchedulerClient(auth=auth)

    job_id = sys.argv[1] if len(sys.argv) > 1 else None
    if not job_id:
        try:
            jobs = sched.list_jobs(limit=5)
            items = jobs.jobs if hasattr(jobs, "jobs") else jobs
            if not items:
                sys.exit("no jobs found in this org")
            job_id = getattr(items[0], "id", None) or items[0]["id"]
            print(f"using most recent job: {job_id}")
        except Exception as e:
            sys.exit(f"list_jobs failed: {type(e).__name__}: {e}\n"
                     f"  pass a job id explicitly: {sys.argv[0]} <job_id>")

    deadline = time.time() + 600   # 10 min cap
    last = None
    while time.time() < deadline:
        try:
            job = sched.get_job(job_id)
            raw_status = (getattr(job, "status", None)
                          or (job.get("status") if isinstance(job, dict) else None))
            status = str(raw_status or "").upper()
            if status != last:
                print(f"[{time.strftime('%H:%M:%S')}] status: {status}")
                last = status
            if status in ("COMPLETED", "DONE", "FINISHED", "SUCCEEDED"):
                out = sched.download_job_output(job)
                print("\n=== result ===")
                print(json.dumps(out, indent=2) if isinstance(out, dict) else out)
                return
            if status in ("FAILED", "ERROR", "CANCELLED", "REJECTED"):
                print(f"job ended with status {status}")
                try:
                    detail = sched.get_job_errors(job_id)
                    print("errors:", detail)
                except Exception:
                    pass
                sys.exit(1)
        except Exception as e:
            print(f"poll error: {type(e).__name__}: {e}")
        time.sleep(5)
    sys.exit("timed out after 10 min")

if __name__ == "__main__":
    main()
