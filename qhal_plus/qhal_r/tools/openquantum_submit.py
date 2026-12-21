#!/usr/bin/env python3
"""Bridge: submit an OpenQASM 2.0 file to Open Quantum and write the counts.

The C++ framework never sees a credential. This script reads them from the
environment or from the provider's own key file, submits, and writes a JSON
result the framework can import:

    python3 tools/openquantum_submit.py circuit.qasm -o result.json

Credentials, in precedence order (per the provider's reference):
    1. OPENQUANTUM_CLIENT_ID + OPENQUANTUM_CLIENT_SECRET
    2. OPENQUANTUM_SDK_KEY  (path to the JSON key file)
    3. ~/.openquantum_sdk_key.json

The organization id comes from OPENQUANTUM_ORGANIZATION_ID. It is never
hardcoded here, because it identifies the account.

Safety: the secret is never printed, logged or written to the output. Only its
length is reported, so a malformed key is caught without exposing it.
"""
import argparse
import json
import os
import sys
from pathlib import Path


def load_credentials():
    """Return (client_id, client_secret). Never prints the secret."""
    cid = os.environ.get("OPENQUANTUM_CLIENT_ID")
    sec = os.environ.get("OPENQUANTUM_CLIENT_SECRET")
    if cid and sec:
        return cid, sec
    path = os.environ.get("OPENQUANTUM_SDK_KEY")
    p = Path(path) if path else Path.home() / ".openquantum_sdk_key.json"
    if not p.exists():
        sys.exit(
            "no credentials: set OPENQUANTUM_CLIENT_ID and "
            "OPENQUANTUM_CLIENT_SECRET, or put the key file at "
            f"{p}")
    d = json.loads(p.read_text())
    return d["client_id"], d["client_secret"]


def check_shape(cid, sec):
    ok = cid.startswith("s_") and len(cid) == 34 and len(sec) == 64
    print(f"credential shape: id_ok={cid.startswith('s_')} "
          f"id_len={len(cid)} secret_len={len(sec)}")
    if not ok:
        sys.exit("credential shape looks wrong; not submitting")


def authenticate(cid, sec):
    """Acquire a token, reporting network problems plainly. Spends nothing."""
    try:
        from openquantum_sdk.auth import ClientCredentials, ClientCredentialsAuth
    except ImportError:
        sys.exit("openquantum-sdk is not installed: pip install openquantum-sdk")
    auth = ClientCredentialsAuth(
        creds=ClientCredentials(client_id=cid, client_secret=sec))
    try:
        auth.get_access_token()
    except Exception as exc:                     # noqa: BLE001 - reported below
        host = os.environ.get("OPENQUANTUM_KEYCLOAK_BASE",
                              "https://id.openquantum.com")
        msg = str(exc)
        print(f"\nAUTH FAILED against {host}")
        if "NameResolutionError" in msg or "name resolution" in msg:
            print("  cause: DNS could not resolve the auth host.")
            print("  check: is this machine online? a VPN or a restricted")
            print("         network will do this. Try:")
            print(f"           getent hosts {host.split('//')[-1]}")
            print("           curl -sS -o /dev/null -w '%{http_code}\\n' " + host)
        elif "401" in msg or "Unauthorized" in msg:
            print("  cause: credentials rejected. A secret is shown once, so a")
            print("         rotated key must be re-created in account settings.")
        else:
            print(f"  detail: {msg.splitlines()[0] if msg else exc!r}")
        print("\nNothing was submitted and no credits were spent.")
        sys.exit(2)
    return auth


def list_backends():
    cid, sec = load_credentials()
    check_shape(cid, sec)
    auth = authenticate(cid, sec)
    from openquantum_sdk.clients import SchedulerClient
    sched = SchedulerClient(auth=auth)
    try:
        backends = sched.backends()
    except Exception as exc:                     # noqa: BLE001
        sys.exit(f"could not list backends: {exc}")
    print("\nbackend classes visible to this account:")
    for b in backends:
        name = b.get("id") if isinstance(b, dict) else getattr(b, "id", b)
        print(f"  {name}")
    print("\nper-backend configuration options (needed for QPUs):")
    for b in backends:
        name = b.get("id") if isinstance(b, dict) else getattr(b, "id", b)
        try:
            opts = sched.configuration_options(name)
            print(f"  {name}: {opts}")
        except Exception as exc:                 # noqa: BLE001
            print(f"  {name}: (options unavailable: {exc})")


def submit(qasm_path, backend, engine, shots, out_path, dry_run=False):
    cid, sec = load_credentials()
    check_shape(cid, sec)
    org = os.environ.get("OPENQUANTUM_ORGANIZATION_ID")
    if not org:
        sys.exit("set OPENQUANTUM_ORGANIZATION_ID (it identifies the account "
                 "and is not hardcoded)")

    try:
        from openquantum_sdk.clients import SchedulerClient, JobSubmissionConfig
    except ImportError:
        sys.exit("openquantum-sdk is not installed: pip install openquantum-sdk")

    if not qasm_path:
        sys.exit("no circuit given: python3 tools/openquantum_submit.py <file.qasm>")
    qp = Path(qasm_path)
    if not qp.exists():
        sys.exit(f"no such circuit file: {qasm_path}")
    qasm = qp.read_bytes()
    if b"measure" not in qasm:
        sys.exit("circuit has no measure statements; the platform rejects it")

    auth = authenticate(cid, sec)
    sched = SchedulerClient(auth=auth)

    if dry_run:
        print("\n--dry-run: credentials and circuit validated, nothing sent.")
        print(f"  backend   {backend}")
        print(f"  engine    {engine}")
        print(f"  shots     {shots}")
        print(f"  org       {'set' if org else 'MISSING'}")
        print(f"  circuit   {qasm_path} ({len(qasm)} bytes, has measurements)")
        print("\nDrop --dry-run to submit. A QPU job blocks until it finishes,")
        print("which can be minutes of queue time and spends credits.")
        return

    cfg = JobSubmissionConfig(
        backend_class_id=backend,
        name=Path(qasm_path).stem,
        job_subcategory_id="oth:oth",
        organization_id=org,
        configuration_data={"shots": shots, "engine": engine},
    )
    # NOTE: submit_job blocks until the job finishes. On a QPU that is
    # minutes of queue time.
    job = sched.submit_job(cfg, file_content=qasm)
    job_id = job if isinstance(job, str) else getattr(job, "id", None)
    counts = sched.download_job_output(job)

    total = sum(counts.values())
    payload = {
        "backend": backend,
        "job_id": str(job_id),
        "shots": total,
        "counts": {k: int(v) for k, v in counts.items()},
        "source": "hardware" if backend.split(":")[0] not in
                  ("qr", "ibm", "google", "xanadu") else "simulator",
    }
    Path(out_path).write_text(json.dumps(payload, indent=1))
    print(f"job {job_id}: {total} shots -> {out_path}")
    print(f"counts: {payload['counts']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("qasm", nargs="?")
    ap.add_argument("-o", "--out", default="result.json")
    ap.add_argument("--backend", default="qr:sim")
    ap.add_argument("--engine", default="SCARLET_CPU")
    ap.add_argument("--shots", type=int, default=1024)
    ap.add_argument("--dry-run", action="store_true",
                    help="validate credentials and circuit, submit nothing")
    ap.add_argument("--list-backends", action="store_true",
                    help="list backend classes and their configuration options")
    a = ap.parse_args()
    if a.list_backends:
        list_backends()
        return
    submit(a.qasm, a.backend, a.engine, a.shots, a.out, a.dry_run)


if __name__ == "__main__":
    main()
