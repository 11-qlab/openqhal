#!/usr/bin/env python3
"""Open Quantum smoke test — core SDK path with explicit organization_id.

Fixes:
  1. 401 on /v1/users/organizations — pass organization_id explicitly so
     JobSubmissionConfig never calls list_user_organizations().
  2. 'Could not load backend class' — skip return_backend(); use the core
     SDK (JobSubmissionConfig + scheduler.submit_job) directly.
  3. Simulators require configuration_data = {shots, engine}.
"""
import os, sys, json
from openquantum_sdk_qiskit import OpenQuantumService
from openquantum_sdk.clients import JobSubmissionConfig

ENGINE = {
    "qr:sim":            "SCARLET_CPU",
    "ibm:qiskit":        "AER_STATEVECTOR_CPU",
    "xanadu:pennylane":  "LIGHTNING_STATEVECTOR_CPU",
    "google:cirq":       "QSIM_STATEVECTOR_CPU",
}

QASM = """OPENQASM 2.0;
include "qelib1.inc";
qreg q[2];
creg c[2];
h q[0];
cx q[0],q[1];
measure q[0] -> c[0];
measure q[1] -> c[1];
"""

def main():
    org = os.environ.get("OPENQUANTUM_ORGANIZATION_ID")
    svc = OpenQuantumService()

    # Resolve org: env first, else try svc.organizations()
    if not org:
        try:
            orgs = svc.organizations()
            items = orgs.organizations if hasattr(orgs, "organizations") else orgs
            org = items[0].id if hasattr(items[0], "id") else items[0]["id"]
            print(f"resolved organization_id from svc.organizations(): {org}")
        except Exception as e:
            sys.exit(f"no OPENQUANTUM_ORGANIZATION_ID and svc.organizations() "
                     f"failed ({type(e).__name__}: {e}).\n"
                     "Get it from openquantum.com -> Account page -> Organization ID.")
    print("organization_id:", org)

    target = os.environ.get("OQ_BACKEND", "qr:sim")
    engine = ENGINE.get(target)
    if engine is None:
        sys.exit(f"unknown backend {target}; known: {list(ENGINE)}")

    cfg = JobSubmissionConfig(
        backend_class_id=target,
        name="openquantum smoke bell",
        job_subcategory_id="oth:oth",
        organization_id=org,                       # <-- skips list_user_organizations()
        configuration_data={"shots": 1024, "engine": engine},
    )

    print(f"submitting to {target} (engine={engine}, shots=1024)...")
    job = svc.scheduler.submit_job(cfg, file_content=QASM.encode())
    print("job id:", getattr(job, "id", job))
    print("status:", getattr(job, "status", None))

    out = svc.scheduler.download_job_output(job)
    print("output:", json.dumps(out, indent=2)[:800] if isinstance(out, dict) else out)
    print("\n[OK] Open Quantum SDK path works")

    svc.close()

if __name__ == "__main__":
    main()
