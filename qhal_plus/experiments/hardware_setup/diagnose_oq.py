#!/usr/bin/env python3
"""Diagnose the two Open Quantum failures:
  - svc.organizations() vs management.list_user_organizations()
  - scheduler.get_backend_class() exception (swallowed by oq_service)
  - scheduler.configuration_options()
  - base URLs in use
"""
import os, json, traceback
from openquantum_sdk_qiskit import OpenQuantumService

svc = OpenQuantumService()

print("== base URLs ==")
for a in ("scheduler", "management"):
    c = getattr(svc, a, None)
    print(f"  {a}: {getattr(c, 'base_url', None) or getattr(c, 'base', None)}")

print("\n== svc.organizations() ==")
try:
    orgs = svc.organizations()
    print("OK:", orgs)
except Exception as e:
    print("FAIL:", type(e).__name__, e)

print("\n== management.list_user_organizations() ==")
try:
    orgs = svc.management.list_user_organizations(limit=20)
    print("OK:", orgs)
except Exception as e:
    print("FAIL:", type(e).__name__, e)

print("\n== scheduler.get_backend_class() ==")
for name in ("qr:sim", "93ddfc19-ad37-403e-8b03-f4dfe0ec1abb"):
    try:
        d = svc.scheduler.get_backend_class(name)
        print(f"  {name}: OK type={type(d).__name__} "
              f"keys={list(d.keys()) if isinstance(d, dict) else None}")
        if isinstance(d, dict):
            print("   constraint_data present:", bool(d.get("constraint_data")))
    except Exception as e:
        print(f"  {name}: FAIL {type(e).__name__}: {e}")
        traceback.print_exc()

print("\n== scheduler.configuration_options('qr:sim') ==")
try:
    print(svc.scheduler.configuration_options("qr:sim"))
except Exception as e:
    print("FAIL:", type(e).__name__, e)

print("\n== env ==")
print("  OPENQUANTUM_ORGANIZATION_ID =", os.environ.get("OPENQUANTUM_ORGANIZATION_ID"))

svc.close()
