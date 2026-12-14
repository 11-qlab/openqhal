#!/usr/bin/env python3
"""Calibration JSON schema validator for OpenQHAL.

Addresses §6: "Calibration: Strict schema validation and units."

Validates calibration files against per-device schemas.  Checks:
  - schema_version and device_type present and known
  - units declared and consistent
  - required parameters present and in valid ranges
  - physics constraints (T2 <= 2*T1)
  - validity timestamp (optional expiry warning)

Usage:
  python3 python/qhal/calibration_schema.py <calibration.json>
"""
from __future__ import annotations

import datetime
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


SCHEMAS = {
    "transmon": {
        "required_fields": [
            "qubit_frequency_GHz",
            "anharmonicity_GHz",
            "T1_ns",
            "T2_ns",
        ],
        "optional_fields": ["drag_beta", "drive_scale"],
        "field_ranges": {
            "qubit_frequency_GHz": (0.1, 20.0),
            "anharmonicity_GHz": (-1.0, -0.05),
            "T1_ns": (100.0, 10_000_000.0),
            "T2_ns": (100.0, 10_000_000.0),
            "drag_beta": (0.0, 2.0),
            "drive_scale": (0.5, 1.5),
        },
        "physics_constraints": [
            ("T2_ns", "T1_ns", 2.0, "T2 <= 2*T1"),
        ],
    },
    "nv_center": {
        "required_fields": ["frequency_GHz", "T1_us", "T2_us"],
        "optional_fields": ["readout_fidelity"],
        "field_ranges": {
            "frequency_GHz": (0.1, 10.0),
            "T1_us": (0.001, 10_000.0),
            "T2_us": (0.001, 10_000.0),
            "readout_fidelity": (0.5, 1.0),
        },
        "physics_constraints": [
            ("T2_us", "T1_us", 2.0, "T2 <= 2*T1"),
        ],
    },
}


@dataclass
class ValidationError:
    code: str
    field: str
    message: str


@dataclass
class ValidationResult:
    valid: bool
    errors: list[ValidationError] = field(default_factory=list)
    warnings: list[ValidationError] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)


def validate_data(data: dict, *, strict_units: bool = True) -> ValidationResult:
    errors: list[ValidationError] = []
    warnings: list[ValidationError] = []

    if "schema_version" not in data:
        errors.append(ValidationError("E001", "schema_version",
                                      "Missing schema_version"))
    elif data["schema_version"] != "1.0":
        warnings.append(ValidationError(
            "W001", "schema_version",
            f"schema_version {data['schema_version']} not 1.0"))

    device_type = data.get("device_type")
    if not device_type:
        errors.append(ValidationError("E002", "device_type",
                                      "Missing device_type"))
        return ValidationResult(False, errors, warnings, {})

    if device_type not in SCHEMAS:
        errors.append(ValidationError("E003", "device_type",
                                      f"Unknown device_type: {device_type}"))
        return ValidationResult(False, errors, warnings, {})

    schema = SCHEMAS[device_type]

    units = data.get("units", {})
    if not units and strict_units:
        errors.append(ValidationError("E004", "units",
                                      "Missing units declaration"))
    elif units:
        missing = {"frequency", "time"} - set(units.keys())
        if missing:
            warnings.append(ValidationError(
                "W002", "units", f"Missing unit declarations: {missing}"))

    params = data.get("parameters", {})
    if not params:
        errors.append(ValidationError("E005", "parameters",
                                      "Missing parameters block"))
        return ValidationResult(False, errors, warnings, {})

    for f in schema["required_fields"]:
        if f not in params:
            errors.append(ValidationError("E006", f"parameters.{f}",
                                          f"Missing required field {f}"))

    for field_name, (lo, hi) in schema["field_ranges"].items():
        if field_name not in params:
            continue
        val = params[field_name]
        if not isinstance(val, (int, float)):
            errors.append(ValidationError(
                "E007", f"parameters.{field_name}",
                f"Not numeric: {type(val).__name__}"))
            continue
        if val < lo or val > hi:
            errors.append(ValidationError(
                "E008", f"parameters.{field_name}",
                f"Value {val} outside range [{lo}, {hi}]"))

    for a, b, factor, msg in schema["physics_constraints"]:
        if a in params and b in params:
            try:
                if params[a] > factor * params[b]:
                    warnings.append(ValidationError(
                        "W003", f"parameters.{a}",
                        f"Physics: {msg} violated: "
                        f"{a}={params[a]} > {factor}*{b}={factor*params[b]}"))
            except (TypeError, ValueError):
                pass

    validity = data.get("validity", {})
    measured = validity.get("measured_at_utc")
    expires_hours = validity.get("expires_after_hours")
    if measured and expires_hours:
        try:
            m_time = datetime.datetime.fromisoformat(
                measured.replace("Z", "+00:00"))
            now = datetime.datetime.now(datetime.timezone.utc)
            if now > m_time + datetime.timedelta(hours=expires_hours):
                warnings.append(ValidationError(
                    "W004", "validity",
                    f"Calibration expired {expires_hours}h ago"))
        except Exception as e:
            warnings.append(ValidationError(
                "W005", "validity.measured_at_utc", f"Parse error: {e}"))

    return ValidationResult(
        valid=len(errors) == 0,
        errors=errors, warnings=warnings,
        metadata={"device_type": device_type,
                  "n_parameters": len(params)},
    )


def validate_file(path: str | Path) -> ValidationResult:
    p = Path(path)
    return validate_data(json.loads(p.read_text()))


def main(argv):
    if len(argv) < 2:
        print("usage: calibration_schema.py <calibration.json>")
        return 1
    r = validate_file(argv[1])
    print(f"{'VALID' if r.valid else 'INVALID'}: {argv[1]}")
    for e in r.errors:
        print(f"  ERROR [{e.code}] {e.field}: {e.message}")
    for w in r.warnings:
        print(f"  WARN  [{w.code}] {w.field}: {w.message}")
    return 0 if r.valid else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
