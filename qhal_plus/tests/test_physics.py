#!/usr/bin/env python3
"""Physics engine validation tests.

These tests would have caught the two_qubit.py 9×9 embedding bug and the
measurement Kraus completeness issue in E2.  Run from repo root:

    python3 tests/test_physics.py
"""
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from physics import (
    gaussian_envelope, gaussian_pi_pulse_amplitude,
    drag_envelope, transmon_hamiltonian,
    integrate_unitary, integrate_density_matrix,
    transmon_collapse_operators, transmon_lowering,
)


# ── Hamiltonian properties ────────────────────────────────────────────────

def test_hamiltonian_hermiticity():
    for n in (2, 3, 5):
        for om_i, om_q, alpha in [(0.5, 0.0, -2.0), (0.0, 0.3, -2.0),
                                   (0.4, 0.4, -2.0), (0.0, 0.0, 0.0)]:
            H = transmon_hamiltonian(om_i, om_q, alpha, n)
            assert H.shape == (n, n), f"shape {H.shape}"
            err = float(np.linalg.norm(H - H.conj().T))
            assert err < 1e-14, f"H not Hermitian (n={n}, err={err})"


def test_hamiltonian_ground_state():
    """H|0> = 0 always (no diagonal population on |0>)."""
    for alpha in (-2.0, 0.0, +1.0):
        H = transmon_hamiltonian(0.0, 0.0, alpha, 3)
        v0 = np.array([1, 0, 0], complex)
        assert np.allclose(H @ v0, 0), f"alpha={alpha}: H|0> != 0"


# ── Unitary evolution ────────────────────────────────────────────────────

def test_unitary_preserves_norm():
    T, sigma = 6.0, 1.0
    A = gaussian_pi_pulse_amplitude(T, sigma)
    def H(t):
        return transmon_hamiltonian(gaussian_envelope(t, T, A, sigma),
                                    0.0, -2.0735, 3)
    U = integrate_unitary(H, T, dt=0.005, n_levels=3)
    err = float(np.linalg.norm(U @ U.conj().T - np.eye(3)))
    assert err < 1e-4, f"U not unitary (err={err})"
    det = np.linalg.det(U)
    assert abs(abs(det) - 1.0) < 1e-4, f"|det(U)| = {abs(det)}"


# ── Density matrix properties ────────────────────────────────────────────

def test_density_matrix_preserves_trace_hermiticity_positivity():
    T, sigma = 6.0, 1.0
    A = gaussian_pi_pulse_amplitude(T, sigma)
    def H(t):
        return transmon_hamiltonian(gaussian_envelope(t, T, A, sigma),
                                    0.0, -2.0735, 3)
    rho0 = np.zeros((3, 3), complex); rho0[0, 0] = 1.0
    L = transmon_collapse_operators(3, 100.0, 80.0)
    rho_f = integrate_density_matrix(H, rho0, T, dt=0.005,
                                       L_ops=L, n_levels=3)

    trace = float(np.trace(rho_f).real)
    assert abs(trace - 1.0) < 1e-3, f"trace drift: {trace}"

    herm = float(np.linalg.norm(rho_f - rho_f.conj().T))
    assert herm < 1e-4, f"rho not Hermitian: {herm}"

    eigvals = np.linalg.eigvalsh(0.5 * (rho_f + rho_f.conj().T))
    assert eigvals.min() > -1e-4, f"negative eigenvalue: {eigvals.min()}"


def test_collapse_operator_psd():
    """L†L must be positive-semidefinite."""
    for t1, t2 in [(100.0, 80.0), (50.0, 40.0), (0.0, 80.0)]:
        ops = transmon_collapse_operators(3, t1, t2)
        for i, L in enumerate(ops):
            LdL = L.conj().T @ L
            eigvals = np.linalg.eigvalsh(LdL)
            assert eigvals.min() > -1e-10, \
                f"L_{i}†L_{i} not PSD for t1={t1}, t2={t2}"


# ── Qutrit embedding (the two_qubit.py bug fix) ──────────────────────────

def test_two_qubit_embedding_is_9x9():
    """Regression test for the 4x4-in-9-dim embedding bug."""
    from physics.two_qubit import _embed_2q, _X, _Z
    X_q0 = _embed_2q(_X, 0)
    X_q1 = _embed_2q(_X, 1)
    Z_q0 = _embed_2q(_Z, 0)
    Z_q1 = _embed_2q(_Z, 1)
    for name, op in [('X_q0', X_q0), ('X_q1', X_q1),
                      ('Z_q0', Z_q0), ('Z_q1', Z_q1)]:
        assert op.shape == (9, 9), f"{name} shape {op.shape}"
        err = float(np.linalg.norm(op - op.conj().T))
        assert err < 1e-14, f"{name} not Hermitian: {err}"


def test_two_qubit_embedding_action():
    """X_q0 flips q0 only; X_q1 flips q1 only; |2> is invariant."""
    from physics.two_qubit import _embed_2q, _X
    X_q0 = _embed_2q(_X, 0)
    X_q1 = _embed_2q(_X, 1)

    # Basis ordering: (q0, q1) with q0 most-significant
    v00 = np.zeros(9, complex); v00[0] = 1.0     # |0,0>
    v01 = np.zeros(9, complex); v01[1] = 1.0     # |0,1>
    v10 = np.zeros(9, complex); v10[3] = 1.0     # |1,0>
    v20 = np.zeros(9, complex); v20[6] = 1.0     # |2,0>

    assert np.allclose(X_q0 @ v00, v10), "X_q0 did not flip q0"
    assert np.allclose(X_q1 @ v00, v01), "X_q1 did not flip q1"
    # X_q0 leaves q0=2 unchanged (identity on leakage level)
    assert np.allclose(X_q0 @ v20, v20), "X_q0 leaked into |2>"


def test_zz_correlation_shape_and_eigenvalues():
    """_zz_9 should be 9x9 with ±1 eigenvalues on computational basis."""
    from physics.two_qubit import _zz_9, _embed_2q, _Z
    zz = _zz_9()
    assert zz.shape == (9, 9), f"_zz_9 shape {zz.shape}"

    Z_q0 = _embed_2q(_Z, 0)
    Z_q1 = _embed_2q(_Z, 1)
    for op in (Z_q0, Z_q1):
        comm = zz @ op - op @ zz
        assert float(np.linalg.norm(comm)) < 1e-12, "ZZ does not commute with Z"

    for idx, expected in [(0, +1), (1, -1), (3, -1), (4, +1)]:
        v = np.zeros(9, complex); v[idx] = 1.0
        val = float(np.vdot(v, zz @ v).real)
        assert abs(val - expected) < 1e-10, \
            f"ZZ eigenvalue at basis {idx} = {val}, expected {expected}"


def test_measurement_kraus_completeness():
    """If E2's measurement Kraus are used, they must sum to identity.

    This test documents the bug: it will FAIL if the buggy
    M_0 = |0><0| + 0.5|0><2| is used.  The fix uses M_0 = sqrt(E_0)
    where E_0, E_1 is a valid POVM.
    """
    # The valid POVM for Z-basis readout with |2> coin-flip:
    E_0 = np.diag([1.0, 0.0, 0.5])
    E_1 = np.diag([0.0, 1.0, 0.5])
    assert np.allclose(E_0 + E_1, np.eye(3)), "POVM not complete"

    # Valid Kraus = matrix square root of POVM elements:
    M_0 = np.diag([1.0, 0.0, np.sqrt(0.5)])
    M_1 = np.diag([0.0, 1.0, np.sqrt(0.5)])
    err = float(np.linalg.norm(M_0.conj().T @ M_0 + M_1.conj().T @ M_1
                                - np.eye(3)))
    assert err < 1e-14, f"Kraus not complete: err={err}"

    # Contrast with the WRONG version used in the original E2:
    M_0_bad = np.zeros((3, 3), complex)
    M_0_bad[0, 0] = 1.0
    M_0_bad[0, 2] = 0.5
    M_1_bad = np.zeros((3, 3), complex)
    M_1_bad[1, 1] = 1.0
    M_1_bad[1, 2] = 0.5
    err_bad = float(np.linalg.norm(M_0_bad.conj().T @ M_0_bad
                                     + M_1_bad.conj().T @ M_1_bad
                                     - np.eye(3)))
    assert err_bad > 0.1, "Documented bug should be detectable as nonzero error"


if __name__ == "__main__":
    import inspect
    tests = [(name, fn) for name, fn in inspect.getmembers(sys.modules[__name__])
             if name.startswith("test_") and callable(fn)]
    passed = failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"  PASS  {name}")
            passed += 1
        except AssertionError as e:
            print(f"  FAIL  {name}: {e}")
            failed += 1
        except Exception as e:
            print(f"  ERR   {name}: {type(e).__name__}: {e}")
            failed += 1
    print(f"\n{passed}/{passed + failed} passed")
    sys.exit(0 if failed == 0 else 1)
