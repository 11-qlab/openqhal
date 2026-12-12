"""Phase 5: H2 molecule ground state energy."""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from qhal_plus.research import H2Molecule, jordan_wigner_hamiltonian


def test_h2_hamiltonian_is_hermitian():
    H = H2Molecule(0.735).hamiltonian_4x4()
    assert np.allclose(H, H.conj().T)


def test_h2_hamiltonian_is_real_symmetric():
    """The XX+YY combination is real symmetric; H should be too."""
    H = H2Molecule(0.735).hamiltonian_4x4()
    assert np.allclose(H.imag, 0.0, atol=1e-10)


def test_h2_electronic_energy():
    """Electronic-only ground state: ~-1.851 Hartree."""
    from qhal_plus.research.h2_molecule import electronic_ground_state_energy
    E_elec = electronic_ground_state_energy(0.735)
    assert abs(E_elec - (-1.851)) < 0.02, f"E_elec = {E_elec:.4f}"


def test_h2_nuclear_repulsion():
    """Nuclear repulsion at R=0.735 Å: 1/1.389 Bohr = 0.720 Hartree."""
    from qhal_plus.research.h2_molecule import nuclear_repulsion_energy
    E_nuc = nuclear_repulsion_energy(0.735)
    assert abs(E_nuc - 0.720) < 0.005, f"E_nuc = {E_nuc:.4f}"


def test_h2_total_ground_state_is_correct():
    """Reference: E0_total ≈ -1.137 Hartree at R=0.735 Å (O'Malley 2016).

    Tolerance 0.02 Hartree accommodates the ~5-significant-figure
    precision of our interpolated electronic coefficients.
    """
    from qhal_plus.research.h2_molecule import ground_state_energy
    E0 = ground_state_energy(0.735)
    assert abs(E0 - (-1.137)) < 0.02, f"E0 = {E0:.4f}, expected ≈ -1.137 ± 0.02"


def test_h2_ground_state_is_negative():
    """H2 ground state is a bound state; E0 < 0 obviously."""
    from qhal_plus.research.h2_molecule import ground_state_energy
    assert ground_state_energy(0.735) < 0.0


def test_h2_pauli_decomposition_matches_matrix():
    """Express H as Pauli sum, verify it reconstructs the matrix."""
    from qhal_plus.research.h2_molecule import H2Molecule
    m = H2Molecule(0.735)
    H_matrix = m.hamiltonian_4x4()
    H_pauli = jordan_wigner_hamiltonian(m.coeffs)
    assert np.allclose(H_matrix, H_pauli, atol=1e-10)


def _run_all():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print(f"OK  {t.__name__}")
    print(f"\n{len(tests)} Phase-5 H2 tests passed.")


if __name__ == "__main__":
    _run_all()
