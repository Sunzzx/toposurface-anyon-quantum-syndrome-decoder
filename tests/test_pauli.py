import pytest
import numpy as np
from toposurface.pauli import PauliString


def test_pauli_identity():
    p = PauliString.identity(4)
    assert p.weight() == 0
    assert p.to_string() == 'IIII'
    assert p.n_qubits == 4


def test_single_qubit_creation():
    px = PauliString.single_qubit(3, 1, 'X')
    pz = PauliString.single_qubit(3, 1, 'Z')
    py = PauliString.single_qubit(3, 1, 'Y')
    assert px.to_string() == 'IXI'
    assert pz.to_string() == 'IZI'
    assert py.to_string() == 'IYI'
    assert px.weight() == 1


def test_commutation_relations():
    px = PauliString.single_qubit(2, 0, 'X')
    pz = PauliString.single_qubit(2, 0, 'Z')
    # X and Z on the same qubit anti-commute
    assert not px.commutes_with(pz)
    assert not pz.commutes_with(px)

    # X on qubit 0 and Z on qubit 1 commute
    pz1 = PauliString.single_qubit(2, 1, 'Z')
    assert px.commutes_with(pz1)


def test_multiplication_algebra():
    px = PauliString.single_qubit(1, 0, 'X')
    pz = PauliString.single_qubit(1, 0, 'Z')
    # X * Z = -i Y (phase 3)
    prod_xz = px * pz
    assert prod_xz.to_string() == '-i*Y'
    # Z * X = i Y (phase 1)
    prod_zx = pz * px
    assert prod_zx.to_string() == 'i*Y'
    # X * X = I
    assert (px * px).to_string() == 'I'
    # Z * Z = I
    assert (pz * pz).to_string() == 'I'


def test_from_string():
    p = PauliString.from_string('XYZI')
    assert p.weight() == 3
    assert p.to_string() == 'XYZI'
