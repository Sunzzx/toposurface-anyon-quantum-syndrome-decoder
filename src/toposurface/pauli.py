"""Pauli algebra and binary symplectic representation for topological quantum error correction.

Represents n-qubit Pauli operators as symplectic binary vectors (u, v) in F_2^{2n},
where P = i^phase * X^u * Z^v."""

from __future__ import annotations
from dataclasses import dataclass
from typing import Sequence, Union
import numpy as np


@dataclass(frozen=True)
class PauliString:
    n_qubits: int
    x: np.ndarray  # boolean array shape (n_qubits,)
    z: np.ndarray  # boolean array shape (n_qubits,)
    phase: int = 0  # Global phase power: i^phase where phase in {0, 1, 2, 3}

    def __post_init__(self) -> None:
        if not isinstance(self.x, np.ndarray) or self.x.dtype != bool:
            object.__setattr__(self, 'x', np.asarray(self.x, dtype=bool))
        if not isinstance(self.z, np.ndarray) or self.z.dtype != bool:
            object.__setattr__(self, 'z', np.asarray(self.z, dtype=bool))
        if len(self.x) != self.n_qubits or len(self.z) != self.n_qubits:
            raise ValueError(f"Arrays x ({len(self.x)}) and z ({len(self.z)}) must match n_qubits ({self.n_qubits})")
        object.__setattr__(self, 'phase', int(self.phase) % 4)

    @classmethod
    def identity(cls, n_qubits: int) -> PauliString:
        return cls(
            n_qubits=n_qubits,
            x=np.zeros(n_qubits, dtype=bool),
            z=np.zeros(n_qubits, dtype=bool),
            phase=0,
        )

    @classmethod
    def from_string(cls, s: str) -> PauliString:
        s = s.strip().upper()
        n = len(s)
        x = np.zeros(n, dtype=bool)
        z = np.zeros(n, dtype=bool)
        for i, ch in enumerate(s):
            if ch == 'I':
                pass
            elif ch == 'X':
                x[i] = True
            elif ch == 'Z':
                z[i] = True
            elif ch == 'Y':
                x[i] = True
                z[i] = True
            else:
                raise ValueError(f"Invalid Pauli character: '{ch}'")
        return cls(n_qubits=n, x=x, z=z, phase=0)

    @classmethod
    def single_qubit(cls, n_qubits: int, target: int, pauli: str) -> PauliString:
        if not (0 <= target < n_qubits):
            raise IndexError(f"Target index {target} out of range [0, {n_qubits})")
        pauli = pauli.upper()
        x = np.zeros(n_qubits, dtype=bool)
        z = np.zeros(n_qubits, dtype=bool)
        if pauli == 'X':
            x[target] = True
        elif pauli == 'Z':
            z[target] = True
        elif pauli == 'Y':
            x[target] = True
            z[target] = True
        elif pauli == 'I':
            pass
        else:
            raise ValueError(f"Unknown Pauli: {pauli}")
        return cls(n_qubits=n_qubits, x=x, z=z, phase=0)

    def weight(self) -> int:
        return int(np.count_nonzero(self.x | self.z))

    def commutes_with(self, other: PauliString) -> bool:
        if self.n_qubits != other.n_qubits:
            raise ValueError(f"Dimension mismatch: {self.n_qubits} vs {other.n_qubits}")
        prod = (np.dot(self.x.astype(int), other.z.astype(int)) +
                np.dot(self.z.astype(int), other.x.astype(int))) % 2
        return bool(prod == 0)

    def __mul__(self, other: PauliString) -> PauliString:
        if self.n_qubits != other.n_qubits:
            raise ValueError(f"Dimension mismatch: {self.n_qubits} vs {other.n_qubits}")
        new_x = self.x ^ other.x
        new_z = self.z ^ other.z

        phase_accum = self.phase + other.phase
        for i in range(self.n_qubits):
            x1, z1 = self.x[i], self.z[i]
            x2, z2 = other.x[i], other.z[i]
            if not x1 and not z1:
                continue
            if not x2 and not z2:
                continue
            p1 = (1 if x1 else 0) + (2 if z1 else 0)
            p2 = (1 if x2 else 0) + (2 if z2 else 0)
            if p1 == p2:
                pass
            elif p1 == 1 and p2 == 2:
                phase_accum += 3  # X * Z = -i Y
            elif p1 == 2 and p2 == 1:
                phase_accum += 1  # Z * X = i Y
            elif p1 == 1 and p2 == 3:
                phase_accum += 1  # X * Y = i Z
            elif p1 == 3 and p2 == 1:
                phase_accum += 3  # Y * X = -i Z
            elif p1 == 2 and p2 == 3:
                phase_accum += 3  # Z * Y = -i X
            elif p1 == 3 and p2 == 2:
                phase_accum += 1  # Y * Z = i X

        return PauliString(n_qubits=self.n_qubits, x=new_x, z=new_z, phase=phase_accum % 4)

    def to_string(self) -> str:
        res = []
        for i in range(self.n_qubits):
            xi, zi = self.x[i], self.z[i]
            if xi and zi:
                res.append('Y')
            elif xi:
                res.append('X')
            elif zi:
                res.append('Z')
            else:
                res.append('I')
        s = ''.join(res)
        phase_prefix = {0: '', 1: 'i*', 2: '-', 3: '-i*'}[self.phase]
        return f"{phase_prefix}{s}" if phase_prefix else s

    def __str__(self) -> str:
        return self.to_string()

    def __repr__(self) -> str:
        return f"PauliString('{self.to_string()}')"
