"""
VQE Demo: Simplified Energy Preservation Benchmark
====================================================
Benchmarks Quantum TurboQuant on a simplified variational quantum
eigensolver workload. Uses the ACTUAL compressor (not simulated noise)
to show real energy preservation characteristics.

Uses a synthetic structured state and a diagonal Hamiltonian.
Real molecular Hamiltonians (from Qiskit Nature or PySCF) would be
a stronger test due to off-diagonal coupling terms.

Chemical accuracy threshold: 1.6 mHa (milliHartree).

Author: Paul Raspey
License: MIT
"""

import numpy as np
from quantum_turbo_quant import QuantumTurboQuant, CompressionConfig


def generate_structured_state(dim: int, seed: int = 42) -> np.ndarray:
    """
    Generate a structured quantum state that mimics VQE output.

    Real VQE states are not random. They have structure from the
    ansatz circuit (e.g. UCCSD). We simulate this by creating a
    state with exponentially decaying amplitudes and structured phases,
    which better approximates molecular ground states than uniform random.
    """
    rng = np.random.RandomState(seed)

    # Exponentially decaying amplitudes (ground state dominance)
    amplitudes = np.exp(-0.05 * np.arange(dim))
    amplitudes += rng.uniform(0, 0.1, dim)

    # Structured phases (not random; correlated like real chemistry)
    phases = np.cumsum(rng.uniform(-0.3, 0.3, dim))

    state = amplitudes * np.exp(1j * phases)
    state /= np.linalg.norm(state)
    return state


def run_h2o_benchmark():
    print("VQE Demo: Simplified Energy Preservation Benchmark")
    print("=" * 55)

    # 8-qubit simulation: 2^8 = 256 dimensional Hilbert space
    # Note: this uses a synthetic state and diagonal Hamiltonian,
    # not actual H2O molecular data from Qiskit Nature or PySCF.
    dim = 256
    state = generate_structured_state(dim)

    # Diagonal Hamiltonian (NOT a real H2O Hamiltonian)
    # Real molecular Hamiltonians are sparse with off-diagonal coupling
    # terms that create entanglement. A diagonal H is much easier because
    # the eigenstates are computational basis states. This benchmark only
    # tests whether the compressor preserves diagonal expectation values.
    H = np.diag(np.linspace(-76.0, -75.0, dim))  # energy scale ~water ground state
    true_energy = np.real(np.vdot(state, H @ state))

    print(f"\nHilbert space dimension: {dim} (8 qubits)")
    print(f"True ground state energy: {true_energy:.6f} Ha")

    # Sweep bit depths
    print(f"\n{'Bits':>6s}  {'Fidelity':>10s}  {'Delta (mHa)':>12s}  {'Ratio':>6s}  {'Status':>8s}")
    print("-" * 55)

    for bits_a in [7, 8, 9, 10]:
        config = CompressionConfig(bits_angles=bits_a, bits_phases=6)
        qtq = QuantumTurboQuant(config).fit(dim)

        compressed = qtq.compress(state)
        recon = qtq.decompress(compressed)

        recon_energy = np.real(np.vdot(recon, H @ recon))
        fid = qtq.fidelity(state, recon)
        delta_mha = abs(true_energy - recon_energy) * 1000
        ratio = qtq.compression_ratio(dim)

        status = "PASS" if delta_mha < 1.6 else f"{delta_mha:.1f}mHa"
        print(f"  {bits_a:>4d}  {fid:>10.6f}  {delta_mha:>12.4f}  {ratio['ratio']:>5.1f}x  {status:>8s}")

    print("\n" + "=" * 55)
    print("Notes:")
    print("  Chemical accuracy = 1.6 mHa")
    print("  Energy error ~ ||H|| * sqrt(1 - F)")
    print("  Higher bits = better fidelity but lower compression ratio")
    print("  For real molecular Hamiltonians, use Qiskit Nature or PySCF")


if __name__ == "__main__":
    run_h2o_benchmark()
