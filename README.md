# Quantum TurboQuant

An experiment in extending Google's TurboQuant compression (PolarQuant + QJL) from real-valued LLM weights to complex quantum state vectors.

## What It Does

Compresses quantum state vectors (pure states in C^d) using a pipeline of:

1. **Complex Hyperspherical Encoding** with global phase factored out
2. **Walsh-Hadamard Transform** for coordinate decorrelation
3. **Self-calibrated Uniform Quantization** (per-vector WHT range stored in payload)
4. **Optional QJL residual correction** (disabled by default at high bit depths)

At 9-bit angle / 6-bit phase quantization: **>0.99 fidelity** across 32 to 512 dimensions, **~8x compression**, cross-validated on unseen vectors.

## Context

Google's TurboQuant achieves excellent compression on real-valued vectors with approximately Gaussian distributions. Quantum state vectors are harder: complex-valued, circular phase data, and the fidelity metric (squared overlap) is more sensitive than MSE.

This repo explores how far the same architectural ideas (hyperspherical encoding + WHT + quantization) can go when adapted for complex Hilbert space. The answer: 0.99 fidelity at ~8x, which is useful but not dramatic. Storing complex64 instead of complex128 gives you 2x for free with zero algorithmic complexity. Tensor network methods (MPS, DMRG) exploit entanglement structure and can achieve far better compression on real quantum states.

The value here is the implementation: clean code, self-calibrated (no dataset-dependent tuning), and honestly benchmarked including cross-validation on unseen vectors.

## Results

### Dimensional Scaling (9-bit angles, 6-bit phases)

| Dimension | Fidelity | Compression |
|-----------|----------|-------------|
| 32        | 0.9987   | 5.6x        |
| 64        | 0.9987   | 6.8x        |
| 128       | 0.9977   | 7.6x        |
| 256       | 0.9958   | 8.0x        |
| 512       | 0.9927   | 8.3x        |

### Cross-Validation (50 unseen vectors per dimension)

The honest test. The compressor is fitted once per dimension, then compresses 50 random vectors it has never seen. Self-calibration stores the per-vector WHT range in the payload (128-bit overhead).

| Dimension | Mean F   | Min F    | Max F    | Below 0.99 |
|-----------|----------|----------|----------|------------|
| 32        | 0.9991   | 0.9984   | 0.9995   | 0/50       |
| 64        | 0.9988   | 0.9983   | 0.9990   | 0/50       |
| 128       | 0.9980   | 0.9976   | 0.9983   | 0/50       |
| 256       | 0.9960   | 0.9954   | 0.9966   | 0/50       |
| 512       | 0.9922   | 0.9910   | 0.9930   | 0/50       |

### VQE Energy Preservation (256-dim, simplified diagonal Hamiltonian)

| Bits | Fidelity | Energy Error | Chemical Accuracy |
|------|----------|-------------|-------------------|
| 7    | 0.990    | 2.81 mHa    | No                |
| 8    | 0.998    | 1.76 mHa    | No                |
| 9    | 0.999    | 0.39 mHa    | Yes               |
| 10   | 0.999    | 0.46 mHa    | Yes               |

Chemical accuracy threshold: 1.6 milliHartree. This benchmark uses a diagonal Hamiltonian, which is significantly easier than real molecular Hamiltonians (sparse, non-diagonal, with off-diagonal coupling terms). Energy error scales as ||H|| * sqrt(1-F), so results will vary with problem structure.

## Files

| File | Description |
|------|-------------|
| `quantum_turbo_quant.py` | Core compressor: encoder, WHT, quantizers, compress/decompress |
| `benchmark.py` | Four benchmarks: scaling, bit sweep, VQE energy, cross-validation |
| `vqe_demo.py` | H2O VQE simulation with actual compression (not simulated noise) |
| `uahp_thermal.py` | UAHP Thermal Extension: Carnot routing and NZCC metric (concept demo) |
| `atqs_scheduler.py` | Autonomous Thermal-Quantum Scheduler (concept demo) |

## Usage

```python
from quantum_turbo_quant import QuantumTurboQuant, CompressionConfig
import numpy as np

# Create a quantum state
dim = 128
state = np.random.randn(dim) + 1j * np.random.randn(dim)
state /= np.linalg.norm(state)

# Compress
config = CompressionConfig(bits_angles=9, bits_phases=6)
qtq = QuantumTurboQuant(config).fit(dim)
compressed = qtq.compress(state)
reconstructed = qtq.decompress(compressed)

# Verify
fidelity = qtq.fidelity(state, reconstructed)
print(f"Fidelity: {fidelity:.6f}")
```

## Limitations

This compressor treats quantum state vectors as generic complex vectors. It does not exploit the entanglement structure, sparsity patterns, or symmetries that real quantum states have. Methods that do (tensor networks, matrix product states) will outperform this approach on structured quantum data.

Other limitations:

- **Pure states only.** Density matrix (mixed state) compression via Cholesky decomposition is designed but not wired to this working pipeline.
- **Synthetic benchmarks.** All tests use random or structured-random vectors, not output from real quantum simulators or QPUs. Integration with Qiskit Nature or PySCF would give more meaningful results.
- **No production serialization.** Apache Arrow integration is planned but not connected.
- **Fidelity compounds.** In iterative algorithms (VQE, QAOA), 0.99 fidelity per step compounds across iterations. This compressor is better suited for storage/transfer of final states than for mid-algorithm checkpointing.

The QJL residual correction is disabled by default because at 8+ bit quantization, the QJL reconstruction noise exceeds the quantization residual it is trying to correct.

## Connection to UAHP

The thermal protocol and ATQS scheduler are concept demos showing how compute-intensive compression could fit into the broader [UAHP](https://github.com/PaulRaspey/UAHP) ecosystem. The idea: thermal-aware routing places heavy compute on nodes with the highest energy recovery potential, using the Net-Zero Compute Coefficient (NZCC) as a placement metric.

These are working simulations with hardcoded parameters, not production integrations.

## Requirements

- Python 3.8+
- NumPy

No other dependencies for the core compressor.

## Author

Paul Raspey

## License

MIT
