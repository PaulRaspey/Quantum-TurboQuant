"""
Quantum TurboQuant: Complex Hyperspherical + WHT State Compressor
=================================================================
Extends Google's TurboQuant (PolarQuant + QJL) to complex quantum
state vectors. Explores whether classical compression techniques
transfer to complex Hilbert space data.

Pipeline:
  1. Complex Hyperspherical Encoding (magnitude + phases + angles)
  2. Walsh-Hadamard Transform rotation (decorrelation)
  3. Self-calibrated uniform quantization (per-vector WHT range)
  4. Optional QJL residual correction (disabled at high bit depths)

Design choices:
  - Global phase factored out (physically irrelevant for pure states)
  - Per-vector quantizer range stored in payload (no calibration dependency)
  - Epsilon-guarded renormalization to maintain unit norm
  - Fidelity metric: |<psi|phi>|^2 (quantum state overlap)

Author: Paul Raspey
License: MIT
"""

import numpy as np
from typing import Tuple, Optional, Dict
from dataclasses import dataclass, field


@dataclass
class CompressionConfig:
    """Configuration for Quantum TurboQuant compression."""
    bits_angles: int = 9        # Bits for hyperspherical angle quantization
    bits_phases: int = 6        # Bits for phase quantization
    use_qjl: bool = False       # QJL residual correction (off by default at high bits)
    n_projections: int = None   # QJL projections (default: dim // 4)
    seed: int = 42


class ComplexHypersphericalEncoder:
    """
    Maps vectors from C^d to complex hyperspherical coordinates.

    For a complex vector z in C^d, we encode:
      - Magnitude: ||z||
      - Global phase: arg(z_0) (factored out for projective invariance)
      - Component phases: arg(z_k) for k >= 1
      - Hyperspherical angles: generalized polar coords on |z|
    """

    def __init__(self, dimension: int):
        self.dim = dimension

    def encode(self, vector: np.ndarray) -> Tuple[float, float, np.ndarray, np.ndarray]:
        """
        Encode complex vector to hyperspherical coordinates.

        Returns:
            magnitude, global_phase, component_phases (d-1), angles (d-1)
        """
        if not np.iscomplexobj(vector):
            vector = vector.astype(complex)

        magnitude = np.linalg.norm(vector)
        if magnitude < 1e-12:
            return 0.0, 0.0, np.zeros(self.dim - 1), np.zeros(self.dim - 1)

        normalized = vector / magnitude

        # Global phase invariance: factor out phase of first component
        global_phase = np.angle(normalized[0])
        normalized = normalized * np.exp(-1j * global_phase)

        phases = np.angle(normalized)[1:]  # d-1 phases (first is now 0)
        mags = np.abs(normalized)

        angles = self._cartesian_to_hyperspherical(mags)
        return magnitude, global_phase, phases, angles

    def decode(self, magnitude: float, global_phase: float,
               phases: np.ndarray, angles: np.ndarray) -> np.ndarray:
        """Decode from hyperspherical coordinates back to complex vector."""
        mags = self._hyperspherical_to_cartesian(angles)

        full_phases = np.concatenate(([global_phase], phases + global_phase))
        vector = magnitude * mags * np.exp(1j * full_phases)

        # Renormalize to stay on the unit hypersphere
        norm = np.linalg.norm(vector)
        if norm > 1e-12:
            vector = vector * (magnitude / norm)

        return vector

    def _cartesian_to_hyperspherical(self, mags: np.ndarray) -> np.ndarray:
        d = len(mags)
        angles = np.zeros(d - 1)
        for k in range(d - 1):
            r_k = np.sqrt(np.sum(mags[k + 1:] ** 2))
            if abs(r_k) < 1e-12 and abs(mags[k]) < 1e-12:
                angles[k] = 0.0
            else:
                angles[k] = np.arctan2(r_k, mags[k])
        return angles

    def _hyperspherical_to_cartesian(self, angles: np.ndarray) -> np.ndarray:
        d = len(angles) + 1
        mags = np.zeros(d)
        cum_sin = 1.0
        for k in range(d - 1):
            mags[k] = cum_sin * np.cos(angles[k])
            cum_sin *= np.sin(angles[k])
        mags[-1] = cum_sin
        return mags


class WalshHadamardRotation:
    """
    Fast Walsh-Hadamard Transform with random sign flips.
    O(d log d) orthogonal rotation for coordinate decorrelation.
    """

    def __init__(self, dimension: int, seed: int = 42):
        assert dimension & (dimension - 1) == 0, "Dimension must be power of 2"
        self.dim = dimension
        self.rng = np.random.RandomState(seed)
        self.signs = self.rng.choice([-1, 1], size=dimension)

    def forward(self, vector: np.ndarray) -> np.ndarray:
        v = vector * self.signs
        v = self._fwht(v)
        return v / np.sqrt(self.dim)

    def inverse(self, vector: np.ndarray) -> np.ndarray:
        v = self._fwht(vector) / np.sqrt(self.dim)
        return v * self.signs

    def _fwht(self, vector: np.ndarray) -> np.ndarray:
        v = vector.copy()
        h = 1
        while h < self.dim:
            for i in range(0, self.dim, h * 2):
                for j in range(i, i + h):
                    x = v[j]
                    y = v[j + h]
                    v[j] = x + y
                    v[j + h] = x - y
            h *= 2
        return v


class CalibratedUniformQuantizer:
    """
    Uniform quantizer with range calibrated to actual data distribution.

    Unlike Lloyd-Max (which assumes Gaussian), this quantizer fits its
    range to the observed min/max of the WHT output during fit().
    """

    def __init__(self, num_bits: int, range_min: float = -np.pi, range_max: float = np.pi):
        self.num_bits = num_bits
        self.num_levels = 2 ** num_bits
        self.set_range(range_min, range_max)

    def set_range(self, range_min: float, range_max: float):
        margin = 0.05 * (range_max - range_min)
        self.range_min = range_min - margin
        self.range_max = range_max + margin
        self.step = (self.range_max - self.range_min) / self.num_levels
        self.centroids = np.linspace(
            self.range_min + self.step / 2,
            self.range_max - self.step / 2,
            self.num_levels
        )

    def quantize(self, value: float) -> int:
        value = np.clip(value, self.range_min, self.range_max)
        idx = int((value - self.range_min) / self.step)
        return min(idx, self.num_levels - 1)

    def dequantize(self, idx: int) -> float:
        return self.centroids[idx]


class UniformCircularQuantizer:
    """Uniform quantizer for circular (phase) data in [-pi, pi]."""

    def __init__(self, num_bits: int):
        self.num_bits = num_bits
        self.num_levels = 2 ** num_bits
        self.step = 2 * np.pi / self.num_levels

    def quantize(self, value: float) -> int:
        value = (value + np.pi) % (2 * np.pi) - np.pi
        idx = int(np.floor((value + np.pi) / self.step))
        return min(idx, self.num_levels - 1)

    def dequantize(self, idx: int) -> float:
        return -np.pi + (idx + 0.5) * self.step


class QuantizedJohnsonLindenstrauss:
    """
    QJL: 1-bit quantized random projection for residual compression.
    Optional component. At high bit depths (>= 8), QJL noise often
    exceeds the residual it is trying to correct.
    """

    def __init__(self, dimension: int, n_projections: int = None, seed: int = 42):
        self.dim = dimension
        self.n_proj = n_projections or (dimension // 4)
        self.rng = np.random.RandomState(seed)
        self.projection_matrix = self.rng.randn(self.n_proj, dimension) / np.sqrt(self.n_proj)

    def encode(self, residual: np.ndarray) -> np.ndarray:
        projections = self.projection_matrix @ residual
        return (projections >= 0).astype(np.uint8)

    def decode(self, signs: np.ndarray) -> np.ndarray:
        signs_pm = 2 * signs.astype(float) - 1
        return self.projection_matrix.T @ signs_pm


class QuantumTurboQuant:
    """
    Quantum state vector compressor.

    Combines complex hyperspherical encoding, WHT decorrelation,
    calibrated quantization, and optional QJL residual correction.
    """

    def __init__(self, config: CompressionConfig = None):
        self.config = config or CompressionConfig()
        self.angle_quantizer = None
        self.phase_quantizer = None
        self.qjl = None
        self._fitted = False

    def fit(self, dimension: int):
        """
        Initialize compressor for a given dimension.

        The quantizer range is determined per-vector at compress time
        (self-calibrated). This costs 128 bits in the payload (two float64
        for min/max) but eliminates any dependence on calibration data
        matching the vectors being compressed.
        """
        self.orig_dim = dimension
        self.padded_dim = 2 ** int(np.ceil(np.log2(dimension)))

        self.hypersphere = ComplexHypersphericalEncoder(self.padded_dim)
        self.rotation = WalshHadamardRotation(self.padded_dim, seed=self.config.seed)

        # Phase quantizer: uniform circular in [-pi, pi] (fixed range, no calibration needed)
        self.phase_quantizer = UniformCircularQuantizer(self.config.bits_phases)

        # QJL (optional)
        if self.config.use_qjl:
            n_proj = self.config.n_projections or (self.padded_dim // 4)
            self.qjl = QuantizedJohnsonLindenstrauss(
                self.padded_dim, n_proj, seed=self.config.seed + 1
            )

        self._fitted = True
        return self

    def compress(self, vector: np.ndarray) -> Dict:
        """Compress a quantum state vector (self-calibrated)."""
        assert self._fitted, "Call fit() before compress()"

        # Pad to power of 2
        if len(vector) < self.padded_dim:
            vector_padded = np.zeros(self.padded_dim, dtype=vector.dtype)
            vector_padded[:len(vector)] = vector
        else:
            vector_padded = vector

        # Hyperspherical encoding with global phase invariance
        magnitude, global_phase, phases, angles = self.hypersphere.encode(vector_padded)

        # Quantize phases (circular, fixed range)
        phases_q = np.array(
            [self.phase_quantizer.quantize(p) for p in phases], dtype=np.uint16
        )

        # WHT rotation on ALL padded_dim values
        angles_full = np.zeros(self.padded_dim)
        angles_full[:len(angles)] = angles
        angles_rot = self.rotation.forward(angles_full)

        # Self-calibrate: compute quantizer range from THIS vector's WHT output
        rot_min = float(np.min(angles_rot))
        rot_max = float(np.max(angles_rot))
        angle_quantizer = CalibratedUniformQuantizer(
            self.config.bits_angles, range_min=rot_min, range_max=rot_max
        )

        # Quantize ALL rotated angles
        angles_q = np.array(
            [angle_quantizer.quantize(a) for a in angles_rot], dtype=np.uint16
        )

        result = {
            'magnitude': float(magnitude),
            'global_phase': float(global_phase),
            'phases_q': phases_q,
            'angles_q': angles_q,
            'rot_min': rot_min,
            'rot_max': rot_max,
            'orig_dim': self.orig_dim,
        }

        # Optional QJL residual
        if self.config.use_qjl and self.qjl is not None:
            angles_recon = np.array(
                [angle_quantizer.dequantize(idx) for idx in angles_q]
            )
            residual = angles_rot - angles_recon
            result['qjl_signs'] = self.qjl.encode(residual)

        return result

    def decompress(self, compressed: Dict) -> np.ndarray:
        """Decompress back to quantum state vector."""
        # Reconstruct quantizer from stored range
        angle_quantizer = CalibratedUniformQuantizer(
            self.config.bits_angles,
            range_min=compressed['rot_min'],
            range_max=compressed['rot_max']
        )

        # Dequantize angles
        angles_rot = np.array(
            [angle_quantizer.dequantize(idx) for idx in compressed['angles_q']]
        )

        # Optional QJL residual correction
        if self.config.use_qjl and self.qjl is not None and 'qjl_signs' in compressed:
            residual_est = self.qjl.decode(compressed['qjl_signs'])
            angles_rot = angles_rot + residual_est

        # Inverse WHT (on full padded_dim)
        angles_full = self.rotation.inverse(angles_rot)
        angles = angles_full[:self.padded_dim - 1]

        # Dequantize phases
        phases = np.array(
            [self.phase_quantizer.dequantize(idx) for idx in compressed['phases_q']]
        )

        # Decode from hyperspherical
        vector = self.hypersphere.decode(
            compressed['magnitude'],
            compressed['global_phase'],
            phases,
            angles
        )

        return vector[:compressed['orig_dim']]

    def compression_ratio(self, original_dim: int) -> Dict[str, float]:
        """
        Calculate compression ratio.

        Original: d complex128 = d * 128 bits
        Compressed: magnitude(64) + global_phase(64) + rot_range(128)
                    + phases(d-1)*bits_phases + angles(padded_dim)*bits_angles
                    + optional QJL
        """
        original_bits = 128 * original_dim

        padded = 2 ** int(np.ceil(np.log2(original_dim)))
        compressed_bits = (
            64 +                                         # magnitude
            64 +                                         # global_phase
            128 +                                        # rot_min + rot_max
            (original_dim - 1) * self.config.bits_phases +  # phases
            padded * self.config.bits_angles                # angles (full padded)
        )
        if self.config.use_qjl:
            n_proj = self.config.n_projections or (padded // 4)
            compressed_bits += n_proj  # 1-bit signs

        return {
            'ratio': original_bits / compressed_bits,
            'original_bits': original_bits,
            'compressed_bits': compressed_bits,
        }

    def fidelity(self, original: np.ndarray, reconstructed: np.ndarray) -> float:
        """
        Quantum state fidelity: F = |<psi|phi>|^2

        For pure states this is the squared overlap.
        F = 1.0 means identical states (up to global phase).
        """
        # Normalize both
        o = original / np.linalg.norm(original)
        r = reconstructed / np.linalg.norm(reconstructed)
        return float(np.abs(np.vdot(o, r)) ** 2)


# ============================================================
# Demo
# ============================================================
def demo():
    print("Quantum TurboQuant: Complex Hyperspherical State Compressor")
    print("=" * 60)

    for dim in [32, 64, 128, 256, 512]:
        config = CompressionConfig(bits_angles=9, bits_phases=6, use_qjl=False)
        rng = np.random.RandomState(42)
        vec = rng.randn(dim) + 1j * rng.randn(dim)
        vec /= np.linalg.norm(vec)

        qtq = QuantumTurboQuant(config).fit(dim)
        compressed = qtq.compress(vec)
        recon = qtq.decompress(compressed)

        fid = qtq.fidelity(vec, recon)
        ratio = qtq.compression_ratio(dim)

        status = "PASS" if fid >= 0.99 else "FAIL"
        print(f"  dim={dim:>4d}  fidelity={fid:.6f}  ratio={ratio['ratio']:.1f}x  [{status}]")

    print("=" * 60)


if __name__ == "__main__":
    demo()
