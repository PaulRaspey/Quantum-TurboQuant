"""
UAHP Extension: Thermal Energy Recovery and Carnot Routing
==========================================================
Concept demo: thermal-aware compute routing for datacenters.
Extends the Universal Agent Handshake Protocol (UAHP) into the
physical layer with thermal harvesting awareness.

Uses simplified Carnot/Seebeck models with hardcoded parameters.
Real TEG performance depends on material properties, geometry,
and operating conditions not modeled here.

Concepts:
  - Carnot efficiency bounds on thermoelectric recovery
  - Seebeck/ZT figure of merit for TEG performance
  - Net-Zero Compute Coefficient (NZCC): compute ops per net joule

Author: Paul Raspey
License: MIT
"""

import numpy as np
from dataclasses import dataclass


@dataclass
class ThermalNode:
    """Represents a compute node with thermal telemetry."""
    id: str
    t_chip: float       # Chip temperature (Celsius)
    t_ambient: float    # Ambient temperature (Celsius)
    zt: float = 1.5     # TEG figure of merit (ZT)


class ThermalOptimizer:
    """
    Thermal-aware compute routing optimizer.

    Calculates energy recovery potential from waste heat using
    Carnot efficiency bounds and Seebeck/ZT characteristics.
    Routes UAHP handshakes to nodes with the highest thermal
    recovery potential.
    """

    def get_recovery_efficiency(self, node: ThermalNode) -> float:
        """
        Calculate thermal recovery efficiency using Carnot + Seebeck logic.

        The Carnot limit sets the theoretical maximum, and the ZT factor
        determines how close a real TEG can get.
        """
        tk_hot = node.t_chip + 273.15
        tk_cold = node.t_ambient + 273.15

        if tk_hot <= tk_cold:
            return 0.0

        carnot = (tk_hot - tk_cold) / tk_hot

        # Seebeck/ZT efficiency factor
        m = (np.sqrt(1 + node.zt) - 1) / (np.sqrt(1 + node.zt) + 1)
        return carnot * m

    def compute_nzcc(self, ops: float, input_j: float, recovered_j: float) -> float:
        """
        Net-Zero Compute Coefficient.

        NZCC = Operations / (Energy_In - Energy_Recovered)

        Higher is better. Approaches infinity as recovery approaches input
        (theoretical limit, never reached in practice).
        """
        net_energy = max(1e-9, input_j - recovered_j)
        return ops / net_energy

    def select_best_recovery_node(self, nodes: list) -> str:
        """Select the node with highest thermal recovery potential."""
        if not nodes:
            raise ValueError("No nodes provided")
        efficiencies = [(self.get_recovery_efficiency(n), n.id) for n in nodes]
        return sorted(efficiencies, reverse=True)[0][1]


def demo():
    print("UAHP Thermal Protocol Demo")
    print("=" * 50)

    optimizer = ThermalOptimizer()

    nodes = [
        ThermalNode(id="Rack-A-GPU-01", t_chip=85.0, t_ambient=25.0),
        ThermalNode(id="Rack-B-QPU-02", t_chip=45.0, t_ambient=25.0),
        ThermalNode(id="Rack-C-TPU-03", t_chip=72.0, t_ambient=22.0),
    ]

    print("\nNode Recovery Efficiencies:")
    for node in nodes:
        eff = optimizer.get_recovery_efficiency(node)
        print(f"  {node.id}: {eff*100:.2f}% (dT={node.t_chip - node.t_ambient:.0f}C)")

    best = optimizer.select_best_recovery_node(nodes)
    print(f"\nOptimal node for compute placement: {best}")

    # NZCC calculation
    energy_in = 100.0
    best_node = [n for n in nodes if n.id == best][0]
    energy_recovered = energy_in * optimizer.get_recovery_efficiency(best_node)
    nzcc = optimizer.compute_nzcc(1e9, energy_in, energy_recovered)
    print(f"NZCC (1 Giga-op): {nzcc:.2e}")

    print("=" * 50)


if __name__ == "__main__":
    demo()
