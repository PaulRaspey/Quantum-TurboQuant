"""
Autonomous Thermal-Quantum Scheduler (ATQS) v0.1
=================================================
Concept demo: scheduling compute tasks based on thermal
harvesting potential. Uses hardcoded parameters to illustrate
the idea of routing heavy compute (like state compression)
to nodes where waste heat recovery is most efficient.

Author: Paul Raspey
License: MIT
"""

from uahp_thermal import ThermalNode, ThermalOptimizer


def run_atqs_simulation():
    print("ATQS: Autonomous Thermal-Quantum Scheduler")
    print("=" * 50)

    # 1. Setup the Thermal Grid
    optimizer = ThermalOptimizer()
    nodes = [
        ThermalNode(id="Rack-A-GPU-01", t_chip=85.0, t_ambient=25.0),
        ThermalNode(id="Rack-B-QPU-02", t_chip=45.0, t_ambient=25.0),
    ]

    # 2. Monitor Recovery Potential
    print("\nMonitoring Thermal Recovery Potential...")
    best_node_id = optimizer.select_best_recovery_node(nodes)
    best_node = [n for n in nodes if n.id == best_node_id][0]

    efficiency = optimizer.get_recovery_efficiency(best_node)
    print(f"Optimal Node: {best_node_id}")
    print(f"Recovery Potential: {efficiency*100:.2f}%")

    # 3. Schedule High-Intensity Task
    # TurboQuant compression requires compute. Compute creates heat.
    # By running it on the best recovery node, we subsidize
    # the cost of the compression with harvested waste heat.
    print(f"\nScheduling 8-Qubit H2O Simulation on {best_node_id}...")

    # Simulate a Waste-to-Compute Cycle
    energy_in = 100.0  # Joules
    energy_recovered = energy_in * efficiency
    ops_performed = 1e9  # 1 Giga-op

    nzcc = optimizer.compute_nzcc(ops_performed, energy_in, energy_recovered)
    print(f"Cycle Complete | NZCC Score: {nzcc:.2e}")
    print(f"Energy Recovered: {energy_recovered:.4f} J")

    print("\nATQS Status: OPTIMIZED")
    print("=" * 50)


if __name__ == "__main__":
    run_atqs_simulation()
