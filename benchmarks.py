from pathlib import Path
import sys


sys.path.insert(0, str(Path(__file__).resolve().parent))



import matplotlib.pyplot as plt
import numpy as np
from src.physics.constants import G
from src.physics.energy import compute_total_energy
from src.physics.integrators import rk4_step, step_velocity_verlet


def run_benchmark(orbits: int = 80, dt: float = 0.002):
    # Setup Sun and Earth analog
    masses = np.array([1.0, 3.003e-6], dtype=np.float64)
    pos_init = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float64)
    vel_init = np.array(
        [[0.0, 0.0, 0.0], [0.0, 2.0 * np.pi, 0.0]], dtype=np.float64
    )

    steps = int(orbits / dt)
    time_pts = np.linspace(0, orbits, steps)

    e0 = compute_total_energy(pos_init, vel_init, masses, G)

    drift_rk4 = np.zeros(steps)
    drift_vv = np.zeros(steps)

    # Run RK4
    print(f"Running RK4 ({steps} steps)...")
    r_rk, v_rk = pos_init.copy(), vel_init.copy()
    for i in range(steps):
        r_rk, v_rk = rk4_step(r_rk, v_rk, masses, dt=dt, G=G)
        drift_rk4[i] = abs(
            (compute_total_energy(r_rk, v_rk, masses, G) - e0) / e0
        )

    # Run Velocity-Verlet
    print(f"Running Velocity-Verlet ({steps} steps)...")
    r_vv, v_vv = pos_init.copy(), vel_init.copy()
    for i in range(steps):
        r_vv, v_vv = step_velocity_verlet(r_vv, v_vv, masses, dt=dt, G=G)
        drift_vv[i] = abs(
            (compute_total_energy(r_vv, v_vv, masses, G) - e0) / e0
        )

    # Save plot directly in the project root
    plt.figure(figsize=(10, 5))
    plt.semilogy(
        time_pts,
        drift_rk4,
        label="RK4 (4th-order Runge-Kutta)",
        color="crimson",
        lw=1.2,
    )
    plt.semilogy(
        time_pts, drift_vv, label="Velocity-Verlet", color="royalblue", lw=1.2
    )

    plt.xlabel("Orbits (Years)")
    plt.ylabel("Relative Energy Drift |dE / E0|")
    plt.title("Long-Term Energy Error: RK4 vs. Velocity-Verlet")
    plt.grid(True, which="both", ls="--", alpha=0.5)
    plt.legend()
    plt.tight_layout()

    # Saves to star-system-nbody-sim/figure1_drift.png
    plt.savefig("figure1_drift.png", dpi=300)
    print("Done! Plot saved as figure1_drift.png in your project folder.")


run_benchmark(orbits=80, dt=0.002)
