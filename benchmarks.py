from pathlib import Path
import sys
import sqlite3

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

def plot_run_from_db(run_id: int, filename: str = "figure2_trappist_stability.png"):
    conn = sqlite3.connect("simulations.db")
    cur = conn.cursor()

    cur.execute(
        "SELECT system_name, planet_e_scale FROM runs WHERE run_id = ?",
        (run_id,),
    )
    row = cur.fetchone()
    if not row:
        print(f"No run found with run_id={run_id}")
        conn.close()
        return
    sys_name, e_scale = row

    cur.execute(
        "SELECT DISTINCT planet_name FROM snapshots WHERE run_id = ?",
        (run_id,),
    )
    planets = [r[0] for r in cur.fetchall()]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7), sharex=True)

    for p_name in planets:
        cur.execute(
            """
            SELECT time_yr, semi_major_axis, eccentricity
            FROM snapshots
            WHERE run_id = ? AND planet_name = ?
            ORDER BY time_yr ASC
            """,
            (run_id, p_name),
        )
        data = np.array(cur.fetchall(), dtype=np.float64)
        if len(data) > 0:
            ax1.plot(data[:, 0], data[:, 1], label=p_name, lw=1.2)
            ax2.plot(data[:, 0], data[:, 2], label=p_name, lw=1.2)

    conn.close()

    ax1.set_ylabel("Average Distance a (AU)")
    ax1.set_title(f"{sys_name} Orbit Stability (Planet e Mass = {e_scale}x)")
    ax1.grid(True, ls="--", alpha=0.4)
    ax1.legend(loc="upper right", ncol=4, fontsize=8)

    ax2.set_ylabel("Orbit Stretch (Eccentricity e)")
    ax2.set_xlabel("Time (Years)")
    ax2.grid(True, ls="--", alpha=0.4)

    plt.tight_layout()
    plt.savefig(filename, dpi=300)
    print(f"Saved stability plot to {filename}")


run_benchmark(orbits=80, dt=0.002)
