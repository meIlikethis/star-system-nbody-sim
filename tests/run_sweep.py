import sqlite3
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.data.exoplanet_api import build_system
from src.physics import constants
from src.physics.energy import state_to_orbital_elements, compute_total_energy
from src.physics.integrators import step_velocity_verlet



def save_run_to_db(system_name, dt_val, total_steps, planet_e_scale, snapshot_rows):
    conn = sqlite3.connect("simulations.db")
    cur = conn.cursor()

    cur.execute("""
        CREATE TABLE IF NOT EXISTS runs (
            run_id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
            system_name TEXT,
            dt REAL,
            total_steps INTEGER,
            planet_e_scale REAL
        )
    """)
    cur.execute("""
        CREATE TABLE IF NOT EXISTS snapshots (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id INTEGER,
            time_yr REAL,
            planet_name TEXT,
            semi_major_axis REAL,
            eccentricity REAL
        )
    """)

    cur.execute(
        "INSERT INTO runs (system_name, dt, total_steps, planet_e_scale) VALUES (?, ?, ?, ?)",
        (system_name, dt_val, total_steps, planet_e_scale),
    )
    run_id = cur.lastrowid

    rows_with_id = [(run_id, *row) for row in snapshot_rows]
    cur.executemany(
        "INSERT INTO snapshots (run_id, time_yr, planet_name, semi_major_axis, eccentricity) VALUES (?, ?, ?, ?, ?)",
        rows_with_id,
    )
    conn.commit()
    conn.close()
    return run_id


def run_single_mass(planet_e_scale: float, years: float = 1.0, dt: float = 1e-4):
    bodies = build_system("TRAPPIST-1")

    # Scale TRAPPIST-1e's mass
    for b in bodies:
        if b.name.endswith("e"):
            b.mass *= planet_e_scale
        
   

    names = [b.name for b in bodies]
    masses = np.array([b.mass for b in bodies], dtype=np.float64)
    positions = np.array([b.position for b in bodies], dtype=np.float64)
    velocities = np.array([b.velocity for b in bodies], dtype=np.float64)

    # Keep center of mass stationary at (0, 0, 0)
    total_mass = np.sum(masses)
    positions -= np.sum(positions * masses[:, None], axis=0) / total_mass
    velocities -= np.sum(velocities * masses[:, None], axis=0) / total_mass

    
    e0 = compute_total_energy(positions, velocities, masses, G=constants.G)
    
    

    steps = int(years / dt)

            
    snapshot_rows = []
    max_ecc = {name: 0.0 for name in names[1:]}

    for step in range(steps):
        positions, velocities = step_velocity_verlet(
            positions, velocities, masses, dt=dt, G=constants.G
        )
        e_final = compute_total_energy(positions , velocities, masses, G=constants.G)
        rel_err = abs((e_final - e0) / e0)
        # Log orbital elements every 100 steps (0.01 yr)
        if step % 100 == 0:
            time_yr = step * dt
            for p_idx in range(1, len(masses)):
                r_rel = positions[p_idx] - positions[0]
                v_rel = velocities[p_idx] - velocities[0]
                a_val, e_val = state_to_orbital_elements(
                    r_rel, v_rel, masses[0], masses[p_idx], G=constants.G
                )
                snapshot_rows.append((time_yr, names[p_idx], a_val, e_val))
                if e_val > max_ecc[names[p_idx]]:
                    max_ecc[names[p_idx]] = e_val

    run_id = save_run_to_db("TRAPPIST-1", dt, steps, planet_e_scale, snapshot_rows)
    
    print(f"Done: Planet e = {planet_e_scale:>5.1f}x | run_id={run_id} | "f"max e(d)={max_ecc['TRAPPIST-1 d']:.4f}, max e(f)={max_ecc['TRAPPIST-1 f']:.4f} | "f"|dE/E0|={rel_err:.2e}")
    return max_ecc


if __name__ == "__main__":
    scales = [1.0, 5.0, 10.0, 25.0, 50.0, 100.0, 200.0]
    results = {}

    for s in scales:
        results[s] = run_single_mass(planet_e_scale=s, years=3, dt=1e-4)
    planet_names = list(results[scales[0]].keys())
    plt.figure(figsize=(9, 5))
    for p_name in planet_names:
        y_vals = [results[s][p_name] for s in scales]
        plt.plot(scales, y_vals, marker="o", lw=1.8, label=p_name)

    plt.xlabel("TRAPPIST-1e Mass Multiplier")
    plt.ylabel("Max Orbital Eccentricity (e)")
    plt.title("TRAPPIST-1 Stability Sweep: Effect of Scaling Planet e Mass (3 Years)")
    plt.grid(True, ls="--", alpha=0.5)
    plt.legend(ncol=2, fontsize=9)
    plt.tight_layout()
    plt.savefig("figure2_mass_sweep.png", dpi=300)
    print("Saved figure2_mass_sweep.png!")


run_single_mass(planet_e_scale=200.0, years=1.0, dt=5e-5)