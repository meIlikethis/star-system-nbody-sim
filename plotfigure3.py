import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.data.exoplanet_api import build_system
from src.physics import constants
from src.physics.energy import compute_angular_momentum
from src.physics.integrators import step_velocity_verlet

from src.physics.constants import AU_PER_YR_TO_M_PER_S

M_PER_S = AU_PER_YR_TO_M_PER_S


def main():
    bodies = build_system("TRAPPIST-1")
    masses = np.array([b.mass for b in bodies], dtype=np.float64)
    positions = np.array([b.position for b in bodies], dtype=np.float64)
    velocities = np.array([b.velocity for b in bodies], dtype=np.float64)

    # Keep center of mass stationary at (0, 0, 0)
    total_mass = np.sum(masses)
    positions -= np.sum(positions * masses[:, None], axis=0) / total_mass
    velocities -= np.sum(velocities * masses[:, None], axis=0) / total_mass

    days = 48
    dt = 4 * 10**-6 # ~4.38 minutes per step
    steps = int((days / 365.25) / dt)

    L0 = compute_angular_momentum(positions, velocities, masses)
    L0_mag = np.linalg.norm(L0)

    times_days = np.zeros(steps)
    star_rv_ms = np.zeros(steps)
    L_rel_err = np.zeros(steps)

    for step in range(steps):
        positions, velocities = step_velocity_verlet(positions, velocities, masses, dt=dt, G=constants.G)
        times_days[step] = (step + 1) * dt * 365.25

        # Star is index 0; track its line-of-sight (x-axis) wobble in m/s
        star_rv_ms[step] = velocities[0, 0] * M_PER_S

        # Check how close total angular momentum stays to its starting value
        L_now = compute_angular_momentum(positions, velocities, masses)
        L_rel_err[step] = np.linalg.norm(L_now - L0) / L0_mag

    print(f"Star RV wobble range: {star_rv_ms.min():.2f} to {star_rv_ms.max():.2f} m/s")
    print(f"Max relative angular momentum error: {L_rel_err.max():.2e}")

    # Plot both panels cleanly
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 6.5), sharex=True)

    ax1.plot(times_days, star_rv_ms, color="royalblue", lw=1.5)
    ax1.axhline(0.0, color="gray", ls="--", alpha=0.5)
    ax1.set_ylabel("Star Radial Velocity (m/s)")
    ax1.set_title("TRAPPIST-1 Stellar Wobble & Angular Momentum Conservation (48 Days)")
    ax1.grid(True, ls="--", alpha=0.4)

    # Add tiny floor (1e-17) so log plot never hides exact 0.0 errors
    ax2.semilogy(times_days, np.maximum(L_rel_err, 1e-17), color="seagreen", lw=1.3)
    ax2.set_ylabel("Relative L Error |dL / L0|")
    ax2.set_xlabel("Time (Days)")
    ax2.set_ylim(1e-17, 1e-12)
    ax2.grid(True, which="both", ls="--", alpha=0.4)

    plt.tight_layout()
    plt.savefig("figure3_wobble_and_L.png", dpi=300)
    print("Saved figure3_wobble_and_L.png!")


if __name__ == "__main__":
    main()