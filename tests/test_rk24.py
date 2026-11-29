import numpy as np
from src.physics.integrators import rk4_step
from src.physics.constants import G
from src.physics.energy import compute_total_energy
from src.models.body import Body
from src.physics.acceleration import compute_accelerations


def compute_total_energy( positions: np.ndarray, velocities: np.ndarray, masses: np.ndarray, G: float = 4.0 * np.pi**2, ) -> float:
    """Computes total orbital energy (Kinetic + Potential)."""
    # Kinetic energy: 0.5 * m * v^2
    ke = 0.5 * np.sum(masses * np.sum(velocities**2, axis=-1))

    # Gravitational energy of orbital body
    displacement = positions[np.newaxis, :, :] - positions[:, np.newaxis, :]
    distances = np.linalg.norm(displacement, axis=-1)

  
    np.fill_diagonal(distances, np.inf)
    pe = -0.5 * G * np.sum((masses[:, np.newaxis] * masses[np.newaxis, :]) / distances)

    return float(ke + pe)


def test_rk4_two_body_conservation():
    """Verifies that an Earth-Sun analog maintains energy stability within 1e-7 over 10 orbits."""
    # Sun at origin, Earth at 1 AU with circular orbital velocity 2*pi AU/yr
    masses = np.array([1.0, 3.003e-6])  # M_sun
    positions = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])  
    velocities = np.array([[0.0, 0.0, 0.0], [0.0, 2.0 * np.pi, 0.0]])  

    dt = 0.001  # ~8.76 hours
    total_time = 10.0  # 10 years / orbits
    steps = int(total_time / dt)

    initial_energy = compute_total_energy(positions, velocities, masses)

    for _ in range(steps):
        positions, velocities = rk4_step(positions, velocities, masses, dt=dt)

    final_energy = compute_total_energy(positions, velocities, masses)
    relative_energy_drift = abs((final_energy - initial_energy) / initial_energy)

    print(f"Initial Energy: {initial_energy:.8e}")
    print(f"Final Energy:   {final_energy:.8e}")
    print(f"Relative Drift: {relative_energy_drift:.8e}")

    assert (
        relative_energy_drift < 1e-7
    ), f"RK4 energy drift exceeded tolerance: {relative_energy_drift}"
    print("RK4 10-orbit verification test PASSED.")


if __name__ == "__main__":
    test_rk4_two_body_conservation()