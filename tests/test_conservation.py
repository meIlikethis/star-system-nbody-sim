"""
tests/test_conservation.py
Rigorous unit tests for the core simulation logic:
1. Momentum / Force symmetry (Newton's 3rd Law)
2. Symplectic mechanical energy conservation via Velocity-Verlet
3. Orbital period and radius stability on a two-body Kepler problem
"""

import math
import numpy as np

from src.models.body import Body
from src.physics.constants import EARTH_MASS, G
from src.physics.energy import compute_total_energy
from src.physics.acceleration import compute_accelerations
from src.physics.integrators import step_velocity_verlet


def test_pairwise_force_symmetry():
    #Verify Newton's Third Law: total acceleration weighted by mass must sum to zero."""
    sun = Body("Sun", 1.0, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0])
    earth = Body("Earth", EARTH_MASS, [1.0, 0.0, 0.0], [0.0, 2.0 * np.pi, 0.0])
    bodies = [sun, earth]

    positions = np.array([b.position for b in bodies], dtype=np.float64)
    masses = np.array([b.mass for b in bodies], dtype=np.float64)
    velocities = np.array([b.velocity for b in bodies], dtype=np.float64)

    accelerations = compute_accelerations(positions, masses, G)

    # Net system force F_net = m1*a1 + m2*a2 should be zero vector
    total_net_force = masses[0] * accelerations[0] + masses[1] * accelerations[1]
    np.testing.assert_allclose(
        total_net_force,
        np.zeros(3),
        atol=1e-12,
        err_msg="Net gravitational force on isolated two-body system is non-zero.",
    )


def test_two_body_energy_conservation():
    #Verify Velocity-Verlet bounds relative energy drift |dE / E0| < 1e-4 over 10 full orbits."""
    sun = Body("Sun", 1.0, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0])
    earth = Body("Earth", EARTH_MASS, [1.0, 0.0, 0.0], [0.0, 2.0 * np.pi, 0.0])
    bodies = [sun, earth]
    positions = np.array([b.position for b in bodies], dtype=np.float64)
    masses = np.array([b.mass for b in bodies], dtype=np.float64)
    velocities = np.array([b.velocity for b in bodies], dtype=np.float64)
    e_initial = compute_total_energy(positions, velocities, masses)

    dt = 0.001  # ~8.76 hours
    total_steps = 10000  # 10 full orbital years

    for _ in range(total_steps):
        # gets updated positions and velocities in place
        positions, velocities = step_velocity_verlet(positions, velocities, masses, dt)

    e_final = compute_total_energy(positions, velocities, masses)
    relative_drift = abs((e_final - e_initial) / e_initial)

    # Symplectic integrators oscillate around true energy without unbounded drift
    assert relative_drift < 1e-4, (
        f"Relative energy drift {relative_drift:.4e} exceeded tolerance 1e-4."
    )


def test_keplerian_closure():
    #Verify that after exactly 1.0 year, the Earth returns to (1.0, 0.0, 0.0) within small error."""
    sun = Body("Sun", 1.0, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0])
    earth = Body("Earth", EARTH_MASS, [1.0, 0.0, 0.0], [0.0, 2.0 * np.pi, 0.0])
    bodies = [sun, earth]

    positions = np.array([b.position for b in bodies], dtype=np.float64)
    masses = np.array([b.mass for b in bodies], dtype=np.float64)
    velocities = np.array([b.velocity for b in bodies], dtype=np.float64)

    accelerations = compute_accelerations(positions, masses, G)

    dt = 0.0005
    steps = int(1.0 / dt)  # Exactly 1 full orbit

    for _ in range(steps):
        positions, velocities = step_velocity_verlet(positions, velocities, masses, dt)

    # Position check: Earth should be back at x ~ 1.0, y ~ 0.0
    assert math.isclose(positions[1, 0], 1.0, abs_tol=1e-3), (
        f"Earth X position {positions[1, 0]:.4f} drifted away from 1.0 AU."
    )
    assert math.isclose(positions[1, 1], 0.0, abs_tol=1e-3), (
        f"Earth Y position {positions[1, 1]:.4f} drifted away from 0.0 AU."
    )