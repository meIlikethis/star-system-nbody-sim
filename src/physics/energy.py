"""Energy calculation utilities for N-body systems.

Computes kinetic, potential, and total energy for both raw array inputs
and Body object collections.
"""

import numpy as np
from src.physics.constants import G as DEFAULT_G


def compute_kinetic_energy(velocities, masses) -> float:
    """Computes total kinetic energy: KE = 0.5 * sum(m * v^2)."""
    return float(0.5 * np.sum(masses * np.sum(velocities**2, axis=-1)))


def compute_potential_energy(
    positions, masses, G: float = DEFAULT_G, softening: float = 0.0
) -> float:
    """Computes total gravitational potential energy: PE = -G * sum(m_i * m_j / r_ij)."""
    displacement = positions[np.newaxis, :, :] - positions[:, np.newaxis, :]
    distances = np.sqrt(np.sum(displacement**2, axis=-1) + softening**2)

    # Set self-distance to infinity so diagonal elements divide to zero
    np.fill_diagonal(distances, np.inf)

    pe_matrix = (masses[:, np.newaxis] * masses[np.newaxis, :]) / distances
    return float(-0.5 * G * np.sum(pe_matrix))


def compute_total_energy(*args, G: float = DEFAULT_G, softening: float = 0.0) -> float:
    """Computes total energy (KE + PE).
    """
    if len(args) == 1:
        # Object-based input: list of Body instances
        bodies = args[0]
        positions = np.array([b.position for b in bodies], dtype=np.float64)
        velocities = np.array([b.velocity for b in bodies], dtype=np.float64)
        masses = np.array([b.mass for b in bodies], dtype=np.float64)
    elif len(args) >= 3:
        # Array-based input: (positions, velocities, masses, [G])
        positions = np.asarray(args[0], dtype=np.float64)
        velocities = np.asarray(args[1], dtype=np.float64)
        masses = np.asarray(args[2], dtype=np.float64)
        if len(args) >= 4:
            G = float(args[3])
    else:
        raise TypeError(
            "compute_total_energy() expects either 1 argument (bodies) "
            "or at least 3 arguments (positions, velocities, masses)."
        )

    ke = compute_kinetic_energy(velocities, masses)
    pe = compute_potential_energy(positions, masses, G=G, softening=softening)
    return ke + pe


def state_to_orbital_elements(
    r_vec: np.ndarray,
    v_vec: np.ndarray,
    m_star: float,
    m_planet: float,
    G: float = 4.0 * np.pi**2,
) -> tuple[float, float]:
    """Converts 3D position and velocity vectors into semi-major axis (a) and eccentricity (e).

    Parameters
    ----------
    r_vec : np.ndarray
        Position vector relative to host star, shape (3,).
    v_vec : np.ndarray
        Velocity vector relative to host star, shape (3,).
    m_star, m_planet : float
        Masses in Solar Masses.
    G : float
        Gravitational constant.

    Returns
    -------
    tuple[float, float]
        (a in AU, e dimensionless)
    """
    mu = G * (m_star + m_planet)
    r = np.linalg.norm(r_vec)
    v_sq = np.dot(v_vec, v_vec)

    # Specific orbital energy
    epsilon = 0.5 * v_sq - (mu / r)

    # Semi-major axis
    a = -mu / (2.0 * epsilon)

    # Specific relative angular momentum: h = r x v
    h_vec = np.cross(r_vec, v_vec)
    h_sq = np.dot(h_vec, h_vec)

    # Eccentricity: e = sqrt(1 + (2 * epsilon * h^2) / mu^2)
    ecc_arg = 1.0 + (2.0 * epsilon * h_sq) / (mu**2)
    e = np.sqrt(max(0.0, ecc_arg))

    return float(a), float(e)