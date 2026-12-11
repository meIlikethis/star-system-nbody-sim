#Energy calculation utilities for N-body systems.

#Computes kinetic, potential, and total energy for both raw array inputs
#and Body object collections.

import numpy as np
from src.physics.constants import G as DEFAULT_G
from src.physics.acceleration import DEFAULT_SOFTENING


def compute_kinetic_energy(velocities, masses) -> float:
    return float(0.5 * np.sum(masses * np.sum(velocities**2, axis=-1)))


def compute_potential_energy(
    positions,
    masses,
    G: float = DEFAULT_G,
    softening: float = DEFAULT_SOFTENING,
) -> float:
    displacement = positions[np.newaxis, :, :] - positions[:, np.newaxis, :]
    distances = np.sqrt(np.sum(displacement**2, axis=-1) + softening**2)

    # Set self-distance to infinity so diagonal elements divide to zero
    np.fill_diagonal(distances, np.inf)

    pe_matrix = (masses[:, np.newaxis] * masses[np.newaxis, :]) / distances
    return float(-0.5 * G * np.sum(pe_matrix))


def compute_total_energy(
*args, G: float = DEFAULT_G, softening: float = DEFAULT_SOFTENING
) -> float:
    if len(args) == 1:
        bodies = args[0]
        positions = np.array([b.position for b in bodies], dtype=np.float64)
        velocities = np.array([b.velocity for b in bodies], dtype=np.float64)
        masses = np.array([b.mass for b in bodies], dtype=np.float64)
    elif len(args) >= 3:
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
    G: float = DEFAULT_G,
) -> tuple[float, float]:
    # Converts 3D relative position and velocity vectors into (semi-major axis, eccentricity).
    mu = G * (m_star + m_planet)
    r = np.linalg.norm(r_vec)
    v_sq = np.dot(v_vec, v_vec)

    # Specific orbital energy
    epsilon = 0.5 * v_sq - (mu / r)

    # Semi-major axis (guard against parabolic escape velocity where epsilon == 0)
    a = -mu / (2.0 * epsilon) if abs(epsilon) > 1e-15 else np.inf

    # Specific relative angular momentum: h = r x v
    h_vec = np.cross(r_vec, v_vec)
    h_sq = np.dot(h_vec, h_vec)

    # Eccentricity: e = sqrt(1 + (2 * epsilon * h^2) / mu^2)
    ecc_arg = 1.0 + (2.0 * epsilon * h_sq) / (mu**2)
    e = np.sqrt(max(0.0, ecc_arg))

    return float(a), float(e)


def compute_angular_momentum(positions: np.ndarray, velocities: np.ndarray, masses: np.ndarray) -> np.ndarray:
    # Total angular momentum: L = sum of m * (r x v) for every body
    total_L = np.zeros(3, dtype=np.float64)
    for i in range(len(masses)):
        total_L += masses[i] * np.cross(positions[i], velocities[i])
    return total_L