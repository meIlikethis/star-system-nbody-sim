from src.physics.gravity import compute_accelerations
import numpy as np
from src.physics.constants import G

def step_velocity_verlet(bodies, dt):
    """
    Advances the system forward by one time step dt using Velocity-Verlet.
    
    1. Update positions: r(t + dt) = r(t) + v(t)*dt + 0.5*a(t)*dt^2
    2. Compute new accelerations: a(t + dt)
    3. Update velocities: v(t + dt) = v(t) + 0.5*(a(t) + a(t + dt))*dt
    """
    # Half-step velocity and full-step position
    for b in bodies:
        b.position += b.velocity * dt + 0.5 * b.acceleration * (dt ** 2)

    # Store old accelerations
    old_accelerations = [b.acceleration.copy() for b in bodies]

    # Calculate new accelerations at updated positions
    compute_accelerations(bodies)

    # Complete the velocity update using average acceleration
    for i, b in enumerate(bodies):
        b.velocity += 0.5 * (old_accelerations[i] + b.acceleration) * dt


# Gravitational constant in astronomical units: AU^3 / (M_sun * yr^2)
G_DEFAULT = 4.0 * np.pi**2

def compute_accelerations(
    positions: np.ndarray,
    masses: np.ndarray,
    G: float = G_DEFAULT,
    softening: float = 1e-4,
) -> np.ndarray:
    """Computes gravitational acceleration vectors for all N bodies.

    Parameters
    ----------
    positions : np.ndarray
        Array of shape (N, 3) representing 3D coordinates in AU.
    masses : np.ndarray
        Array of shape (N,) representing body masses in Solar Masses.
    G : float
        Gravitational constant.
    softening : float
        Small distance offset in AU to prevent division by zero during close
        encounters.

    Returns
    -------
    np.ndarray
        Array of shape (N, 3) containing acceleration vectors in AU/yr^2.
    """
    # r_ij vector points from body i to body j: shape (N, N, 3)
    # positions[:, np.newaxis, :] is (N, 1, 3)
    # positions[np.newaxis, :, :] is (1, N, 3)
    displacement = positions[np.newaxis, :, :] - positions[:, np.newaxis, :]

    # Squared distances between all pairs with softening applied: shape (N, N)
    dist_sq = np.sum(displacement**2, axis=-1) + softening**2

    # Inverse distance cubed: 1 / (r^2 + eps^2)^(3/2)
    inv_dist_cube = dist_sq ** (-1.5)

    # Set self-interaction distance terms to zero to avoid self-gravity
    np.fill_diagonal(inv_dist_cube, 0.0)

    # Compute acceleration contribution: G * m_j * r_ij / dist^3
    # masses has shape (N,), reshaped to (1, N, 1) for broadcasting
    forces_over_m = G * displacement * (masses[np.newaxis, :, np.newaxis] * inv_dist_cube[:, :, np.newaxis])

    # Sum over all attracting bodies j (axis 1)
    return np.sum(forces_over_m, axis=1)


def rk4_step(
    positions: np.ndarray,
    velocities: np.ndarray,
    masses: np.ndarray,
    dt: float,
    G: float = G_DEFAULT,
    softening: float = 1e-4,
) -> tuple[np.ndarray, np.ndarray]:
    """Advances positions and velocities by time step dt using 4th-order Runge-Kutta.

    Parameters
    ----------
    positions : np.ndarray
        Current coordinates, shape (N, 3).
    velocities : np.ndarray
        Current velocities, shape (N, 3).
    masses : np.ndarray
        Body masses, shape (N,).
    dt : float
        Time step size in years.
    G : float
        Gravitational constant.
    softening : float
        Plummer softening length in AU.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        Updated (positions, velocities) at t + dt.
    """
    # --- Stage 1: Initial state evaluation ---
    k1_v = compute_accelerations(positions, masses, G, softening)
    k1_r = velocities

    # --- Stage 2: Midpoint estimate using Stage 1 slopes ---
    pos_mid1 = positions + 0.5 * dt * k1_r
    vel_mid1 = velocities + 0.5 * dt * k1_v
    k2_v = compute_accelerations(pos_mid1, masses, G, softening)
    k2_r = vel_mid1

    # --- Stage 3: Midpoint estimate using Stage 2 slopes ---
    pos_mid2 = positions + 0.5 * dt * k2_r
    vel_mid2 = velocities + 0.5 * dt * k2_v
    k3_v = compute_accelerations(pos_mid2, masses, G, softening)
    k3_r = vel_mid2

    # --- Stage 4: Full-step estimate using Stage 3 slopes ---
    pos_end = positions + dt * k3_r
    vel_end = velocities + dt * k3_v
    k4_v = compute_accelerations(pos_end, masses, G, softening)
    k4_r = vel_end

    # Weighted Simpson's rule combination (weights: 1/6, 2/6, 2/6, 1/6)
    new_positions = positions + (dt / 6.0) * (k1_r + 2.0 * k2_r + 2.0 * k3_r + k4_r)
    new_velocities = velocities + (dt / 6.0) * (k1_v + 2.0 * k2_v + 2.0 * k3_v + k4_v)

    return new_positions, new_velocities