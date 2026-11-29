import numpy as np
from src.physics.acceleration import compute_accelerations
from src.physics.constants import G


def step_velocity_verlet(
    # Figures out where a planet will be after a timestep dt using the Velocity-Verlet method.
    positions: np.ndarray,
    velocities: np.ndarray,
    masses: np.ndarray,
    dt: float,
    G: float = G,
    softening: float = 1e-9, ) -> tuple[np.ndarray, np.ndarray]:
    # 1. Nudge velocity forward half a step using current gravity
    acc_start = compute_accelerations(positions, masses, G=G, softening=softening)
    vel_half = velocities + 0.5 * dt * acc_start

    # 2. Move planets a full step using that half-step velocity
    new_positions = positions + dt * vel_half

    # 3. Recalculate gravitational acceleration at the new positions and finish the second half-step of velocity
    acc_end = compute_accelerations(new_positions, masses, G=G, softening=softening)
    new_velocities = vel_half + 0.5 * dt * acc_end

    return new_positions, new_velocities


def rk4_step(
    # Figures out where a planet will be after a timestep dt using the 4th-order Runge-Kutta method.
    positions: np.ndarray,
    velocities: np.ndarray,
    masses: np.ndarray,
    dt: float,
    G: float = G,
    softening: float = 1e-9,
) -> tuple[np.ndarray, np.ndarray]:
    # Sample position/velocity slopes at the start (k1), two midpoints (k2, k3), and end (k4)
    k1_v = compute_accelerations(positions, masses, G=G, softening=softening)
    k1_r = velocities
    # Sample position/velocity slopes at the two midpoints and end of the timestep

    pos_mid1 = positions + 0.5 * dt * k1_r
    vel_mid1 = velocities + 0.5 * dt * k1_v
    k2_v = compute_accelerations(pos_mid1, masses, G=G, softening=softening)
    k2_r = vel_mid1
# Sample position/velocity slopes at the two midpoints and end of the timestep
    pos_mid2 = positions + 0.5 * dt * k2_r
    vel_mid2 = velocities + 0.5 * dt * k2_v
    k3_v = compute_accelerations(pos_mid2, masses, G=G, softening=softening)
    k3_r = vel_mid2
    
    pos_end = positions + dt * k3_r
    vel_end = velocities + dt * k3_v
    k4_v = compute_accelerations(pos_end, masses, G=G, softening=softening)
    k4_r = vel_end

    # Blend all 4 estimates together (giving the two midpoints double weight)
    new_positions = positions + (dt / 6.0) * (k1_r + 2.0 * k2_r + 2.0 * k3_r + k4_r)
    new_velocities = velocities + (dt / 6.0) * (k1_v + 2.0 * k2_v + 2.0 * k3_v + k4_v)

    return new_positions, new_velocities