import numpy as np
from src.physics.constants import G

def compute_accelerations(bodies, softening=1e-9):
    """
    Computes pairwise gravitational accelerations on all bodies in-place.
    """
    n = len(bodies)
    for body in bodies:
        body.reset_acceleration()

    for i in range(n):
        for j in range(i + 1, n):
            b1 = bodies[i]
            b2 = bodies[j]

            # Vector pointing from b1 to b2
            r_vec = b2.position - b1.position
            dist_sq = np.dot(r_vec, r_vec) + softening**2
            dist = np.sqrt(dist_sq)

            # Magnitude of acceleration factor: G / (dist^3)
            acc_factor = G / (dist_sq * dist)

            # Equal and opposite forces (Newton's Third Law)
            b1.acceleration += acc_factor * b2.mass * r_vec
            b2.acceleration -= acc_factor * b1.mass * r_vec