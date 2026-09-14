import numpy as np
from src.physics.constants import G

def compute_total_energy(bodies):
    kinetic = 0.0
    potential = 0.0
    n = len(bodies)

    for b in bodies:
        v_sq = np.dot(b.velocity, b.velocity)
        kinetic += 0.5 * b.mass * v_sq

    for i in range(n):
        for j in range(i + 1, n):
            r_vec = bodies[j].position - bodies[i].position
            dist = np.linalg.norm(r_vec)
            if dist > 0:
                potential -= (G * bodies[i].mass * bodies[j].mass) / dist

    return kinetic + potential, kinetic, potential