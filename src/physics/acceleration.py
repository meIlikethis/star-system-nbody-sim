import numpy as np
from src.physics.constants import G,  DEFAULT_SOFTENING



def compute_accelerations(positions, masses, G, softening=DEFAULT_SOFTENING):
    # Gives us our acceleration for each body in the system based on the gravitational forces from all other bodies.
    n = len(masses)
    accelerations = np.zeros_like(positions, dtype=np.float64)

    for i in range(n):
        for j in range(i + 1, n):
            # Arrow pointing from body i to body j
            r_vec = positions[j] - positions[i]
            dist_sq = np.dot(r_vec, r_vec) + softening**2
            dist = np.sqrt(dist_sq)

            #We multiply the strength by r/r as it's a unit directional vector giving g*m*r / r^3
            acc_per_mass = (G / (dist_sq * dist)) * r_vec

            # Newton's 3rd Law: pull body i toward j, and body j toward i
            accelerations[i] += acc_per_mass * masses[j]
            accelerations[j] -= acc_per_mass * masses[i]

    return accelerations

    for i in range(n):
        for j in range(i + 1, n):
            b1 = bodies[i]
            b2 = bodies[j]

            #b1 is the first body and b2 is the other pair of bodies.

            # direction vector from b1 to b2 
            r_vec = b2.position - b1.position
            dist_sq = np.dot(r_vec, r_vec) + softening**2
            #gets the squared distance between the two bodies and adds a small softening factor to avoid singularities when the distance is very small. 
            dist = np.sqrt(dist_sq)

            

            # This gives us the acceleration per unit of mass
            acc_factor = G / (dist_sq * dist) * r_vec

            
            b1.acceleration += acc_factor * b2.mass 
            b2.acceleration -= acc_factor * b1.mass