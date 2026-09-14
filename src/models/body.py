import numpy as np

class Body:
    def __init__(self, name: str, mass: float, position: list, velocity: list):
        """
        mass: Solar masses (M_sun)
        position: [x, y, z] in AU
        velocity: [vx, vy, vz] in AU/yr
        """
        self.name = name
        self.mass = float(mass)
        self.position = np.array(position, dtype=np.float64)
        self.velocity = np.array(velocity, dtype=np.float64)
        self.acceleration = np.zeros(3, dtype=np.float64)

    def reset_acceleration(self):
        self.acceleration = np.zeros(3, dtype=np.float64)