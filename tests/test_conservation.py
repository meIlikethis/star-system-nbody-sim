import sys
from pathlib import Path

# Add project root directory to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.models.body import Body
from src.physics.gravity import compute_accelerations
from src.physics.integrators import step_velocity_verlet

# Re-initialize bodies
sun = Body("Sun", mass=1.0, position=[0, 0, 0], velocity=[0, 0, 0])
earth = Body("Earth", mass=3.00273e-6, position=[1.0, 0, 0], velocity=[0, 2*3.1415926535, 0])
bodies = [sun, earth]

# Initial acceleration
compute_accelerations(bodies)

dt = 0.001       # time step in years (~8.76 hours)
steps = 1000     # 1000 * 0.001 = 1.0 year (one full orbit)

for _ in range(steps):
    step_velocity_verlet(bodies, dt)

print(f"Earth position after 1 year: {earth.position}")
print(f"Earth velocity after 1 year: {earth.velocity}")

sun = Body("Sun", mass=1.0, position=[0, 0, 0], velocity=[0, 0, 0])
earth = Body("Earth", mass=3.00273e-6, position=[1.0, 0, 0], velocity=[0, 2*3.14159, 0])

compute_accelerations([sun, earth])
print(f"Earth acceleration vector: {earth.acceleration}")
# Expected output: close to [-39.478, 0., 0.] AU/yr^2