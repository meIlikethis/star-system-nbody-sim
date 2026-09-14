import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

# Ensure root directory is on the import path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.models.body import Body
from src.physics.gravity import compute_accelerations
from src.physics.integrators import step_velocity_verlet
from src.physics.constants import EARTH_MASS

# 1. Setup bodies: Sun and Earth
sun = Body("Sun", mass=1.0, position=[0.0, 0.0, 0.0], velocity=[0.0, 0.0, 0.0])
earth = Body("Earth", mass=EARTH_MASS, position=[1.0, 0.0, 0.0], velocity=[0.0, 2.0 * np.pi, 0.0])

bodies = [sun, earth]
compute_accelerations(bodies)

# 2. Simulation parameters
dt = 0.001          # ~8.76 hours per step
sub_steps = 5       # steps advanced per frame
total_time = 0.0    # tracked in years
trail_length = 600

# Historical position trail for Earth
trail_x, trail_y = [], []

# 3. Setup Matplotlib figure & dark aesthetic
fig, ax = plt.subplots(figsize=(8, 8))
fig.patch.set_facecolor("#0b0c10")
ax.set_facecolor("#0b0c10")

ax.set_xlim(-1.6, 1.6)
ax.set_ylim(-1.6, 1.6)
ax.set_aspect("equal")
ax.grid(True, linestyle="--", alpha=0.15, color="#ffffff")

ax.set_xlabel("X (AU)", color="#c5c6c7")
ax.set_ylabel("Y (AU)", color="#c5c6c7")
ax.tick_params(colors="#c5c6c7")

# Scatter points for Sun and Earth
sun_scatter = ax.scatter([0], [0], color="#fdb813", s=180, label="Sun (1.0 M☉)", zorder=5)
earth_scatter = ax.scatter([1], [0], color="#45a29e", s=45, label="Earth (1.0 M⊕)", zorder=5)

# Orbit path line
orbit_line, = ax.plot([], [], color="#66fcf1", linewidth=1.2, alpha=0.6)

# Data display panel (top-left)
data_text = ax.text(
    0.01, 0.95, "",
    transform=ax.transAxes,
    verticalalignment="top",
    fontfamily="monospace",
    fontsize=10,
    color="#66fcf1",
    bbox=dict(boxstyle="round,pad=0.5", facecolor="#1f2833", edgecolor="#45a29e", alpha=0.85)
)

ax.legend(loc="upper right", facecolor="#1f2833", edgecolor="#45a29e", labelcolor="#ffffff")

# 4. Animation update loop
def update(frame):
    global total_time
    
    for _ in range(sub_steps):
        step_velocity_verlet(bodies, dt)
        total_time += dt

    # Coordinates and telemetry
    x, y = earth.position[0], earth.position[1]
    dist = np.sqrt(x**2 + y**2)
    speed_au = np.linalg.norm(earth.velocity)
    speed_kms = speed_au * 4.74047  # Convert AU/yr to km/s

    # Update visual positions
    earth_scatter.set_offsets([[x, y]])
    sun_scatter.set_offsets([[sun.position[0], sun.position[1]]])

    # Update trail
    trail_x.append(x)
    trail_y.append(y)
    if len(trail_x) > trail_length:
        trail_x.pop(0)
        trail_y.pop(0)
    orbit_line.set_data(trail_x, trail_y)

    # Update dashboard telemetry text
    data_text.set_text(
        f"Time Elapsed:   {total_time:6.3f} yr ({total_time * 365.25:5.1f} d)\n"
        f"Earth Distance: {dist:6.4f} AU\n"
        f"Earth Velocity: {speed_kms:6.2f} km/s ({speed_au:5.2f} AU/yr)\n"
        f"Position (X,Y): ({x:+.3f}, {y:+.3f}) AU"
    )

    return earth_scatter, sun_scatter, orbit_line, data_text

# 5. Launch visualizer
ani = FuncAnimation(fig, update, frames=None, interval=20, blit=True)
plt.show()