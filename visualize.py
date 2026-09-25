import sys
from pathlib import Path
from fastapi.params import Body
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

# Ensure root directory is on the import path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.data.exoplanet_api import build_system
from src.physics.gravity import compute_accelerations
from src.physics.integrators import step_velocity_verlet
from src.physics import constants
from src.models.body import Body
# Fetch live TRAPPIST-1 data from NASA
print("Fetching real TRAPPIST-1 data from NASA Exoplanet Archive...")
bodies = build_system("TRAPPIST-1")


earth = Body(
    name="Earth (Injected)",
    mass=constants.EARTH_MASS,
    position=[0.13, 0.0, 0.0],
    velocity=[0.0, constants.V_CIRCULAR, 0.0]
)
bodies.append(earth)


compute_accelerations(bodies)

# Simulation parameters for a compact system
dt = 1e-5           # ~5.2 minutes per step
sub_steps = 10      # steps advanced per frame
total_time = 0.0    # tracked in years
trail_length = 150  # position trail


fig, ax = plt.subplots(figsize=(8, 8))
fig.patch.set_facecolor("#0b0c10")
ax.set_facecolor("#0b0c10")

# TRAPPIST-1 is incredibly compact; the outer planet 'h' is at ~0.06 AU
ax.set_xlim(-0.2, 0.2)
ax.set_ylim(-0.8, 0.8)
ax.set_aspect("equal")
ax.grid(True, linestyle="--", alpha=0.15, color="#ffffff")
ax.set_xlabel("X (AU)", color="#c5c6c7")
ax.set_ylabel("Y (AU)", color="#c5c6c7")
ax.tick_params(colors="#c5c6c7")

# Dynamic arrays for N-bodies
scatters = []
orbit_lines = []
trails_x = [[] for _ in bodies]
trails_y = [[] for _ in bodies]

# Color palette for the star and 7 planets
colors = ["#fdb813", "#45a29e", "#66fcf1", "#c5c6c7", "#ff7b25", "#d64161", "#b5e7a0", "#86af49", "#00d2ff"]

for i, b in enumerate(bodies):
    c = colors[i % len(colors)]
    size = 150 if i == 0 else 30  
    scatter = ax.scatter([b.position[0]], [b.position[1]], color=c, s=size, label=b.name, zorder=5)
    scatters.append(scatter)
    
    line, = ax.plot([], [], color=c, linewidth=1.2, alpha=0.6)
    orbit_lines.append(line)

ax.legend(loc="upper right", facecolor="#1f2833", edgecolor="#45a29e", labelcolor="#ffffff", fontsize=8)


data_text = ax.text(
    0.02, 0.98, "", transform=ax.transAxes, verticalalignment="top",
    fontfamily="monospace", fontsize=10, color="#66fcf1",
    bbox=dict(boxstyle="round,pad=0.5", facecolor="#1f2833", edgecolor="#45a29e", alpha=0.85)
)

# Animation update function
def update(frame):
    global total_time
    
    for _ in range(sub_steps):
        step_velocity_verlet(bodies, dt)
        total_time += dt

    # Update visual positions for all bodies
    for i, b in enumerate(bodies):
        x, y = b.position[0], b.position[1]
        scatters[i].set_offsets([[x, y]])
        
        trails_x[i].append(x)
        trails_y[i].append(y)
        if len(trails_x[i]) > trail_length:
            trails_x[i].pop(0)
            trails_y[i].pop(0)
            
        orbit_lines[i].set_data(trails_x[i], trails_y[i])

    data_text.set_text(f"TRAPPIST-1 System\nTime: {total_time:6.4f} yr ({total_time * 365.25:5.1f} d)")
    return *scatters, *orbit_lines, data_text

# Launch visualizer
ani = FuncAnimation(fig, update, frames=None, interval=20, blit=True)
plt.show()