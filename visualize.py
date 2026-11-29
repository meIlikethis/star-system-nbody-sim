import sqlite3
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation
from matplotlib.widgets import Slider

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.data.exoplanet_api import build_system
from src.models.body import Body
from src.physics import constants
from src.physics.energy import state_to_orbital_elements
from src.physics.integrators import step_velocity_verlet

print("Fetching real TRAPPIST-1 data from NASA Exoplanet Archive...")
bodies = build_system("TRAPPIST-1")

# Circular speed around TRAPPIST-1 at 0.13 AU, tilted 12 deg into Z for 3D testing
r_earth = 0.13
v_earth = np.sqrt(constants.G * bodies[0].mass / r_earth)
earth_tilt = np.radians(12.0)
planet_e_scale = 1.0

for b in bodies:
    if b.name.endswith("e"):
        b.mass *= planet_e_scale
        print(f"Scaled {b.name} mass by {planet_e_scale}x")

earth = Body(
    name="Earth (Injected)",
    mass=constants.EARTH_MASS,
    position=[r_earth, 0.0, 0.0],
    velocity=[0.0, v_earth * np.cos(earth_tilt), v_earth * np.sin(earth_tilt)],
)
bodies.append(earth)

# Convert Body objects to NumPy arrays for fast stepping
names = [b.name for b in bodies]
masses = np.array([b.mass for b in bodies], dtype=np.float64)
positions = np.array([b.position for b in bodies], dtype=np.float64)
velocities = np.array([b.velocity for b in bodies], dtype=np.float64)

# Add slight observed 3D tilts to TRAPPIST-1 planets if API left z flat at 0
small_tilts_deg = [0.0, 0.27, -0.22, 0.10, -0.21, 0.26, -0.26, 0.19]
for i in range(1, min(8, len(bodies))):
    if positions[i, 2] == 0.0 and velocities[i, 2] == 0.0:
        ang = np.radians(small_tilts_deg[i])
        vy = velocities[i, 1]
        velocities[i, 1] = vy * np.cos(ang)
        velocities[i, 2] = vy * np.sin(ang)

# Keep center of mass stationary at (0, 0, 0)
total_mass = np.sum(masses)
positions -= np.sum(positions * masses[:, None], axis=0) / total_mass
velocities -= np.sum(velocities * masses[:, None], axis=0) / total_mass


def save_run_to_db(system_name, dt_val, total_steps, planet_e_scale, snapshot_rows):
    conn = sqlite3.connect("simulations.db")
    cur = conn.cursor()

    cur.execute("""
        CREATE TABLE IF NOT EXISTS runs (
            run_id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
            system_name TEXT,
            dt REAL,
            total_steps INTEGER,
            planet_e_scale REAL
        )
    """)

    cur.execute("""
        CREATE TABLE IF NOT EXISTS snapshots (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id INTEGER,
            time_yr REAL,
            planet_name TEXT,
            semi_major_axis REAL,
            eccentricity REAL
        )
    """)

    cur.execute(
        "INSERT INTO runs (system_name, dt, total_steps, planet_e_scale) VALUES (?, ?, ?, ?)",
        (system_name, dt_val, total_steps, planet_e_scale),
    )
    run_id = cur.lastrowid

    rows_with_id = [(run_id, *row) for row in snapshot_rows]
    cur.executemany(
        "INSERT INTO snapshots (run_id, time_yr, planet_name, semi_major_axis, eccentricity) VALUES (?, ?, ?, ?, ?)",
        rows_with_id,
    )

    conn.commit()
    conn.close()
    print(f"Saved {len(rows_with_id)} rows to simulations.db (run_id={run_id})")


# Simulation settings
dt = 1e-5               # ~5.2 minutes per step
sub_steps = 10          # steps per frame (0 = pause, negative = rewind)
prev_v_mult = 1.0       # tracks physical orbital speed multiplier
total_time = 0.0
max_logged_time = 0.0   # prevents duplicate DB rows when rewinding
step_count = 0
trail_length = 150
snapshot_rows = []

fig = plt.figure(figsize=(9, 8.8))
fig.subplots_adjust(bottom=0.20, top=0.96)  # Leave room at bottom for 3 sliders
ax = fig.add_subplot(projection="3d")
fig.patch.set_facecolor("#0b0c10")
ax.set_facecolor("#0b0c10")

ax.grid(False)
for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
    axis.pane.fill = False
    axis.pane.set_edgecolor("none")

limit = 0.16
ax.set_xlim(-limit, limit)
ax.set_ylim(-limit, limit)
ax.set_zlim(-limit, limit)
ax.set_box_aspect((1, 1, 1))
ax.set_xlabel("X (AU)", color="#c5c6c7")
ax.set_ylabel("Y (AU)", color="#c5c6c7")
ax.set_zlabel("Z (AU)", color="#c5c6c7")
ax.tick_params(colors="#c5c6c7")

body_dots = []
orbit_lines = []
trails_x = [[] for _ in range(len(masses))]
trails_y = [[] for _ in range(len(masses))]
trails_z = [[] for _ in range(len(masses))]

colors = [
    "#fdb813", "#45a29e", "#66fcf1", "#c5c6c7",
    "#ff7b25", "#d64161", "#b5e7a0", "#86af49", "#00d2ff"
]

for i, name in enumerate(names):
    c = colors[i % len(colors)]
    msize = 11 if i == 0 else 5

    (dot,) = ax.plot(
        [positions[i, 0]], [positions[i, 1]], [positions[i, 2]],
        marker="o", markersize=msize, linestyle="None", color=c, label=name, zorder=5
    )
    body_dots.append(dot)

    (line,) = ax.plot([], [], [], color=c, linewidth=1.2, alpha=0.6)
    orbit_lines.append(line)

ax.legend(
    loc="upper right", facecolor="#1f2833",
    edgecolor="#45a29e", labelcolor="#ffffff", fontsize=8
)

data_text = ax.text2D(
    0.02, 0.98, "", transform=ax.transAxes, verticalalignment="top",
    fontfamily="monospace", fontsize=10, color="#66fcf1",
    bbox=dict(boxstyle="round,pad=0.5", facecolor="#1f2833", edgecolor="#45a29e", alpha=0.85)
)

# Sliders: Playback speed, Time step (dt), and Physical Orbital Speed Multiplier
ax_speed = fig.add_axes([0.26, 0.11, 0.58, 0.022], facecolor="#1f2833")
ax_dt = fig.add_axes([0.26, 0.065, 0.58, 0.022], facecolor="#1f2833")
ax_vmult = fig.add_axes([0.26, 0.02, 0.58, 0.022], facecolor="#1f2833")

speed_slider = Slider(
    ax=ax_speed, label="Playback (steps/frame) ",
    valmin=-50, valmax=100, valinit=sub_steps, valstep=1, valfmt="%d", color="#45a29e",
)

dt_slider = Slider(
    ax=ax_dt, label="Time Step (dt) ",
    valmin=1e-6, valmax=1.5e-4, valinit=dt, valfmt="%.1e yr", color="#45a29e",
)

v_slider = Slider(
    ax=ax_vmult, label="Orbital Speed Multiplier ",
    valmin=0.50, valmax=1.50, valinit=1.00, valfmt="%.2fx", color="#ff7b25",
)

for s in (speed_slider, dt_slider, v_slider):
    s.label.set_color("#c5c6c7")
    s.valtext.set_color("#66fcf1")


def on_speed_change(val):
    global sub_steps
    sub_steps = int(val)


def on_dt_change(val):
    global dt
    dt = float(val)


def on_v_change(val):
    global velocities, prev_v_mult
    new_mult = float(val)
    if prev_v_mult > 0:
        ratio = new_mult / prev_v_mult
        star_vel = velocities[0].copy()
        velocities[1:] = star_vel + (velocities[1:] - star_vel) * ratio
        # Re-zero Center-of-Mass momentum so the star system stays centered
        velocities -= np.sum(velocities * masses[:, None], axis=0) / total_mass
        prev_v_mult = new_mult


speed_slider.on_changed(on_speed_change)
dt_slider.on_changed(on_dt_change)
v_slider.on_changed(on_v_change)


def update(frame):
    global positions, velocities, total_time, max_logged_time, step_count

    if sub_steps != 0:
        direction = 1.0 if sub_steps > 0 else -1.0
        step_dt = direction * dt

        for _ in range(abs(sub_steps)):
            positions, velocities = step_velocity_verlet(
                positions, velocities, masses=masses, dt=step_dt, G=constants.G
            )
            total_time += step_dt
            step_count += 1

        if direction > 0 and (total_time - max_logged_time) >= 0.01:
            max_logged_time = total_time
            for p_idx in range(1, len(masses)):
                r_rel = positions[p_idx] - positions[0]
                v_rel = velocities[p_idx] - velocities[0]
                a_val, e_val = state_to_orbital_elements(
                    r_rel, v_rel, masses[0], masses[p_idx], G=constants.G
                )
                snapshot_rows.append((total_time, names[p_idx], a_val, e_val))

        for i in range(len(masses)):
            x, y, z = positions[i, 0], positions[i, 1], positions[i, 2]
            body_dots[i].set_data_3d([x], [y], [z])

            trails_x[i].append(x)
            trails_y[i].append(y)
            trails_z[i].append(z)
            if len(trails_x[i]) > trail_length:
                trails_x[i].pop(0)
                trails_y[i].pop(0)
                trails_z[i].pop(0)

            orbit_lines[i].set_data_3d(trails_x[i], trails_y[i], trails_z[i])

    state_label = "PAUSED" if sub_steps == 0 else ("REWIND" if sub_steps < 0 else "RUNNING")
    data_text.set_text(
        f"TRAPPIST-1 System ({state_label})\n"
        f"Time: {total_time:6.4f} yr ({total_time * 365.25:5.1f} d)\n"
        f"Step: {dt:.1e} yr | Playback: {sub_steps:+d}x | Orbit v: {prev_v_mult:.2f}x"
    )
    return *body_dots, *orbit_lines, data_text


ani = FuncAnimation(fig, update, frames=None, interval=20, blit=False, cache_frame_data=False)
plt.show()

if snapshot_rows:
    save_run_to_db("TRAPPIST-1 + Injected Earth", dt, step_count, planet_e_scale, snapshot_rows)