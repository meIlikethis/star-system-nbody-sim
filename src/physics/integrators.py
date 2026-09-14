from src.physics.gravity import compute_accelerations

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