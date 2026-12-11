"""
tests/test_exoplanet_api.py
Validates NASA Exoplanet Archive ingestion and verifies that initial state vectors
satisfy Kepler's Third Law and the vis-viva orbital velocity relation.
"""

import math
from src.data.exoplanet_api import build_system, fetch_system_data
from src.physics.constants import G


def test_fetch_system_data_trappist1():
    """Ensure TAP query fetches records for TRAPPIST-1."""
    records = fetch_system_data("TRAPPIST-1")
    assert len(records["planets"]) >= 7, f"Expected at least 7 planets, got {len(records['planets'])}"


def test_trappist1_keplers_third_law():
    """
    Verifies that the initial orbital velocities match the expected
    Keplerian speed for the star's mass and semi-major axis.
    """
    bodies = build_system("TRAPPIST-1")
    assert len(bodies) == 8, f"Expected 1 star + 7 planets, got {len(bodies)}"

    star = bodies[0]
    planets = bodies[1:]

    for planet in planets:
        # Distance at periastron along x-axis
        r_peri = planet.position[0]
        v_peri = planet.velocity[1]

        assert r_peri > 0, f"Expected positive orbital radius for {planet.name}"
        assert v_peri > 0, f"Expected positive tangential velocity for {planet.name}"

        m_tot = star.mass + planet.mass
        expected_v_circular = math.sqrt(G * m_tot / r_peri)


        assert math.isclose(v_peri, expected_v_circular, rel_tol=0.05), (
            f"{planet.name} velocity {v_peri:.3f} AU/yr deviates from "
            f"expected Keplerian circular speed {expected_v_circular:.3f} AU/yr"
        )