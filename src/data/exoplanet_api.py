"""
src/data/exoplanet_api.py
Fetches confirmed exoplanet data directly from the NASA Exoplanet Archive TAP API.
"""

import json
import math
import urllib.parse
import urllib.request
from typing import List

from src.models.body import Body
from src.physics.constants import EARTH_MASS, G

TAP_BASE_URL = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"


def fetch_system_data(hostname: str) -> list:
    """Queries NASA's pscomppars table for planets orbiting `hostname`."""
    query = (
        f"select pl_name, st_mass, pl_masse, pl_orbsmax, pl_orbeccen "
        f"from pscomppars where hostname = '{hostname}' order by pl_orbsmax asc"
    )
    
    params = urllib.parse.urlencode({"query": query, "format": "json"})
    url = f"{TAP_BASE_URL}?{params}"

    headers = {"User-Agent": "Mozilla/5.0"}
    req = urllib.request.Request(url, headers=headers)

    with urllib.request.urlopen(req, timeout=15) as resp:
        return json.loads(resp.read().decode("utf-8"))


def build_system(hostname: str) -> List[Body]:
    """Converts fetched orbital parameters into Body objects at periastron."""
    data = fetch_system_data(hostname)
    if not data:
        raise ValueError(f"No records found for {hostname}")

    star_mass = data[0]["st_mass"] if data[0]["st_mass"] is not None else 0.0898  # TRAPPIST-1 standard mass
    bodies = [Body(hostname, star_mass, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0])]

    for row in data:
        name = row["pl_name"]
        m_earth = row["pl_masse"] or 1.0
        m_solar = m_earth * EARTH_MASS
        
        a = row["pl_orbsmax"]
        if a is None or a <= 0:
            continue
            
        e = row["pl_orbeccen"] if row["pl_orbeccen"] is not None else 0.0

        # Position and velocity
        r_peri = a * (1.0 - e)
        mu = G * (star_mass + m_solar)
        v_peri = math.sqrt(mu * (2.0 / r_peri - 1.0 / a))

        bodies.append(Body(name, m_solar, [r_peri, 0.0, 0.0], [0.0, v_peri, 0.0]))

    return bodies


if __name__ == "__main__":
    test_star = "TRAPPIST-1"
    system = build_system(test_star)
    print(f"Loaded {len(system)} bodies for {test_star}:")
    for b in system:
        print(f"  {b.name:<14} | Mass: {b.mass:.2e} M_sun | r_x: {b.position[0]:.4f} AU | v_y: {b.velocity[1]:.2f} AU/yr")