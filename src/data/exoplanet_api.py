"""
src/data/exoplanet_api.py
Fetches confirmed exoplanet data directly from the NASA Exoplanet Archive TAP API.
"""

import json
import math
import urllib.parse
import urllib.request
from typing import List
from pathlib import Path
import numpy as np
from src.physics import constants
from src.models.body import Body
from src.physics.constants import EARTH_MASS, G

TAP_BASE_URL = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"
CACHE_DIR = Path(__file__).resolve().parent / "cache"

# Published literature values (Agol et al. 2021) for TRAPPIST-1
TRAPPIST1_FALLBACK = {
    "star": {"name": "TRAPPIST-1", "mass": 0.0898, "radius": 0.1192},
    "planets": [
        {"name": "TRAPPIST-1 b", "mass_earth": 1.374, "a_au": 0.01154, "ecc": 0.00622, "inc_deg": 89.728},
        {"name": "TRAPPIST-1 c", "mass_earth": 1.308, "a_au": 0.01580, "ecc": 0.00654, "inc_deg": 89.778},
        {"name": "TRAPPIST-1 d", "mass_earth": 0.388, "a_au": 0.02227, "ecc": 0.00837, "inc_deg": 89.896},
        {"name": "TRAPPIST-1 e", "mass_earth": 0.692, "a_au": 0.02925, "ecc": 0.00510, "inc_deg": 89.793},
        {"name": "TRAPPIST-1 f", "mass_earth": 1.039, "a_au": 0.03849, "ecc": 0.01007, "inc_deg": 89.740},
        {"name": "TRAPPIST-1 g", "mass_earth": 1.321, "a_au": 0.04683, "ecc": 0.00208, "inc_deg": 89.742},
        {"name": "TRAPPIST-1 h", "mass_earth": 0.326, "a_au": 0.06189, "ecc": 0.00567, "inc_deg": 89.805},
    ],
}


def _construct_bodies_from_data(data: dict) -> list[Body]:
    bodies = []
    star_info = data["star"]
    bodies.append(
        Body(
            name=star_info["name"],
            mass=star_info["mass"],
            position=[0.0, 0.0, 0.0],
            velocity=[0.0, 0.0, 0.0],
        )
    )

    m_star = star_info["mass"]
    for p in data["planets"]:
        m_sol = p["mass_earth"] * constants.EARTH_MASS
        a = p["a_au"]
        e = p["ecc"]

        # Position at periastron
        r_peri = a * (1.0 - e)

        # Vis-viva circular/periastron approximation: v = sqrt(G * (M + m) * (2/r - 1/a))
        mu = constants.G * (m_star + m_sol)
        v_peri = np.sqrt(mu * (2.0 / r_peri - 1.0 / a))

        # Apply inclination tilt relative to xy-plane (90 deg = coplanar)
        inc_rad = np.radians(p.get("inc_deg", 90.0) - 90.0)
        vy = v_peri * np.cos(inc_rad)
        vz = v_peri * np.sin(inc_rad)

        bodies.append(
            Body(
                name=p["name"],
                mass=m_sol,
                position=[r_peri, 0.0, 0.0],
                velocity=[0.0, vy, vz],
            )
        )
    return bodies


def build_system(system_name: str = "TRAPPIST-1") -> list[Body]:
    """Fetches system data from NASA Exoplanet Archive with offline fallback."""
    # Check local JSON cache first
    CACHE_DIR.mkdir(exist_ok=True)
    cache_file = CACHE_DIR / f"{system_name.replace(' ', '_').lower()}.json"

    if cache_file.exists():
        try:
            with open(cache_file, "r") as f:
                data = json.load(f)
            print(f"Loaded {system_name} data from local cache.")
            return _construct_bodies_from_data(data)
        except Exception:
            pass

    # Try live query to NASA TAP API
    base_url = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync?"
    query = (
        f"select pl_name, pl_bmasse, pl_orbsmax, pl_orbeccen, pl_orbincl, st_mass "
        f"from ps where hostname = '{system_name}' and default_flag = 1"
    )
    params = urllib.parse.urlencode({"query": query, "format": "json"})

    try:
        req = urllib.request.Request(
            base_url + params,
            headers={"User-Agent": "NBodyOrbitalSim/1.0 (Academic Research)"},
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            rows = json.loads(resp.read().decode("utf-8"))

        if not rows:
            raise ValueError(f"No records returned for {system_name}")

        planets_data = []
        st_mass = float(rows[0]["st_mass"]) if rows[0].get("st_mass") else 0.0898

        for row in rows:
            planets_data.append(
                {
                    "name": row["pl_name"],
                    "mass_earth": float(row.get("pl_bmasse") or 1.0),
                    "a_au": float(row.get("pl_orbsmax") or 0.02),
                    "ecc": float(row.get("pl_orbeccen") or 0.005),
                    "inc_deg": float(row.get("pl_orbincl") or 90.0),
                }
            )

        data = {
            "star": {"name": system_name, "mass": st_mass},
            "planets": planets_data,
        }

        # Save to local cache for future offline runs
        with open(cache_file, "w") as f:
            json.dump(data, f, indent=2)

        return _construct_bodies_from_data(data)

    except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError) as e:
        print(f"NASA Archive unavailable ({e}). Using verified fallback parameters.")
        if system_name.upper() == "TRAPPIST-1":
            return _construct_bodies_from_data(TRAPPIST1_FALLBACK)
        raise RuntimeError(f"Unable to fetch data for {system_name} and no fallback available.")


def fetch_system_data(hostname: str) -> dict:
    base_url = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync?"
    query = (
        f"select pl_name, pl_bmasse, pl_orbsmax, pl_orbeccen, pl_orbincl, st_mass "
        f"from ps where hostname = '{hostname}' and default_flag = 1"
    )
    params = urllib.parse.urlencode({"query": query, "format": "json"})

    try:
        req = urllib.request.Request(
            base_url + params,
            headers={"User-Agent": "NBodyOrbitalSim/1.0 (Academic Research)"},
        )
        with urllib.request.urlopen(req, timeout=15) as resp:
            rows = json.loads(resp.read().decode("utf-8"))

        if not rows:
            raise ValueError(f"No records returned for {hostname}")

        planets_data = []
        st_mass = (
            float(rows[0]["st_mass"]) if rows[0].get("st_mass") else 0.0898
        )

        for row in rows:
            planets_data.append(
                {
                    "name": row["pl_name"],
                    "mass_earth": float(row.get("pl_bmasse") or 1.0),
                    "a_au": float(row.get("pl_orbsmax") or 0.02),
                    "ecc": float(row.get("pl_orbeccen") or 0.005),
                    "inc_deg": float(row.get("pl_orbincl") or 90.0),
                }
            )

        return {"star": {"name": hostname, "mass": st_mass}, "planets": planets_data}

    except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError) as e:
        print(f"NASA Archive request failed ({e}). Loading offline fallback data.")
        if "TRAPPIST-1" in hostname.upper():
            return TRAPPIST1_FALLBACK
        raise RuntimeError(f"API unavailable and no fallback defined for {hostname}")


def build_system(hostname: str = "TRAPPIST-1") -> list[Body]:
    data = fetch_system_data(hostname)

    if isinstance(data, dict):
        star_mass = data.get("star", {}).get("mass") or 0.0898
        raw_planets = data.get("planets", [])
    elif isinstance(data, list) and len(data) > 0:
        star_mass = data[0].get("st_mass") or 0.0898
        raw_planets = data
    else:
        star_mass = 0.0898
        raw_planets = []

    # Star sits at origin
    star = Body(
        name=hostname,
        mass=float(star_mass),
        position=[0.0, 0.0, 0.0],
        velocity=[0.0, 0.0, 0.0],
    )
    bodies = [star]

    for p in raw_planets:
        # Support both NASA API table keys and fallback dict keys
        name = p.get("pl_name") or p.get("name", "Unknown Planet")
        mass_earth = float(p.get("pl_bmasse") or p.get("mass_earth") or 1.0)
        a_au = float(p.get("pl_orbsmax") or p.get("a_au") or 0.02)
        ecc = float(p.get("pl_orbeccen") or p.get("ecc") or 0.005)
        inc_deg = float(p.get("pl_orbincl") or p.get("inc_deg") or 90.0)

        # Convert to solar masses
        m_sol = mass_earth * constants.EARTH_MASS

        # Periastron starting state
        r_peri = a_au * (1.0 - ecc)
        mu = constants.G * (star_mass + m_sol)
        v_peri = np.sqrt(mu * (2.0 / r_peri - 1.0 / a_au))

        # Inclination tilt into Z
        inc_rad = np.radians(inc_deg - 90.0)
        vy = v_peri * np.cos(inc_rad)
        vz = v_peri * np.sin(inc_rad)

        bodies.append(
            Body(
                name=name,
                mass=m_sol,
                position=[r_peri, 0.0, 0.0],
                velocity=[0.0, vy, vz],
            )
        )

    return bodies


if __name__ == "__main__":
    test_star = "TRAPPIST-1"
    system = build_system(test_star)
    print(f"Loaded {len(system)} bodies for {test_star}:")
    for b in system:
        print(f"  {b.name:<14} | Mass: {b.mass:.2e} M_sun | r_x: {b.position[0]:.4f} AU | v_y: {b.velocity[1]:.2f} AU/yr")