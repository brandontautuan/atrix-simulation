"""Event-specific dipoles in a bounded temporal region of the spherical head."""

from copy import deepcopy

import numpy as np


def offset(center, half_width, contacts, radius, rng):
    """Uniform ellipsoid with an inner contact exclusion and a finite local reach."""
    for _ in range(256):
        u = rng.uniform(-1, 1, 3)
        if u @ u > 1:
            continue
        xyz = center + u * half_width
        distance = np.linalg.norm(contacts - xyz, axis=1).min()
        if 5 <= distance <= 20 and np.linalg.norm(xyz) < radius * 0.9:
            return xyz
    raise ValueError("No admissible event position in the configured region")


def orient(direction, angle, rng):
    """Uniform solid angle around the specified regional axis."""
    axis = np.asarray(direction, float)
    axis /= np.linalg.norm(axis)
    tangent = rng.normal(size=3)
    tangent -= axis * (axis @ tangent)
    tangent /= np.linalg.norm(tangent)
    cosine = rng.uniform(np.cos(np.deg2rad(angle)), 1)
    return cosine * axis + np.sqrt(1 - cosine**2) * tangent


def expand(config, contacts):
    """Separate random streams keep placement, orientation and propagation ablations paired."""
    settings = config["ensemble"]
    widths = np.asarray(settings.get("location_mm", [0, 0, 0]), float)
    angle = settings.get("orientation_deg", 0)
    if widths.shape != (3,) or not np.all(np.isfinite(widths)) or np.any(widths < 0):
        raise ValueError("Expected three nonnegative ellipsoid radii")
    if not 0 <= angle <= 180:
        raise ValueError("Invalid cone angle")
    propagation = settings.get("propagation")
    sources = config["sources"] + config.get("local_sources", [])
    region_count = len(sources)
    projects = []
    events = []
    for trial, original in enumerate(config["events"]):
        event = deepcopy(original)
        streams = np.random.SeedSequence([config["seed"], trial, 802]).spawn(3)
        location, orientation, timing = [np.random.default_rng(s) for s in streams]
        path = list(event["path"])
        if propagation:
            pool = [i for i in propagation["regions"] if i not in path[:1]]
            if len(set(pool)) != len(pool) or any(i < 0 or i >= region_count for i in pool):
                raise ValueError("Invalid recruitment pool")
            count = timing.integers(0, min(len(pool), propagation["max_secondary"]) + 1)
            path = path[:1] + timing.choice(pool, count, replace=False).tolist()
            event["delay_ms"] = float(timing.uniform(*propagation["delay_ms"]))
            event["attenuation"] = float(timing.uniform(*propagation["attenuation"]))
            event["duration"] = float(timing.uniform(*propagation["duration_s"]))
            # Preserve the first peak's physical time across the duration ablation.
            hz = config["source_hz"]
            t0 = round(original["onset"] * hz) + round(0.2 * round(original["duration"] * hz))
            event["onset"] = (t0 - round(0.2 * round(event["duration"] * hz))) / hz
            event["primary_peak_sample"] = t0
        event["path"] = []
        for region in path:
            if not 0 <= region < region_count:
                raise ValueError("Unknown source region")
            source = sources[region]
            xyz = np.asarray(source["xyz_mm"], float)
            if widths.any():
                xyz = offset(xyz, widths, contacts, config["head"]["radius_mm"], location)
            direction = source["direction"]
            if angle:
                direction = orient(direction, angle, orientation)
            event["path"].append(region_count + len(projects))
            projects.append((xyz, direction, region, trial))
        events.append(event)
    return events, projects
