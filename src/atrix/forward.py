"""Quasistatic dipole gains in µV per nA m."""

import mne
import numpy as np


def geometry(config, rng):
    radius = config["radius_mm"]
    if radius <= 0 or config["jitter_mm"] < 0:
        raise ValueError("Invalid head radius or jitter")
    if "scalp_mm" in config:
        positions = config["scalp_mm"]
        names = list(positions)
    else:
        montage = mne.channels.make_standard_montage(config["montage"])
        positions = montage.get_positions()["ch_pos"]
        names = config["scalp"]
    scalp = np.array([positions[n] for n in names], float)
    if not np.isfinite(scalp).all() or np.any(np.linalg.norm(scalp, axis=1) == 0):
        raise ValueError("Invalid scalp positions")
    scalp += (
        rng.normal(0, config["jitter_mm"] / radius, scalp.shape)
        * np.linalg.norm(scalp, axis=1)[:, None]
    )
    scalp *= radius / np.linalg.norm(scalp, axis=1)[:, None]
    contacts = config["contacts_mm"]
    depth = np.array(list(contacts.values()), float)
    depth += rng.normal(0, config["jitter_mm"], depth.shape)
    if not np.isfinite(depth).all() or np.any(np.linalg.norm(depth, axis=1) >= radius * 0.9):
        raise ValueError("Depth electrodes must lie inside the inner shell")
    return names, scalp, list(contacts), depth


def gains(names, scalp, depth, sources, directions, sigmas):
    radius = np.linalg.norm(scalp[0]) * 1e-3
    if len(sigmas) != 4 or min(sigmas) <= 0 or not np.isfinite(sigmas).all():
        raise ValueError("Expected four positive conductivities")
    if np.any(np.linalg.norm(sources, axis=1) == 0):
        raise ValueError("MNE sphere solver requires a noncentral dipole")
    if np.any(np.linalg.norm(sources, axis=1) >= radius * 900):
        raise ValueError("Dipole outside brain shell")
    info = mne.create_info(names, 1000, "eeg")
    montage = mne.channels.make_dig_montage(
        ch_pos=dict(zip(names, scalp * 1e-3, strict=True)), coord_frame="head"
    )
    info.set_montage(montage)
    model = mne.make_sphere_model(r0=(0, 0, 0), head_radius=radius, sigmas=sigmas, verbose=False)
    n = len(sources)
    dipoles = mne.Dipole(np.arange(n) * 0.001, sources * 1e-3, np.ones(n), directions, np.ones(n))
    fwd, _ = mne.make_forward_dipole(dipoles, model, info, verbose=False)
    if not np.allclose(fwd["source_rr"], sources * 1e-3):
        raise ValueError("Unexpected source ordering")
    scalp_gain = fwd["sol"]["data"].astype(float) * 1e-3
    # Local approximation with a homogeneous brain, point contacts and no boundaries.
    delta = (depth[:, None, :] - sources[None, :, :]) * 1e-3
    distance = np.linalg.norm(delta, axis=2)
    if np.min(distance) < 0.005:
        raise ValueError("Source within 5 mm of contact")
    depth_gain = (delta * directions).sum(axis=2) / (4 * np.pi * sigmas[0] * distance**3) * 1e-3
    return scalp_gain, depth_gain


def reference(data, names, mode):
    if mode == "average":
        return data - data.mean(axis=0)
    if mode == "bipolar":
        return data[:-1] - data[1:]
    index = names.index(mode)
    return np.delete(data - data[index], index, axis=0)
