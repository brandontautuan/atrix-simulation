"""Round 2 engine. Explicit latent, native and processed components, no external data readers."""

import hashlib
import math
import time
from collections import Counter
from functools import lru_cache

import numpy as np
from backgrounds import project
from base import CONFIG, LIMIT, NAMES, SEED, N, partition, rng, series
from components import car, crop, process
from generator import analytic, event, make_head
from nuisance import artifact, schedule
from scipy.spatial.distance import cdist

from atrix.forward import gains


def fingerprint(data):
    h = hashlib.sha256()
    for k, x in sorted(data.items()):
        h.update(k.encode())
        h.update(str(x.shape).encode())
        h.update(str(x.dtype).encode())
        h.update(np.ascontiguousarray(x).tobytes())
    return h.hexdigest()


@lru_cache(maxsize=4)
def _operator(names, sites, depth, xyz, axes, conductivity):
    def matrix(bytes_):
        return np.frombuffer(bytes_, np.float64).reshape(-1, 3)

    return gains(list(names), matrix(sites), matrix(depth), matrix(xyz), matrix(axes), conductivity)


def operator(sites, depth, xyz, axes, conductivity):
    return _operator(
        NAMES,
        *[np.ascontiguousarray(x, dtype=np.float64).tobytes() for x in (sites, depth, xyz, axes)],
        tuple(conductivity),
    )


@lru_cache(maxsize=2)
def anatomy(a):
    errors = Counter()
    head = make_head(rng(a, 0, 1), errors)
    h, sites, _names, depth, xyz, axes = head
    lead = operator(sites, depth, xyz, axes, h["conductivity_s_m"])
    assert np.isfinite(lead[0]).all() and np.isfinite(lead[1]).all()
    assert np.max(abs(np.linalg.norm(sites, axis=1) - h["radius_mm"])) < 1e-8
    assert np.min(cdist(xyz, depth)) >= 5
    geometry = fingerprint(
        {
            "sites": sites,
            "depth": depth,
            "xyz": xyz,
            "axes": axes,
            "sigma": np.array(h["conductivity_s_m"]),
        }
    )
    return head, lead, geometry, errors


def slices(x, starts):
    return np.array(
        [v[..., int(s * 2 // 5) : int(s * 2 // 5) + 400] for v, s in zip(x, starts, strict=True)]
    )


def local_field(depth, xyz, axis, sigma):
    """Evaluate the pinned homogeneous local dipole expression in a fixed scalar order."""
    out = np.empty((len(depth), len(xyz)), dtype=float)
    for i, contact in enumerate(depth):
        for j, (source, vector) in enumerate(zip(xyz, axis, strict=True)):
            delta = [(float(a) - float(b)) * 0.001 for a, b in zip(contact, source, strict=True)]
            distance = math.sqrt(sum(k * k for k in delta))
            assert distance >= 0.005
            numerator = sum(k * float(v) for k, v in zip(delta, vector, strict=True))
            out[i, j] = numerator / (4 * math.pi * sigma * distance**3) * 0.001
    return out


def event_bank(a, p, head, blocks):
    h, sites, _, depth, xyz, axes = head
    data = []
    for j in range(4):
        b = next(b for b in blocks if b["slot"] == j)
        centers = [b["center"]] + ([b["center"] + b["gap"]] if b["gap"] else [])
        parts = []
        for k, center in enumerate(centers):
            loc, axis, wave, detail = event(
                rng(a, p, 10 + j, k), center, xyz, axes, depth, h["radius_mm"], "regional"
            )
            # Canonicalize only floating-point orientation roundoff, not the physical draw.
            # Both forward operators consume the same representation.
            axis = np.round(axis, 10)
            assert np.max(abs(np.linalg.norm(axis, axis=1) - 1)) < 1e-9
            template, meta = analytic(rng(a, p, 20 + j, k), sites, center)
            assert cdist(loc, depth).min() >= 5
            parts.append(
                {
                    "loc": loc,
                    "axis": axis,
                    "wave": wave,
                    "template": template,
                    "analytic": meta,
                    "schedule": detail,
                    "center": center,
                }
            )
        left = centers[0] - 45
        right = parts[-1]["schedule"][-1]["stop"]
        start = crop(rng(a, p, 30, j), centers[0], left, right)
        assert start <= left and right <= start + 1000
        data.append({"parts": parts, "start": start, "left": left, "right": right})
    parts = [e for slot in data for e in slot["parts"]]
    s, d = gains(
        list(NAMES),
        sites,
        depth,
        np.vstack([e["loc"] for e in parts]),
        np.vstack([e["axis"] for e in parts]),
        h["conductivity_s_m"],
    )
    local = local_field(
        depth,
        np.vstack([e["loc"] for e in parts]),
        np.vstack([e["axis"] for e in parts]),
        h["conductivity_s_m"][0],
    )
    assert np.allclose(d, local, atol=1e-12, rtol=1e-12)
    index = 0
    for e in parts:
        end = index + len(e["wave"])
        e["C"] = car(s[:, index:end] @ e["wave"])
        # Explicit ordered contraction avoids alignment-dependent BLAS kernels on small depth blocks.
        e["depth"] = car(np.einsum("ij,jt->it", local[:, index:end], e["wave"], optimize=False))
        index = end
    for slot in data:
        for key in ["C", "template", "depth"]:
            slot[key] = sum(e[key] for e in slot["parts"])
    starts = [slot["start"] for slot in data]
    for key in ["C", "template", "depth"]:
        stack = np.stack([slot[key] for slot in data])
        for slot, window in zip(data, slices(process(stack), starts), strict=True):
            slot[key + "_crop"] = window
    for slot in data:
        x = slot["C_crop"]
        template = slot["template_crop"]
        scale = abs(x).max() / abs(template).max()
        slot["scale"] = scale
        slot["A"] = slot["template"] * scale
        slot["A_crop"] = template * scale
        assert abs(abs(slot["A_crop"]).max() - abs(x).max()) < LIMIT["peak_uv"]
    return data


def build(a, p, families, cluster_gap=None):
    clock = time.perf_counter()
    head, lead, geometry, errors = anatomy(a)
    h, sites, names, depth, xyz, axes = head
    t = time.perf_counter()
    blocks = schedule(a, p)
    if cluster_gap is not None:
        for b in blocks:
            if b["slot"] == 3:
                b["gap"] = cluster_gap
    bank = event_bank(a, p, head, blocks)
    btime = time.perf_counter()
    art = np.stack([artifact(a, p, sites, b)[0] for b in blocks])
    projected = project(a, p, head, lead, blocks, families)
    gtime = time.perf_counter()
    starts = [bank[b["slot"]]["start"] for b in blocks]
    pos = np.array([b["target"] for b in blocks])
    event_native = {}
    for key in ["A", "C", "template", "depth"]:
        event_native[key] = np.stack([bank[b["slot"]][key] for b in blocks]) * pos[:, None, None]
    events = {
        key: np.stack([bank[b["slot"]][key + "_crop"] for b in blocks]) * pos[:, None, None]
        for key in event_native
    }
    name = series(a, p)
    for i, b in enumerate(blocks):
        slot = bank[b["slot"]]
        parts = slot["parts"]
        b.update(
            index=i,
            id=f"{name}-B{i}",
            start=starts[i],
            support=[slot["left"], slot["right"]],
            center_s=(b["center"] - starts[i]) / 500,
            scale=slot["scale"],
            artifact=artifact(a, p, sites, b)[1],
            event_ids=[f"{name}-B{i}-E{k}" for k in range(len(parts))] if pos[i] else [],
            events=[
                {key: e[key] for key in ["loc", "axis", "schedule", "analytic", "center"]}
                for e in parts
            ]
            if pos[i]
            else [],
        )
        b["actual_peaks"] = {
            k: int(abs(x[i]).argmax() % 400) if pos[i] else None for k, x in events.items()
        }
    meta = {
        "id": name,
        "anatomy": a,
        "parent": p,
        "split": partition(a),
        "config": CONFIG,
        "seed": [SEED, a, p],
        "geometry": geometry,
        "head": h,
        "sites": sites,
        "contacts": depth,
        "depth_names": names,
        "xyz": xyz,
        "directions": axes,
        "rejections": errors,
        "blocks": blocks,
    }
    computed = {}
    art_crop = slices(process(art), starts)
    for family, raw in projected.items():
        y = raw["scalp"].reshape(19, 8, N).transpose(1, 0, 2)
        noise = raw["noise"].reshape(19, 8, N).transpose(1, 0, 2)
        clean = process(y)
        noise_crop = slices(process(noise), starts)
        bg_native = y + noise + art
        bg = slices(process(bg_native), starts)
        out = {
            "background": bg,
            "artifact": art_crop,
            "noise": noise_crop,
            "clean": slices(clean, starts),
            "A_event": events["A"],
            "C_event": events["C"],
            "A_native_event": events["template"],
            "A": bg + events["A"],
            "C": bg + events["C"],
            "A_native": bg + events["template"],
        }
        if raw["depth"] is not None:
            d = raw["depth"].reshape(len(depth), 8, N).transpose(1, 0, 2)
            out["depth_background"] = slices(process(d), starts)
            out["depth_event"] = events["depth"]
        computed[family] = {"arrays": out, "native": bg_native, "latent": raw, "processed": clean}
    done = time.perf_counter()
    return {
        "meta": meta,
        "bank": bank,
        "event_native": event_native,
        "artifact_native": art,
        "data": computed,
        "time": {
            "geometry_s": t - clock,
            "events_s": btime - t,
            "background_s": gtime - btime,
            "preprocessing_s": done - gtime,
            "generation_s": done - clock,
        },
    }


def integrity(result, full=True):
    blocks = result["meta"]["blocks"]
    starts = [b["start"] for b in blocks]
    pos = np.array([b["target"] for b in blocks])
    assert pos.sum() == 4 and len({b["id"] for b in blocks}) == 8
    assert len({x for b in blocks for x in b["event_ids"]}) == sum(
        len(b["event_ids"]) for b in blocks
    )
    for slot in range(4):
        pair = [b for b in blocks if b["slot"] == slot]
        assert len(pair) == 2 and pair[0]["target"] != pair[1]["target"]
        for key in ["start", "center", "severity", "kind", "state", "gap", "support"]:
            assert pair[0][key] == pair[1][key]
        assert np.array_equal(
            result["artifact_native"][pair[0]["index"]], result["artifact_native"][pair[1]["index"]]
        )
    max_error = max_ref = 0.0
    for d in result["data"].values():
        arrays = d["arrays"]
        bg = arrays["background"]
        assert bg.shape == (8, 19, 400)
        assert all(np.isfinite(x).all() and x.dtype == np.float64 for x in arrays.values())
        assert not (np.ptp(bg, axis=-1) < 1e-10).any()
        assert np.array_equal(arrays["A"][~pos], arrays["C"][~pos])
        max_error = max(
            max_error, np.max(abs(bg - arrays["noise"] - arrays["clean"] - arrays["artifact"]))
        )
        for arm in ["A", "C", "A_native"]:
            x = arrays[arm]
            ev = arrays[arm + "_event"]
            assert not np.any(ev[~pos]) and not np.any(
                result["event_native"]["template" if arm == "A_native" else arm][~pos]
            )
            assert np.all(np.max(abs(ev[pos]), axis=(1, 2)) > 0)
            assert np.array_equal(x[~pos], bg[~pos])
            max_error = max(max_error, np.max(abs(x - ev - bg)))
            max_ref = max(max_ref, np.max(abs(x.sum(1))))
            if full:
                native = result["event_native"]["template" if arm == "A_native" else arm]
                repeated = slices(process(d["native"] + native), starts)
                max_error = max(max_error, np.max(abs(x - repeated)))
        if full:
            disabled = slices(process(d["native"] + np.zeros_like(d["native"])), starts)
            assert np.array_equal(disabled, bg)
        if "depth_event" in arrays:
            assert not arrays["depth_event"][~pos].any()
        assert not np.any(
            abs(arrays["A_event"]).max((1, 2)) - abs(arrays["C_event"]).max((1, 2))
            > LIMIT["peak_uv"]
        )
    assert max_error < LIMIT["recombine_uv"] and max_ref < LIMIT["reference_uv"]
    return {
        "max_error_uv": max_error,
        "max_reference_uv": max_ref,
        "positive": int(pos.sum()),
        "negative": int((~pos).sum()),
    }
