"""Read only exported synthetic shards. Replay selected development parents in bounded batches."""

import time

import numpy as np
from shared import PORT, REPORT, check, dump, fingerprint, read, record, sha


def replay(anatomy, parent, shard):
    from engine import build, integrity
    from engine import fingerprint as parent_hash

    row = shard["parents"][parent]
    result = build(anatomy, parent, ["BG2"])
    data = result["data"]["BG2"]["arrays"]
    assert parent_hash(data) == row["signal"]
    assert result["meta"]["geometry"] == shard["geometry"]
    info = integrity(result)
    for i, b in enumerate(row["windows"]):
        assert [fingerprint(data[x][i]) for x in "AC"] == b["hashes"]
        assert b["support"][0] >= b["start"] and b["support"][1] <= b["start"] + 1000
        assert b["start"] % 5 == 0
        assert bool(data["depth_event"][i].any()) == bool(b["label"])
        for arm in "AC":
            assert bool(data[arm + "_event"][i].any()) == bool(b["label"])
            if b["label"]:
                assert int(abs(data[arm + "_event"][i]).argmax() % 400) == b["peak"][arm]
    return result, info


def main():
    from corpus import accept

    check()
    start = time.perf_counter()
    m = read(PORT / "manifest/manifest.json")
    assert m["family"] == "BG2"
    geometry = set()
    parents = set()
    windows = set()
    ids = set()
    early = []
    picked = {(0, 3), (2, 4), (61, 41), (79, 0), (299, 40)}
    positive = negative = clusters = 0
    for row in m["anatomies"]:
        a = row["anatomy"]
        path = PORT / "manifest/corpus" / f"V{a:03d}.json"
        assert accept(path, a, "BG2") == row["sha256"]
        d = read(path)
        assert d["geometry"] not in geometry
        geometry.add(d["geometry"])
        for p, item in enumerate(d["parents"]):
            assert item["id"] not in parents
            parents.add(item["id"])
            for b in item["windows"]:
                assert b["id"] not in windows and not ids.intersection(b["events"])
                windows.add(b["id"])
                ids.update(b["events"])
                if b["label"]:
                    positive += 1
                    clusters += len(b["events"]) - 1
                    assert b["hashes"][0] != b["hashes"][1]
                    if b["peak"]["C"] == 39:
                        early.append(b)
                        picked.add((a, p))
                    if b["weak"] and a == 23 and p == 0:
                        picked.add((a, p))
                else:
                    negative += 1
                    assert not b["events"] and b["hashes"][0] == b["hashes"][1]
                    assert all(v is None for v in b["peak"].values())
    assert (len(geometry), len(parents), len(windows), positive, negative, clusters, len(ids)) == (
        400,
        12800,
        102400,
        51200,
        51200,
        3000,
        54200,
    )
    assert len(early) == 1
    verified = []
    hashes = read(REPORT / "input_lock.json")["example"]
    for k, h in hashes.items():
        assert sha(PORT / k) == h
    for a, p in sorted(picked):
        assert a < 300
        result, quality = replay(a, p, read(PORT / "manifest/corpus" / f"V{a:03d}.json"))
        verified.append({"id": result["meta"]["id"], **quality})
        if (a, p) == (0, 3):
            data = result["data"]["BG2"]["arrays"]
            for arm in "AC":
                with np.load(PORT / "V000-P03" / arm / "components.npz", allow_pickle=False) as f:
                    for field, key in [
                        ("mixture", arm),
                        ("event", arm + "_event"),
                        ("background", "background"),
                        ("artifact", "artifact"),
                        ("sensor_noise", "noise"),
                    ]:
                        assert np.array_equal(f[field], data[key])
                    assert np.array_equal(f["native_event"], result["event_native"][arm])
                    assert np.array_equal(f["native_background"], result["data"]["BG2"]["native"])
                    assert f["mixture"].shape == (8, 19, 400) and f["native_event"].shape == (
                        8,
                        19,
                        2000,
                    )
    summary = {
        "manifest": sha(PORT / "manifest/manifest.json"),
        "parents": len(parents),
        "anatomies": len(geometry),
        "windows": len(windows),
        "positive": positive,
        "negative": negative,
        "extra_injections": clusters,
        "injections": len(ids),
        "early": early,
        "replayed": verified,
        "asset_scope": "All stored metadata checked. Development parents replayed, both exported arms verified. No historical holdout signals opened.",
        "seconds": time.perf_counter() - start,
    }
    dump(REPORT / "replay.json", summary)
    record("replay", summary)
    print(
        "Checked",
        len(geometry),
        len(parents),
        len(windows),
        len(ids),
        len(picked),
        "replays",
        early[0]["id"],
    )


if __name__ == "__main__":
    main()
