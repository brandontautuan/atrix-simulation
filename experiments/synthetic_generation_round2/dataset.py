"""Synthetic dataset CLI. No external waveform inputs or learned components."""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
from audit_corpus import audit
from backgrounds import FAMILIES
from base import CONFIG, HERE, REPORT, RUN, P, check, dump, partition, series, sha
from corpus import produce, read_manifest, replay, shard
from engine import build, integrity
from storage import io_test


def select(d, arm):
    full = d["data"][next(iter(d["data"]))]["arrays"]
    values = {
        "background": full["background"],
        "artifact": full["artifact"],
        "sensor_noise": full["noise"],
        "clean": full["clean"],
        "mixture": full[arm],
        "event": full[arm + "_event"],
        "native_event": d["event_native"][arm],
        "native_background": d["data"][next(iter(d["data"]))]["native"],
    }
    if arm == "C" and "depth_event" in full:
        values.update(depth_background=full["depth_background"], depth_event=full["depth_event"])
    return values


def send(d, arm, path, fmt):
    values = select(d, arm)
    path.mkdir(parents=True, exist_ok=True)
    if fmt == "npz":
        f = path / "components.npz"
        with f.open("wb") as fp:
            np.savez_compressed(fp, **values)
    elif fmt == "npy":
        for name, x in values.items():
            np.save(path / (name + ".npy"), x, allow_pickle=False)
    else:
        raise ValueError(fmt)
    dump(
        path / "meta.json",
        {
            **d["meta"],
            "arm": arm,
            "units": "uV",
            "reference": "average",
            "array_shapes": {k: v.shape for k, v in values.items()},
            "format": fmt,
        },
    )
    return path


def config(path):
    if path.resolve() != (HERE / "plan.json").resolve() or sha(path) != CONFIG:
        raise ValueError("Only the frozen plan is accepted")
    check()
    print("Verified", CONFIG)


def main():
    parser = argparse.ArgumentParser()
    subs = parser.add_subparsers(dest="command", required=True)
    validate = subs.add_parser("validate-config")
    validate.add_argument("--config", type=Path, default=HERE / "plan.json")
    gen = subs.add_parser("generate")
    gen.add_argument("--background", choices=FAMILIES, default="BG2")
    gen.add_argument("--split", choices=["development", "validation", "test", "all"], default="all")
    gen.add_argument("--run-id", choices=[P["version"]], default=P["version"])
    gen.add_argument("--resume", action="store_true")
    for sub in ["audit", "inspect-example", "benchmark-io", "export"]:
        obj = subs.add_parser(sub)
        obj.add_argument("--manifest", type=Path, default=RUN / "manifest.json")
        if sub == "audit":
            obj.add_argument("--report-dir", type=Path, default=REPORT)
        if sub in ["inspect-example", "export"]:
            obj.add_argument("--anatomy-id", type=int, default=0)
            obj.add_argument("--parent-id", type=int, default=0)
            obj.add_argument("--arm", choices=["A", "C"], default="C")
        if sub == "export":
            obj.add_argument("--format", choices=["npy", "npz", "manifest"], default="npz")
        if sub == "benchmark-io":
            obj.add_argument("--repeat", action="store_true")
    gen.add_argument("--arm", choices=["A", "C"], default="C")
    gen.add_argument("--anatomy-id", type=int)
    gen.add_argument("--parent-id", type=int, default=0)
    args = parser.parse_args()
    check()
    if args.command == "validate-config":
        config(args.config)
    elif args.command == "generate":
        if args.anatomy_id is None:
            if args.background != "BG2":
                raise ValueError("Use --anatomy-id for a comparison background")
            if args.split == "all":
                produce(args.resume)
            else:
                subset = [a for a in range(400) if partition(a) == args.split]
                for a in subset:
                    if not args.resume and (RUN / "corpus" / f"V{a:03d}.json").exists():
                        raise FileExistsError("Use --resume")
                    shard((a, args.background))
                print(
                    "Verified",
                    len(subset),
                    "shards. Use all --resume to finalize the shared manifest.",
                )
        else:
            a, p = args.anatomy_id, args.parent_id
            if args.split not in ("all", partition(a)):
                raise ValueError("Wrong split")
            if p < 0 or p >= P["lineage"]["parents_per_anatomy"][partition(a)]:
                raise ValueError("Wrong parent")
            if args.background != "BG2" and partition(a) == "test":
                raise ValueError("Test cohort only supports frozen BG2")
            output = RUN / "samples" / args.background / series(a, p) / args.arm
            if output.exists() and not args.resume:
                raise FileExistsError(output)
            d = build(a, p, [args.background])
            integrity(d)
            print(send(d, args.arm, output, "npz"))
    elif args.command == "audit":
        audit(args.manifest, args.report_dir)
    elif args.command == "benchmark-io":
        m = read_manifest(args.manifest)
        if args.repeat:
            print(json.dumps(io_test(m["family"]), default=float))
        else:
            print((REPORT / "performance.csv").read_text())
    else:
        a, p = args.anatomy_id, args.parent_id
        if p < 0:
            raise ValueError("Invalid parent")
        d, info = replay(args.manifest, a, p)
        if args.command == "inspect-example":
            print(
                json.dumps(
                    {
                        "id": series(a, p),
                        "split": partition(a),
                        "arm": args.arm,
                        "geometry": d["meta"]["geometry"],
                        "quality": info,
                        "shape": select(d, args.arm)["mixture"].shape,
                        "windows": [
                            {
                                k: b[k]
                                for k in [
                                    "id",
                                    "target",
                                    "state",
                                    "kind",
                                    "event_ids",
                                    "actual_peaks",
                                ]
                            }
                            for b in d["meta"]["blocks"]
                        ],
                    },
                    default=lambda x: x.tolist(),
                    indent=2,
                )
            )
        elif args.format == "manifest":
            m = read_manifest(args.manifest)
            dest = RUN / "export" / "manifest"
            (dest / "corpus").mkdir(parents=True, exist_ok=True)
            for row in m["anatomies"]:
                src = RUN / "corpus" / row["path"]
                dst = dest / "corpus" / row["path"]
                shutil.copyfile(src, dst)
                shutil.copyfile(src.with_suffix(".sha256"), dst.with_suffix(".sha256"))
                assert sha(dst) == row["sha256"]
            dump(dest / "manifest.json", m)
            print(dest)
        else:
            print(send(d, args.arm, RUN / "export" / series(a, p) / args.arm, args.format))


if __name__ == "__main__":
    main()
