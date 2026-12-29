import argparse
import json
from pathlib import Path

from . import acquire, external
from .augment import augment
from .export import export
from .real import read_run
from .recording import identifier, load
from .simulate import configs, simulate


def bundles(root):
    manifest = json.loads((root / "manifest.json").read_text())
    for m in manifest:
        path = root / m["path"]
        if (
            acquire.digest(path / "signals.npz") != m["sha256"]
            or acquire.digest(path / "metadata.json") != m["metadata_sha256"]
        ):
            raise ValueError(f"Manifest mismatch: {path}")
        pair = load(path)
        if any(pair.meta[k] != m[k] for k in ("patient", "kind", "split")):
            raise ValueError("Manifest lineage mismatch")
        yield path, pair


def main():
    parser = argparse.ArgumentParser(
        prog="atrix", description="Paired EEG and SEEG research pipeline"
    )
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("fetch", "import-real"):
        p = commands.add_parser(name)
        p.add_argument("--data", type=Path, default=Path("data"))
        p.add_argument(
            "--subjects", type=identifier, nargs="+", default=["01", "02", "03", "07", "12"]
        )
        p.add_argument("--session", type=identifier, default="01")
        if name == "fetch":
            p.add_argument("source", choices=["openneuro", "vep", "zenodo", "mendeley", "code"])
        else:
            p.add_argument("--trials", type=int)
            p.add_argument("output", type=Path)
    p = commands.add_parser("simulate")
    p.add_argument("config", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--backend", choices=["cpu", "gpu"], default="cpu")
    p = commands.add_parser("augment")
    p.add_argument("input", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--gain", type=float, default=1.03)
    p.add_argument("--noise-fraction", type=float, default=0.02)
    p = commands.add_parser("validate")
    p.add_argument("synthetic", type=Path)
    p.add_argument("real", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--vep", type=Path)
    p = commands.add_parser("study")
    p.add_argument("stage", choices=["fetch", "simulate", "evaluate"])
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--config", type=Path, default=Path("configs/validation.yaml"))
    p.add_argument("--output", type=Path, default=Path("runs/study"))
    p = commands.add_parser("round2")
    p.add_argument("--config", type=Path, default=Path("configs/round2.yaml"))
    p.add_argument("--baseline", type=Path, default=Path("runs/round2/baseline"))
    p.add_argument("--output", type=Path, default=Path("runs/round2/experiments"))
    p.add_argument("--arm", action="append")
    p = commands.add_parser("inspect")
    p.add_argument("input", type=Path)
    args = parser.parse_args()
    if args.command == "round2":
        from .round2 import run

        run(args.config, args.baseline, args.output, args.arm)
    elif args.command == "study":
        from .study import run

        run(args.stage, args.config, args.data, args.output)
    elif args.command == "fetch":
        if args.source == "openneuro":
            for s in args.subjects:
                acquire.fetch_run(args.data / "ds004752", s, args.session)
        elif args.source == "code":
            acquire.fetch_code(args.data / "vep-code")
        else:
            fn = {"vep": external.vep, "zenodo": external.zenodo, "mendeley": external.mendeley}
            fn[args.source](args.data / args.source)
    elif args.command == "import-real":
        export(
            (read_run(args.data / "ds004752", s, args.session, args.trials) for s in args.subjects),
            args.output,
        )
    elif args.command == "simulate":
        export((simulate(c, args.backend) for c in configs(args.config)), args.output)
    elif args.command == "augment":
        export(
            (
                augment(path, args.seed + i, args.gain, args.noise_fraction)
                for i, (path, pair) in enumerate(bundles(args.input))
                if pair.meta["split"] == "train"
            ),
            args.output,
        )
    elif args.command == "validate":
        from .validation import report

        report(bundles(args.synthetic), bundles(args.real), args.output, args.vep)
    elif args.command == "inspect":
        for path, pair in bundles(args.input):
            print(
                path,
                pair.meta["kind"],
                pair.eeg.data.shape,
                pair.seeg.data.shape,
                len(pair.events),
                "events",
                pair.meta.get("warnings", ""),
            )


if __name__ == "__main__":
    main()
