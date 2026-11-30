"""Render a frozen GRPO recipe. Use --execute to start it with local artifacts."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
ARMS = ("fixed8", "four_then_eight", "token", "overlong", "both")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("arm", choices=ARMS)
    p.add_argument("--model", required=True, type=Path)
    p.add_argument("--train", required=True, type=Path)
    p.add_argument("--validation", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--execute", action="store_true")
    args = p.parse_args()
    config = json.loads((ROOT / f"configs/{args.arm}.json").read_text(encoding="utf-8"))
    output = args.output.resolve()
    paths = dict(repo=ROOT, model=args.model.resolve(), train=args.train.resolve(),
                 validation=args.validation.resolve(), output=output, python=sys.executable,
                 ray_tmp=os.environ.get("RAY_TMPDIR", f"/tmp/mopd-{os.getpid()}"))
    env = {k: v.format_map(paths) for k, v in config["environment"].items()}
    cmd = [s.format_map(paths) for s in config["command"]]
    if not args.execute:
        print(json.dumps({"command": cmd, "environment": env}, indent=2))
        return
    if sys.platform != "linux":
        p.error("--execute requires Linux")
    if output.exists():
        p.error(f"choose a new output path: {output}")
    if not args.model.is_dir():
        p.error("supply the FP32 model export from expanded GRPO step 80")
    receipt = json.loads((ROOT / "results/math/data_manifest.json").read_text(encoding="utf-8"))
    for field in ("train", "validation"):
        with getattr(args, field).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != receipt[field + "_sha256"]:
                p.error(f"{field} differs from the frozen recipe")
    subprocess.run(cmd, cwd=ROOT, env={**os.environ, **env}, check=True)


if __name__ == "__main__":
    main()
