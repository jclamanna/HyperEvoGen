"""Per-invocation records; repeated checkpoint loads never overwrite training metadata."""
import hashlib
import json
import platform
import subprocess
from datetime import datetime, timezone
from importlib.metadata import version, PackageNotFoundError
from pathlib import Path


def dump(path, data):
    path.write_text(json.dumps(data, indent=2, default=str, sort_keys=True) + "\n", encoding="utf-8")


def git(*args):
    try:
        return subprocess.check_output(["git", *args], cwd=Path(__file__).resolve().parents[1],
                                       stderr=subprocess.DEVNULL, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def manifest(directory, args, model, files, **settings):
    import torch
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    dest = Path(directory) / "provenance" / stamp
    dest.mkdir(parents=True)
    dump(dest / "run_config.json", {"arguments": vars(args), "model": dict(model.hparams),
                                    "settings": settings, "alphabet": "-ACDEFGHIKLMNPQRSTVWY"})
    packages = {}
    for name in ("torch", "pytorch-lightning", "numpy", "scipy", "pythae", "torchmetrics",
                 "biotite", "dendropy", "biopython", "scikit-learn"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            pass
    dump(dest / "environment.json", dict(packages=packages, python=platform.python_version(),
         cuda=torch.version.cuda, gpu=torch.cuda.get_device_name() if torch.cuda.is_available() else None,
         git_commit=git("rev-parse", "HEAD"), git_changes=git("status", "--porcelain")))
    records = {}
    for key, name in files.items():
        if not name or not Path(name).is_file():
            continue
        digest = hashlib.sha256()
        with open(name, "rb") as source:
            for chunk in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(chunk)
        records[key] = dict(path=str(name), sha256=digest.hexdigest())
    dump(dest / "input_manifest.json", records)
    print("Run metadata:", dest)
    return dest
