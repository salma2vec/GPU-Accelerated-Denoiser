"""Install a checksum-pinned compiler subset for Linux x86_64 CI; no driver."""
from pathlib import Path
import hashlib
import json
import platform
import shutil
import sys
import tarfile
import tempfile
import urllib.request

BASE = "https://developer.download.nvidia.com/compute/cuda/redist/"


def install(destination):
    if platform.system() != "Linux" or platform.machine() != "x86_64":
        raise RuntimeError("this CI helper supports Linux x86_64 only")
    destination = Path(destination).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(Path(__file__).with_name("cuda_ci_manifest.json").read_text())
    with tempfile.TemporaryDirectory() as directory:
        temp = Path(directory)
        for name, component in manifest.items():
            archive = temp / (name + ".tar.xz")
            with urllib.request.urlopen(BASE + component["relative_path"], timeout=60) as source, archive.open("wb") as target:
                shutil.copyfileobj(source, target)
            digest = hashlib.sha256(archive.read_bytes()).hexdigest()
            if digest != component["sha256"]:
                raise RuntimeError(f"checksum mismatch for {name}")
            unpack = temp / name
            unpack.mkdir()
            with tarfile.open(archive) as bundle:
                bundle.extractall(unpack, filter="data")
            root, = unpack.iterdir()
            for item in root.iterdir():
                if item.is_dir():
                    shutil.copytree(item, destination / item.name, dirs_exist_ok=True, symlinks=True)
                else:
                    shutil.copy2(item, destination / item.name)
            print(f"Verified {name}", flush=True)
    if not (destination / "lib64").exists():
        (destination / "lib64").symlink_to("lib", target_is_directory=True)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: python tools/install_cuda_ci.py DESTINATION (Python 3.12+)")
    install(sys.argv[1])
