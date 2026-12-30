"""Build a reproducible download without including local configuration or secrets."""

from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

source = Path(__file__).resolve().parent
target = source.parents[2] / "viweb-frontend/public/vision-studio-edge.zip"
with ZipFile(target, "w") as package:
    for name in ("README.md", "requirements-camera.txt", "vi_edge/__init__.py", "vi_edge/camera.py"):
        package.writestr(ZipInfo(name), (source / name).read_bytes(), compress_type=ZIP_DEFLATED)
