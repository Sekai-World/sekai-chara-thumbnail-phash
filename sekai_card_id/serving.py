"""Load a verified release into memory, keeping model and gallery together."""

from __future__ import annotations

import json
import os
import shutil
import tarfile
import tempfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from .embedders import OnnxEmbedder
from .gallery import Gallery
from .preprocess import PREPROCESS_VERSION
from .release import ARCHIVE_FILES, MANIFEST_SCHEMA, sha256_file
from .search import Matcher, TinyFirst

BASE = "https://github.com/Sekai-World/sekai-chara-thumbnail-phash/releases/download/gallery-latest"
MODEL = "embedder-fp32.onnx"
ARCHIVE = "gallery-fp32.tar.gz"


@dataclass(frozen=True)
class Snapshot:
    matcher: TinyFirst
    version: str


def load_release(current: str | None = None) -> Snapshot | None:
    """Use a mounted release when configured, otherwise download from GitHub."""
    mounted = os.getenv("SEKAI_RELEASE_DIR")
    with tempfile.TemporaryDirectory() as work:
        root = Path(work)
        source = Path(mounted) if mounted else root

        def asset(name: str) -> Path:
            path = source / name
            if not mounted:
                with urllib.request.urlopen(f"{BASE}/{name}", timeout=60) as response, path.open("wb") as dest:
                    shutil.copyfileobj(response, dest)
            return path

        manifest = json.loads(asset("manifest.json").read_text())
        if manifest["schema"] != MANIFEST_SCHEMA or manifest["preprocess_version"] != PREPROCESS_VERSION:
            raise ValueError("Incompatible gallery release")
        variant = manifest["variants"]["fp32"]
        version = variant["content_hash"]
        if version == current:
            return None
        for key, name in (("gallery", ARCHIVE), ("model", MODEL)):
            if sha256_file(asset(name)) != variant[key]["sha256"]:
                raise ValueError(f"Checksum mismatch for {name}")
        with tarfile.open(source / ARCHIVE, "r:gz") as archive:
            for name in ARCHIVE_FILES:
                member = archive.getmember(f"gallery/{name}")
                if not member.isfile():
                    raise ValueError(f"Invalid gallery member {name}")
                with archive.extractfile(member) as src, (root / name).open("wb") as dest:
                    shutil.copyfileobj(src, dest)
        gallery = Gallery.load(root)
        if not gallery.reject or gallery.meta["embedder"].get("quant") != "fp32":
            raise ValueError("Expected an fp32 gallery with rejection thresholds")
        model = OnnxEmbedder(source / MODEL, threads=int(os.getenv("SEKAI_THREADS", "6")), batch_size=4)
        return Snapshot(TinyFirst(Matcher(gallery, model)), version)
