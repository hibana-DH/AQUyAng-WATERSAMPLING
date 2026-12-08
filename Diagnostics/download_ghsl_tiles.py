"""Download JRC GHSL GHS-BUILT-S R2023A (100 m Mollweide) tiles for Chengdu, Hong Kong, and Baltimore."""
from __future__ import annotations

import os
import zipfile
import urllib.request
from pathlib import Path
from PIL import Image

Image.MAX_IMAGE_PIXELS = None  # 10000 x 10000 tile = 100M pixels

OUT = Path(__file__).resolve().parents[1] / "GHSL_Tiles"
OUT.mkdir(parents=True, exist_ok=True)

EPOCHS = [1975, 1990, 2000, 2010, 2020]
TILES = {
    "Chengdu": "R6_C28",
    "HongKong": "R7_C29",
    "Baltimore": "R5_C12",
}

BASE_URL = "https://jeodpp.jrc.ec.europa.eu/ftp/jrc-opendata/GHSL/GHS_BUILT_S_GLOBE_R2023A"


def download_all():
    manifest = []
    for epoch in EPOCHS:
        for city, tile in TILES.items():
            fname = f"GHS_BUILT_S_E{epoch}_GLOBE_R2023A_54009_100_V1_0_{tile}"
            zip_path = OUT / f"{fname}.zip"
            tif_path = OUT / f"{fname}.tif"
            url = f"{BASE_URL}/GHS_BUILT_S_E{epoch}_GLOBE_R2023A_54009_100/V1-0/tiles/{fname}.zip"
            if not tif_path.exists():
                if not zip_path.exists():
                    print(f"Downloading {city} E{epoch} ({tile})...", flush=True)
                    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                    with urllib.request.urlopen(req, timeout=120) as resp, open(zip_path, "wb") as f:
                        while True:
                            chunk = resp.read(1024 * 256)
                            if not chunk:
                                break
                            f.write(chunk)
                with zipfile.ZipFile(zip_path, "r") as zf:
                    for member in zf.namelist():
                        if member.lower().endswith(".tif"):
                            zf.extract(member, OUT)
                            extracted = OUT / member
                            if extracted != tif_path:
                                extracted.rename(tif_path)
                            break
                zip_path.unlink(missing_ok=True)
            # Quick verify GeoTIFF tags + size
            with Image.open(tif_path) as im:
                w, h = im.size
                scale = im.tag_v2.get(33550)
                tie = im.tag_v2.get(33922)
                mode = im.mode
            mb = tif_path.stat().st_size / (1024 * 1024)
            print(f"  OK {city:9s} E{epoch} ({tile}): {mb:5.2f} MB | {w}x{h} {mode} | scale={scale[:2] if scale else None} | origin=({tie[3]:.0f},{tie[4]:.0f})" if tie else f"  OK {tif_path.name}", flush=True)
            manifest.append((city, epoch, tile, str(tif_path), mb))
    print(f"\nCompleted {len(manifest)}/15 GHSL tiles in {OUT}")


if __name__ == "__main__":
    download_all()
