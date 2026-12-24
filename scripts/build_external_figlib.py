"""Build a small external validation set from HPWREN FIgLib (Fix F, part 1).

FIgLib sequences are fixed-camera wildland fire image series. Each JPEG is named

    <origin_timestamp>_<offset_seconds_from_visible_plume>.jpg

so the sign of the offset gives the label without any manual annotation:
negative offsets are frames before the smoke plume is visible (scene "neither"),
offset 0 is the first frame with a visible plume. We take recent sequences
(2024-2025, i.e. after D-Fire was collected) so they cannot be inside D-Fire,
and we still check every frame against all D-Fire images with the same 64-bit
dHash rule as the leak-free test subset (distance <= 1).

Output:
    data/external/images/<sequence>__<file>.jpg
    data/external/labels.csv   image,scene_label,sequence,offset_seconds,dfire_min_dhash

Usage:
    python scripts/build_external_figlib.py                 # download + label
    python scripts/build_external_figlib.py --skip-download # relabel existing files
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from forfire.data.duplicates import dhash, hamming  # noqa: E402

BASE = "https://cdn.hpwren.ucsd.edu/HPWREN-FIgLib-Data"

# Recent sequences from different cameras; all postdate the D-Fire collection.
# Every sequence was inspected: within the positive window the smoke plume is
# clearly visible and no flames are visible in the frame.
SEQUENCES = [
    ("20250107_PalisadesFire_dwpgm-s-mobo-c", 600, 2400),
    ("20250905_LodgeFire_sm-n-mobo-c", 600, 2400),
    ("20240719_ForkFire_wilson-e-mobo-c", 900, 2400),
    ("20250710_SpringsFire_lp-n-mobo-c", 600, 2400),
    ("20240724_GroveFire_hp-e-mobo-c", 1200, 2400),
]
NEGATIVES_PER_SEQUENCE = 10   # frames at least 2 min before the plume appears
POSITIVES_PER_SEQUENCE = 10   # frames 10 to 40 min after the plume appears
NEGATIVE_MAX_OFFSET = -120
FRAME = re.compile(r"(\d+)_([+-]\d+)\.jpg")


def fetch(url: str, retries: int = 4) -> bytes:
    last = None
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=60) as response:
                return response.read()
        except Exception as error:  # noqa: BLE001
            last = error
            time.sleep(2 + 2 * attempt)
    raise RuntimeError(f"failed {url}: {last}")


def list_sequence(sequence: str) -> list[tuple[str, int]]:
    html = fetch(f"{BASE}/{sequence}/index.html").decode("utf-8", "ignore")
    frames = {}
    for name, offset in FRAME.findall(html):
        frames[f"{name}_{offset}.jpg"] = int(offset)
    return sorted(frames.items(), key=lambda item: (item[1], item[0]))


def evenly(items: list, count: int) -> list:
    if len(items) <= count:
        return items
    return [items[round(i * (len(items) - 1) / (count - 1))] for i in range(count)]


def dfire_hashes(cache: Path) -> dict[str, int]:
    if cache.is_file():
        return json.loads(cache.read_text(encoding="utf-8"))
    hashes: dict[str, int] = {}
    for path in sorted((ROOT / "dfire" / "images").glob("*/*")):
        if path.suffix.lower() in {".jpg", ".jpeg", ".png"}:
            try:
                hashes[path.relative_to(ROOT / "dfire").as_posix()] = dhash(path)
            except Exception:  # noqa: BLE001
                continue
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(hashes), encoding="utf-8")
    return hashes


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="data/external")
    parser.add_argument("--skip-download", action="store_true")
    args = parser.parse_args()
    out = ROOT / args.out
    images = out / "images"
    images.mkdir(parents=True, exist_ok=True)

    chosen: list[tuple[str, str, int, str]] = []
    for sequence, pos_low, pos_high in SEQUENCES:
        try:
            frames = list_sequence(sequence)
        except Exception as error:  # noqa: BLE001
            print(f"SKIP {sequence}: {error}")
            continue
        negatives = [f for f in frames if f[1] <= NEGATIVE_MAX_OFFSET]
        positives = [f for f in frames if pos_low <= f[1] <= pos_high]
        for name, offset in evenly(negatives, NEGATIVES_PER_SEQUENCE):
            chosen.append((sequence, name, offset, "neither"))
        for name, offset in evenly(positives, POSITIVES_PER_SEQUENCE):
            chosen.append((sequence, name, offset, "smoke_only"))
        print(f"{sequence}: {len(frames)} frames, {len(negatives)} neg, {len(positives)} pos")

    print(f"{len(chosen)} frames selected")
    downloaded = skipped = failed = 0
    for sequence, name, offset, _ in chosen:
        target = images / f"{sequence}__{name}"
        if target.is_file() and target.stat().st_size > 1000:
            skipped += 1
            continue
        if args.skip_download:
            failed += 1
            continue
        try:
            data = fetch(f"{BASE}/{sequence}/{urllib.request.quote(name)}")
            target.write_bytes(data)
            downloaded += 1
        except Exception as error:  # noqa: BLE001
            failed += 1
            print(f"  failed {sequence}/{name}: {error}")
    print(f"downloaded {downloaded}, already present {skipped}, failed {failed}")

    print("hashing D-Fire images (cached after the first run) ...")
    reference = dfire_hashes(out / "dfire_dhash.json")
    print(f"  {len(reference)} D-Fire hashes")

    rows = []
    for sequence, name, offset, label in chosen:
        target = images / f"{sequence}__{name}"
        if not target.is_file():
            continue
        try:
            value = dhash(target)
        except Exception as error:  # noqa: BLE001
            print(f"  unreadable {target.name}: {error}")
            continue
        nearest = min((hamming(value, other) for other in reference.values()), default=99)
        rows.append({"image": target.name, "scene_label": label, "sequence": sequence,
                     "offset_seconds": offset, "dfire_min_dhash": nearest})

    kept = [row for row in rows if row["dfire_min_dhash"] > 1]
    dropped = [row for row in rows if row["dfire_min_dhash"] <= 1]
    with (out / "labels.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["image", "scene_label", "sequence", "offset_seconds", "dfire_min_dhash"])
        writer.writeheader()
        writer.writerows(kept)

    labels = {}
    for row in kept:
        labels[row["scene_label"]] = labels.get(row["scene_label"], 0) + 1
    print(f"wrote {out / 'labels.csv'}: {len(kept)} images {labels}")
    print(f"removed {len(dropped)} frames within dHash <= 1 of a D-Fire image")
    print(f"closest D-Fire dHash distance seen: {min((r['dfire_min_dhash'] for r in rows), default='n/a')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
