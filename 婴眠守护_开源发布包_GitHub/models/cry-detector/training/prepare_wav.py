from __future__ import annotations

import argparse
import csv
import math
import shutil
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data" / "manifest.csv"
EXTERNAL_MANIFEST = ROOT / "data" / "external_holdout_manifest.csv"
DEST = ROOT / "data" / "prepared"
EXTERNAL_DEST = ROOT / "data" / "prepared_external"
TARGET_RATE = 16_000


def prepared_filename(row: dict[str, str]) -> str:
    source = Path(row["path"])
    category = row["original_category"].replace("/", "_").replace("\\", "_")
    return f"{row['source']}__{category}__{source.name}"


def convert_wav(source: Path, destination: Path) -> None:
    samples, rate = sf.read(source, dtype="float32", always_2d=True)
    samples = np.mean(samples, axis=1)
    if not np.all(np.isfinite(samples)):
        samples = np.nan_to_num(samples, nan=0.0, posinf=1.0, neginf=-1.0)

    if rate != TARGET_RATE:
        common = math.gcd(rate, TARGET_RATE)
        samples = resample_poly(samples, TARGET_RATE // common, rate // common).astype(np.float32)

    samples = np.clip(samples, -1.0, 1.0)
    destination.parent.mkdir(parents=True, exist_ok=True)
    sf.write(destination, samples, TARGET_RATE, subtype="PCM_16", format="WAV")


def validate_destination(destination: Path) -> Path:
    if not destination.is_absolute():
        destination = ROOT / destination
    resolved_root = ROOT.resolve()
    resolved_destination = destination.resolve()
    expected_parent = (resolved_root / "data").resolve()
    if resolved_destination.parent != expected_parent or not resolved_destination.name.startswith("prepared"):
        raise RuntimeError(f"Refusing to replace unexpected directory: {resolved_destination}")
    return resolved_destination


def safe_replace_directory(destination: Path) -> None:
    destination = validate_destination(destination)
    if destination.exists():
        shutil.rmtree(destination)


def prepare_manifest(manifest: Path, destination_root: Path) -> None:
    if not manifest.is_absolute():
        manifest = ROOT / manifest
    destination_root = validate_destination(destination_root)
    if not manifest.exists():
        raise FileNotFoundError(manifest)
    safe_replace_directory(destination_root)

    with manifest.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    destinations: set[Path] = set()
    for index, row in enumerate(rows, start=1):
        source = ROOT / row["path"]
        split = row["split"]
        destination = destination_root / split / row["label"] / prepared_filename(row)
        if destination in destinations:
            raise RuntimeError(f"Prepared filename collision: {destination}")
        destinations.add(destination)
        convert_wav(source, destination)
        if index % 500 == 0 or index == len(rows):
            print(f"Prepared {manifest.name}: {index}/{len(rows)} files")


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert manifest audio to 16 kHz mono PCM WAV files.")
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--destination", type=Path, default=DEST)
    parser.add_argument("--external-manifest", type=Path, default=EXTERNAL_MANIFEST)
    parser.add_argument("--external-destination", type=Path, default=EXTERNAL_DEST)
    parser.add_argument("--skip-external", action="store_true")
    args = parser.parse_args()

    prepare_manifest(args.manifest, args.destination)
    print(f"Prepared training dataset: {validate_destination(args.destination)}")
    if not args.skip_external:
        prepare_manifest(args.external_manifest, args.external_destination)
        print(f"Prepared locked external holdout: {validate_destination(args.external_destination)}")


if __name__ == "__main__":
    main()
