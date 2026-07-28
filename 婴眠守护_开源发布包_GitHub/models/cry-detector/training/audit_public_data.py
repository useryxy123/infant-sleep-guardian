from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import shutil
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np

try:
    import soundfile as sf
    from scipy.signal import resample_poly
except ImportError:  # pragma: no cover - reported clearly by CLI
    sf = None
    resample_poly = None


ROOT = Path(__file__).resolve().parents[1]
INCOMING = ROOT / "data_sources" / "incoming" / "tut_rare_2017"
EXTRACTED = ROOT / "data_sources" / "tut_rare_2017"
BASE_MANIFEST = ROOT / "data" / "manifest.csv"
FROZEN_MANIFEST = ROOT / "data" / "external_holdout_manifest.csv"
OUTPUT_MANIFEST = ROOT / "data" / "public_audited_manifest.csv"
REPORT_PATH = ROOT / "outputs" / "public_audio_audit.json"
TARGET_SAMPLE_RATE = 16_000
AUDIO_SUFFIXES = {".wav", ".flac", ".ogg", ".aif", ".aiff"}


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_audio_mono(path: Path, target_sample_rate: int = TARGET_SAMPLE_RATE) -> np.ndarray:
    if sf is None or resample_poly is None:
        raise RuntimeError("soundfile and scipy are required; install requirements.txt")
    audio, sample_rate = sf.read(path, dtype="float32", always_2d=True)
    mono = np.mean(audio, axis=1, dtype=np.float32)
    if sample_rate != target_sample_rate:
        divisor = math.gcd(int(sample_rate), target_sample_rate)
        mono = resample_poly(mono, target_sample_rate // divisor, int(sample_rate) // divisor).astype(np.float32)
    return np.clip(mono, -1.0, 1.0)


def normalized_pcm_hash(path: Path) -> str:
    audio = load_audio_mono(path)
    pcm = np.round(audio * 32767.0).astype("<i2")
    digest = hashlib.sha256()
    digest.update(TARGET_SAMPLE_RATE.to_bytes(4, "little"))
    digest.update(pcm.tobytes())
    return digest.hexdigest()


def acoustic_fingerprint(path: Path, bands: int = 48) -> list[int]:
    audio = load_audio_mono(path)
    if len(audio) < 512:
        audio = np.pad(audio, (0, 512 - len(audio)))
    spectrum = np.abs(np.fft.rfft(audio[: min(len(audio), TARGET_SAMPLE_RATE * 8)])) ** 2
    edges = np.linspace(0, len(spectrum), bands + 1, dtype=int)
    values = np.array([np.mean(spectrum[edges[i] : max(edges[i + 1], edges[i] + 1)]) for i in range(bands)])
    values = np.log1p(values)
    values = (values - values.mean()) / max(float(values.std()), 1.0e-8)
    return np.clip(np.round(values * 16), -127, 127).astype(np.int8).astype(int).tolist()


def assert_no_group_leakage(rows: Iterable[dict[str, str]]) -> None:
    splits_by_group: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        splits_by_group[f"{row['source']}:{row['group_id']}"].add(row["split"])
    leaked = sorted(group for group, splits in splits_by_group.items() if len(splits) > 1)
    if leaked:
        raise ValueError(f"group leakage: {leaked[:5]}")


def extract_archives(force: bool = False) -> list[str]:
    extracted: list[str] = []
    EXTRACTED.mkdir(parents=True, exist_ok=True)
    for archive in sorted(INCOMING.glob("*.zip")):
        destination = EXTRACTED / archive.stem
        marker = destination / ".extracted-ok"
        if marker.exists() and not force:
            continue
        if destination.exists() and force:
            shutil.rmtree(destination)
        destination.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(archive) as zipped:
            for member in zipped.infolist():
                resolved = (destination / member.filename).resolve()
                if not str(resolved).startswith(str(destination.resolve())):
                    raise RuntimeError(f"Unsafe archive path: {member.filename}")
            zipped.extractall(destination)
        marker.write_text(file_sha256(archive), encoding="ascii")
        extracted.append(str(destination.relative_to(ROOT)))
    return extracted


def infer_label(path: Path) -> str | None:
    lowered = str(path).lower().replace("-", "_")
    # TUT mixture filenames name the target class even when the event is absent.
    # They are only labelable with the official event-list metadata.
    if "mixture_data" in lowered or "mixture_dev" in lowered:
        return None
    if "babycry" in lowered or "baby_cry" in lowered:
        return "cry"
    if any(token in lowered for token in ("gunshot", "gun_shot", "glassbreak", "glass_break")):
        return "non_cry"
    return None


def deterministic_split(group_id: str, explicit_path: str) -> str:
    lowered = explicit_path.lower()
    if "devtest" in lowered or "/test/" in lowered.replace("\\", "/"):
        return "new_external"
    if "devtrain" in lowered or "/train/" in lowered.replace("\\", "/"):
        return "train"
    bucket = int(hashlib.sha256(group_id.encode("utf-8")).hexdigest()[:8], 16) % 100
    if bucket < 65:
        return "train"
    if bucket < 80:
        return "validation"
    return "new_external"


def existing_hashes(manifest_path: Path) -> dict[str, str]:
    hashes: dict[str, str] = {}
    if not manifest_path.exists():
        return hashes
    with manifest_path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            path = ROOT / row["path"]
            if path.exists() and path.suffix.lower() in AUDIO_SUFFIXES:
                try:
                    hashes[normalized_pcm_hash(path)] = row["path"]
                except Exception:
                    continue
    return hashes


def audit_audio(rebuild: bool = False) -> dict[str, Any]:
    if OUTPUT_MANIFEST.exists() and REPORT_PATH.exists() and not rebuild:
        return json.loads(REPORT_PATH.read_text(encoding="utf-8"))

    known = existing_hashes(BASE_MANIFEST)
    frozen = existing_hashes(FROZEN_MANIFEST)
    seen: dict[str, str] = {}
    accepted: list[dict[str, Any]] = []
    rejected: list[dict[str, str]] = []

    for path in sorted(EXTRACTED.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in AUDIO_SUFFIXES:
            continue
        label = infer_label(path)
        if label is None:
            continue
        try:
            info = sf.info(path) if sf is not None else None
            pcm_hash = normalized_pcm_hash(path)
            relative = str(path.relative_to(ROOT)).replace("\\", "/")
            if pcm_hash in frozen:
                rejected.append({"path": relative, "reason": "duplicate_of_frozen_holdout", "duplicate": frozen[pcm_hash]})
                continue
            if pcm_hash in known:
                rejected.append({"path": relative, "reason": "duplicate_of_existing_training", "duplicate": known[pcm_hash]})
                continue
            if pcm_hash in seen:
                rejected.append({"path": relative, "reason": "duplicate_within_public_data", "duplicate": seen[pcm_hash]})
                continue
            seen[pcm_hash] = relative
            group_id = path.stem.split("_segment")[0]
            accepted.append(
                {
                    "path": relative,
                    "label": label,
                    "source": "tut_rare_2017",
                    "group_id": group_id,
                    "split": deterministic_split(group_id, relative),
                    "original_category": "baby_cry" if label == "cry" else "tut_hard_negative",
                    "sample_rate": int(info.samplerate) if info else 0,
                    "channels": int(info.channels) if info else 0,
                    "sample_width_bytes": 0,
                    "duration_seconds": round(float(info.duration), 4) if info else 0.0,
                    "license": "Other-Non-Commercial",
                    "file_sha256": file_sha256(path),
                    "pcm_sha256": pcm_hash,
                    "fingerprint": json.dumps(acoustic_fingerprint(path), separators=(",", ":")),
                }
            )
        except Exception as error:
            rejected.append({"path": str(path.relative_to(ROOT)), "reason": "decode_error", "message": str(error)})

    assert_no_group_leakage(accepted)
    OUTPUT_MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "path", "label", "source", "group_id", "split", "original_category", "sample_rate",
        "channels", "sample_width_bytes", "duration_seconds", "license", "file_sha256", "pcm_sha256", "fingerprint",
    ]
    with OUTPUT_MANIFEST.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(accepted)
    report = {
        "accepted": len(accepted),
        "accepted_by_label": {label: sum(row["label"] == label for row in accepted) for label in ("cry", "non_cry")},
        "accepted_by_split": {split: sum(row["split"] == split for row in accepted) for split in ("train", "validation", "new_external")},
        "rejected": len(rejected),
        "rejections": rejected,
        "manifest": str(OUTPUT_MANIFEST.relative_to(ROOT)),
    }
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Extract and audit approved public infant-cry audio.")
    parser.add_argument("--extract", action="store_true")
    parser.add_argument("--rebuild", action="store_true")
    parser.add_argument("--verify-existing", action="store_true")
    args = parser.parse_args()
    extracted = extract_archives(force=args.rebuild) if args.extract else []
    report = audit_audio(rebuild=args.rebuild or args.verify_existing)
    print(json.dumps({"extracted": extracted, **report}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
