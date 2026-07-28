from __future__ import annotations

import json
from pathlib import Path

import numpy as np

try:
    from scripts.evaluate_external import build_features as build_external_features
    from scripts.train_model import FEATURE_DIR, MODEL_DIR, OUTPUT_DIR, confusion
    from scripts.validate_tflite import file_labels, run_interpreter, temporal_predictions
except ImportError:
    from evaluate_external import build_features as build_external_features
    from train_model import FEATURE_DIR, MODEL_DIR, OUTPUT_DIR, confusion
    from validate_tflite import file_labels, run_interpreter, temporal_predictions


def load_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as cached:
        return {name: cached[name] for name in cached.files}


def evaluate_dataset(
    data: dict[str, np.ndarray],
    cry_probabilities: np.ndarray,
    speech_probabilities: np.ndarray,
    cry_threshold: float,
    speech_threshold: float,
) -> dict[str, object]:
    veto = speech_probabilities >= speech_threshold
    combined_probabilities = np.where(veto, 0.0, cry_probabilities)
    labels = data["y"]
    labels_by_file = file_labels(data)
    counts = np.asarray(
        [np.sum(data["file_ids"] == file_id) for file_id in range(len(data["file_paths"]))]
    )
    eligible = counts >= 4
    baseline_temporal = temporal_predictions(data, cry_probabilities, cry_threshold)
    combined_temporal = temporal_predictions(data, combined_probabilities, cry_threshold)
    return {
        "windows": int(len(labels)),
        "files": int(len(labels_by_file)),
        "vetoed_windows": int(np.sum(veto)),
        "baseline_window_metrics": confusion(labels, cry_probabilities, cry_threshold),
        "combined_window_metrics": confusion(labels, combined_probabilities, cry_threshold),
        "baseline_temporal_metrics": confusion(
            labels_by_file[eligible], baseline_temporal[eligible], 0.5
        ),
        "combined_temporal_metrics": confusion(
            labels_by_file[eligible], combined_temporal[eligible], 0.5
        ),
        "baseline_temporal_predictions": baseline_temporal,
        "combined_temporal_predictions": combined_temporal,
        "eligible": eligible,
        "combined_probabilities": combined_probabilities,
        "veto": veto,
    }


def serializable(result: dict[str, object]) -> dict[str, object]:
    return {
        key: value
        for key, value in result.items()
        if key
        not in {
            "baseline_temporal_predictions",
            "combined_temporal_predictions",
            "eligible",
            "combined_probabilities",
            "veto",
        }
    }


def main() -> None:
    cry_model = MODEL_DIR / "baby_cry_mfe_int8.tflite"
    speech_model = MODEL_DIR / "speech_veto_int8.tflite"
    cry_config = json.loads((MODEL_DIR / "deployment_config.json").read_text(encoding="utf-8"))
    speech_config = json.loads(
        (MODEL_DIR / "speech_veto_config.json").read_text(encoding="utf-8")
    )
    cry_threshold = float(cry_config["cry_probability_threshold"])
    speech_threshold = float(speech_config["speech_probability_threshold"])

    internal = load_npz(FEATURE_DIR / "test.npz")
    external = build_external_features(False)
    internal_result = evaluate_dataset(
        internal,
        run_interpreter(cry_model, internal["x"]),
        run_interpreter(speech_model, internal["x"]),
        cry_threshold,
        speech_threshold,
    )
    external_cry_probabilities = run_interpreter(cry_model, external["x"])
    external_speech_probabilities = run_interpreter(speech_model, external["x"])
    external_result = evaluate_dataset(
        external,
        external_cry_probabilities,
        external_speech_probabilities,
        cry_threshold,
        speech_threshold,
    )

    external_sources = external["file_sources"]
    external_window_sources = external_sources[external["file_ids"]]
    speech_windows = external_window_sources == "speech_commands_mini"
    candidate_files = external_sources == "infant_cry_mit"
    candidate_labels = file_labels(external)[candidate_files]
    baseline_candidate = external_result["baseline_temporal_predictions"][candidate_files]
    combined_candidate = external_result["combined_temporal_predictions"][candidate_files]

    category_results: dict[str, dict[str, int]] = {}
    internal_labels = file_labels(internal)
    for category in sorted(set(internal["file_categories"].tolist())):
        mask = (internal["file_categories"] == category) & (internal_labels == 0)
        if not np.any(mask):
            continue
        category_results[str(category)] = {
            "files": int(np.sum(mask)),
            "baseline_triggers": int(
                np.sum(internal_result["baseline_temporal_predictions"][mask])
            ),
            "combined_triggers": int(
                np.sum(internal_result["combined_temporal_predictions"][mask])
            ),
        }

    result = {
        "cry_threshold": cry_threshold,
        "speech_veto_threshold": speech_threshold,
        "total_tflite_bytes": cry_model.stat().st_size + speech_model.stat().st_size,
        "internal_test": serializable(internal_result),
        "external_holdout": serializable(external_result),
        "external_candidate_temporal_baseline": confusion(
            candidate_labels, baseline_candidate, 0.5
        ),
        "external_candidate_temporal_two_stage": confusion(
            candidate_labels, combined_candidate, 0.5
        ),
        "external_speech_holdout": {
            "files": int(np.sum(speech_windows)),
            "baseline_cry_false_positives": int(
                np.sum(external_cry_probabilities[speech_windows] >= cry_threshold)
            ),
            "two_stage_cry_false_positives": int(
                np.sum(
                    external_result["combined_probabilities"][speech_windows] >= cry_threshold
                )
            ),
            "speech_windows_vetoed": int(
                np.sum(external_speech_probabilities[speech_windows] >= speech_threshold)
            ),
        },
        "internal_negative_categories": category_results,
    }
    output = OUTPUT_DIR / "two_stage_evaluation.json"
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
