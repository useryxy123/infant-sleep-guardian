from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import wave
from collections import defaultdict
from pathlib import Path

import numpy as np
import tensorflow as tf

try:
    from scripts.prepare_wav import prepared_filename
except ImportError:
    from prepare_wav import prepared_filename


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data" / "manifest.csv"
PREPARED_DIR = ROOT / "data" / "prepared"
FEATURE_DIR = ROOT / "data" / "features" / "logmel_v3_external_augmented"
MODEL_DIR = ROOT / "models"
OUTPUT_DIR = ROOT / "outputs"

SEED = 20260716
SAMPLE_RATE = 16_000
WINDOW_SAMPLES = 16_000
WINDOW_HOP_SAMPLES = 8_000
STFT_FRAME_LENGTH = 400
STFT_FRAME_STEP = 160
FFT_LENGTH = 512
MEL_BINS = 40
LOWER_HZ = 80.0
UPPER_HZ = 3_800.0
TIME_FRAMES = 1 + (WINDOW_SAMPLES - STFT_FRAME_LENGTH) // STFT_FRAME_STEP
LABELS = ["non_cry", "cry"]


def resolve_project_path(path: Path) -> Path:
    return path if path.is_absolute() else ROOT / path


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def set_reproducible_seed() -> None:
    random.seed(SEED)
    np.random.seed(SEED)
    tf.keras.utils.set_random_seed(SEED)
    try:
        tf.config.experimental.enable_op_determinism()
    except Exception:
        pass


def read_manifest() -> list[dict[str, str]]:
    with MANIFEST.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    groups_by_split: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        groups_by_split[row["split"]].add(f"{row['source']}:{row['group_id']}")

    split_names = ("train", "validation", "test")
    for index, left in enumerate(split_names):
        for right in split_names[index + 1 :]:
            overlap = groups_by_split[left] & groups_by_split[right]
            if overlap:
                raise RuntimeError(f"Group leakage between {left} and {right}: {sorted(overlap)[:3]}")
    return rows


def read_pcm16_mono(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as wav:
        if wav.getframerate() != SAMPLE_RATE:
            raise ValueError(f"Expected {SAMPLE_RATE} Hz: {path}")
        if wav.getnchannels() != 1 or wav.getsampwidth() != 2:
            raise ValueError(f"Expected mono 16-bit PCM: {path}")
        samples = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2")
    return samples.astype(np.float32) / 32768.0


def frame_audio(samples: np.ndarray) -> np.ndarray:
    if len(samples) < WINDOW_SAMPLES:
        samples = np.pad(samples, (0, WINDOW_SAMPLES - len(samples)))
    starts = range(0, len(samples) - WINDOW_SAMPLES + 1, WINDOW_HOP_SAMPLES)
    return np.stack([samples[start : start + WINDOW_SAMPLES] for start in starts])


def log_mel_features(waveforms: tf.Tensor) -> tf.Tensor:
    stft = tf.signal.stft(
        waveforms,
        frame_length=STFT_FRAME_LENGTH,
        frame_step=STFT_FRAME_STEP,
        fft_length=FFT_LENGTH,
        window_fn=tf.signal.hann_window,
        pad_end=False,
    )
    power = tf.square(tf.abs(stft))
    mel_matrix = tf.signal.linear_to_mel_weight_matrix(
        num_mel_bins=MEL_BINS,
        num_spectrogram_bins=FFT_LENGTH // 2 + 1,
        sample_rate=SAMPLE_RATE,
        lower_edge_hertz=LOWER_HZ,
        upper_edge_hertz=UPPER_HZ,
    )
    mel = tf.tensordot(power, mel_matrix, axes=1)
    mel.set_shape([None, TIME_FRAMES, MEL_BINS])
    log_mel = tf.math.log(mel + 1.0e-6)
    mean = tf.reduce_mean(log_mel, axis=(1, 2), keepdims=True)
    std = tf.math.reduce_std(log_mel, axis=(1, 2), keepdims=True)
    normalized = (log_mel - mean) / tf.maximum(std, 1.0e-5)
    return normalized[..., tf.newaxis]


def build_feature_cache(split: str, rows: list[dict[str, str]], force: bool) -> dict[str, np.ndarray]:
    cache_path = FEATURE_DIR / f"{split}.npz"
    if cache_path.exists() and not force:
        print(f"Loading cached {split} features: {cache_path}")
        with np.load(cache_path, allow_pickle=False) as cached:
            return {name: cached[name] for name in cached.files}

    split_rows = [row for row in rows if row["split"] == split]
    feature_batches: list[np.ndarray] = []
    label_batches: list[np.ndarray] = []
    file_id_batches: list[np.ndarray] = []
    file_paths: list[str] = []
    file_sources: list[str] = []
    file_categories: list[str] = []

    pending_waveforms: list[np.ndarray] = []
    pending_labels: list[int] = []
    pending_file_ids: list[int] = []

    def flush() -> None:
        if not pending_waveforms:
            return
        wave_batch = np.stack(pending_waveforms).astype(np.float32, copy=False)
        feature_batches.append(log_mel_features(tf.convert_to_tensor(wave_batch)).numpy().astype(np.float32))
        label_batches.append(np.asarray(pending_labels, dtype=np.int8))
        file_id_batches.append(np.asarray(pending_file_ids, dtype=np.int32))
        pending_waveforms.clear()
        pending_labels.clear()
        pending_file_ids.clear()

    for file_id, row in enumerate(split_rows):
        source = PREPARED_DIR / split / row["label"] / prepared_filename(row)
        file_paths.append(source.relative_to(ROOT).as_posix())
        file_sources.append(row["source"])
        file_categories.append(row["original_category"])
        frames = frame_audio(read_pcm16_mono(source))
        label = 1 if row["label"] == "cry" else 0
        for frame in frames:
            pending_waveforms.append(frame)
            pending_labels.append(label)
            pending_file_ids.append(file_id)
            if len(pending_waveforms) >= 256:
                flush()
        if (file_id + 1) % 100 == 0 or file_id + 1 == len(split_rows):
            print(f"Feature extraction {split}: {file_id + 1}/{len(split_rows)} files")
    flush()

    result = {
        "x": np.concatenate(feature_batches, axis=0),
        "y": np.concatenate(label_batches, axis=0),
        "file_ids": np.concatenate(file_id_batches, axis=0),
        "file_paths": np.asarray(file_paths),
        "file_sources": np.asarray(file_sources),
        "file_categories": np.asarray(file_categories),
    }
    FEATURE_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, **result)
    print(f"Cached {split}: {result['x'].shape}, {cache_path}")
    return result


def augment_feature(
    feature: tf.Tensor, label: tf.Tensor, weight: tf.Tensor
) -> tuple[tf.Tensor, tf.Tensor, tf.Tensor]:
    time_shift = tf.random.uniform([], minval=-5, maxval=6, dtype=tf.int32)
    feature = tf.roll(feature, shift=time_shift, axis=0)
    feature += tf.random.normal(tf.shape(feature), stddev=0.035)

    if tf.random.uniform([]) < 0.35:
        start = tf.random.uniform([], 0, TIME_FRAMES - 8, dtype=tf.int32)
        mask = tf.concat(
            [
                tf.ones((start, MEL_BINS, 1)),
                tf.zeros((8, MEL_BINS, 1)),
                tf.ones((TIME_FRAMES - start - 8, MEL_BINS, 1)),
            ],
            axis=0,
        )
        feature *= mask
    return feature, label, weight


def make_dataset(
    data: dict[str, np.ndarray],
    batch_size: int,
    training: bool,
    sample_weights: np.ndarray | None = None,
    targets: np.ndarray | None = None,
) -> tf.data.Dataset:
    labels = data["y"].astype(np.float32) if targets is None else targets.astype(np.float32)
    if len(labels) != len(data["y"]):
        raise ValueError("targets must have one value per training window")
    if sample_weights is not None:
        dataset = tf.data.Dataset.from_tensor_slices((data["x"], labels, sample_weights))
    else:
        dataset = tf.data.Dataset.from_tensor_slices((data["x"], labels))
    if training:
        if sample_weights is None:
            raise ValueError("Training dataset requires sample weights")
        dataset = dataset.shuffle(min(len(data["y"]), 12_000), seed=SEED, reshuffle_each_iteration=True)
        dataset = dataset.map(augment_feature, num_parallel_calls=tf.data.AUTOTUNE)
    return dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)


def source_balanced_weights(data: dict[str, np.ndarray]) -> tuple[np.ndarray, dict[str, object]]:
    file_sources = data["file_sources"]
    file_categories = data["file_categories"]
    window_sources = file_sources[data["file_ids"]]
    window_categories = file_categories[data["file_ids"]]
    labels = data["y"].astype(np.int32)

    # Each label receives half of the total influence. Within a label, source
    # priorities are normalized over the sources actually present in a split.
    # The single new infant recording is intentionally capped at 5% so the
    # model cannot memorize that recording environment.
    source_priorities = {
        (1, "donateacry"): 0.30,
        (1, "esc50"): 0.15,
        (1, "infant_cry_mit"): 0.05,
        (1, "tut_rare_2017"): 0.15,
        (0, "esc50"): 0.45,
        (0, "speech_commands_mini"): 0.05,
        (0, "tut_rare_2017"): 0.15,
    }
    present_sources = {
        label: sorted(set(window_sources[labels == label].tolist())) for label in (0, 1)
    }
    target_mass: dict[tuple[int, str], float] = {}
    for label, sources in present_sources.items():
        priorities = {
            source: source_priorities.get((label, source), 0.05) for source in sources
        }
        total = sum(priorities.values())
        for source, priority in priorities.items():
            target_mass[(label, source)] = 0.50 * priority / total

    weights = np.zeros(len(labels), dtype=np.float32)
    summary: dict[str, object] = {}
    for (label, source), mass in target_mass.items():
        mask = (labels == label) & (window_sources == source)
        count = int(np.sum(mask))
        if count == 0:
            raise RuntimeError(f"No training windows for label={label}, source={source}")
        emphasis = np.ones(count, dtype=np.float32)
        if label == 0 and source == "esc50":
            categories = window_categories[mask]
            emphasis[np.isin(categories, ["cat", "dog", "laughing"])] = 2.0
            emphasis[np.isin(categories, ["coughing", "vacuum_cleaner"])] = 1.5
        weights[mask] = mass * emphasis / np.sum(emphasis)
        summary[f"{LABELS[label]}:{source}"] = {
            "windows": count,
            "target_mass": mass,
            "hard_negative_emphasis": bool(label == 0 and source == "esc50"),
        }
    weights *= len(weights) / np.sum(weights)
    summary["min_weight"] = float(np.min(weights[weights > 0]))
    summary["max_weight"] = float(np.max(weights))
    return weights, summary


def distilled_targets(
    data: dict[str, np.ndarray],
    teacher_probabilities: np.ndarray,
    new_source: str,
    old_label_weight: float,
    hard_categories: tuple[str, ...] = (),
) -> np.ndarray:
    if not 0.0 <= old_label_weight <= 1.0:
        raise ValueError("old_label_weight must be in [0, 1]")
    teacher_probabilities = np.asarray(teacher_probabilities, dtype=np.float32).reshape(-1)
    if len(teacher_probabilities) != len(data["y"]):
        raise ValueError("teacher probabilities must match the number of windows")
    hard_labels = data["y"].astype(np.float32)
    window_sources = data["file_sources"][data["file_ids"]]
    window_categories = (
        data["file_categories"][data["file_ids"]]
        if "file_categories" in data
        else np.full(len(hard_labels), "", dtype="U1")
    )
    targets = old_label_weight * hard_labels + (1.0 - old_label_weight) * teacher_probabilities
    hard_mask = (window_sources == new_source) | np.isin(window_categories, hard_categories)
    targets[hard_mask] = hard_labels[hard_mask]
    return np.clip(targets, 0.0, 1.0).astype(np.float32)


def build_model() -> tf.keras.Model:
    inputs = tf.keras.Input(shape=(TIME_FRAMES, MEL_BINS, 1), name="mfe")
    x = tf.keras.layers.Conv2D(16, 5, strides=2, padding="same", use_bias=False)(inputs)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.ReLU()(x)
    x = tf.keras.layers.DepthwiseConv2D(3, padding="same", use_bias=False)(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.ReLU()(x)
    x = tf.keras.layers.MaxPooling2D(2)(x)
    x = tf.keras.layers.SeparableConv2D(32, 3, padding="same", use_bias=False)(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.ReLU()(x)
    x = tf.keras.layers.MaxPooling2D(2)(x)
    x = tf.keras.layers.SeparableConv2D(64, 3, padding="same", use_bias=False)(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.ReLU()(x)
    x = tf.keras.layers.SeparableConv2D(96, 3, padding="same", use_bias=False)(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.ReLU()(x)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.25)(x)
    x = tf.keras.layers.Dense(48, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.20)(x)
    outputs = tf.keras.layers.Dense(1, activation="sigmoid", name="cry_probability")(x)
    return tf.keras.Model(inputs, outputs, name="baby_cry_mfe_cnn")


def confusion(y_true: np.ndarray, probabilities: np.ndarray, threshold: float) -> dict[str, float | int]:
    y_true = y_true.astype(np.int32)
    predicted = (probabilities >= threshold).astype(np.int32)
    tp = int(np.sum((predicted == 1) & (y_true == 1)))
    tn = int(np.sum((predicted == 0) & (y_true == 0)))
    fp = int(np.sum((predicted == 1) & (y_true == 0)))
    fn = int(np.sum((predicted == 0) & (y_true == 1)))
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    specificity = tn / max(tn + fp, 1)
    accuracy = (tp + tn) / max(tp + tn + fp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1.0e-12)
    return {
        "threshold": float(threshold),
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "f1": f1,
    }


def select_threshold(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    min_recall: float = 0.92,
) -> tuple[float, dict[str, float | int]]:
    candidates = [confusion(y_true, probabilities, threshold) for threshold in np.arange(0.10, 0.91, 0.01)]
    viable = [metric for metric in candidates if float(metric["recall"]) >= min_recall]
    if not viable:
        best_recall = max(float(metric["recall"]) for metric in candidates)
        raise RuntimeError(
            f"No threshold satisfies recall constraint {min_recall:.4f}; best recall={best_recall:.4f}"
        )
    best = max(
        viable,
        key=lambda metric: (
            float(metric["specificity"]),
            float(metric["f1"]),
            float(metric["precision"]),
            float(metric["threshold"]),
        ),
    )
    return float(best["threshold"]), best


def file_level_probabilities(data: dict[str, np.ndarray], probabilities: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    true_labels: list[int] = []
    file_scores: list[float] = []
    for file_id in range(len(data["file_paths"])):
        indexes = np.flatnonzero(data["file_ids"] == file_id)
        scores = np.sort(probabilities[indexes])
        top_count = min(3, len(scores))
        file_scores.append(float(np.mean(scores[-top_count:])))
        true_labels.append(int(data["y"][indexes[0]]))
    return np.asarray(true_labels), np.asarray(file_scores)


def export_tflite(model: tf.keras.Model, train_x: np.ndarray) -> dict[str, object]:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    float_converter = tf.lite.TFLiteConverter.from_keras_model(model)
    float_model = float_converter.convert()
    float_path = MODEL_DIR / "baby_cry_mfe_float32.tflite"
    float_path.write_bytes(float_model)

    rng = np.random.default_rng(SEED)
    representative_indexes = rng.choice(len(train_x), size=min(300, len(train_x)), replace=False)

    def representative_dataset():
        for index in representative_indexes:
            yield [train_x[index : index + 1].astype(np.float32)]

    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = representative_dataset
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8
    int8_model = converter.convert()
    int8_path = MODEL_DIR / "baby_cry_mfe_int8.tflite"
    int8_path.write_bytes(int8_model)

    (MODEL_DIR / "labels.txt").write_text("non_cry\ncry\n", encoding="utf-8")
    feature_config = {
        "sample_rate_hz": SAMPLE_RATE,
        "window_samples": WINDOW_SAMPLES,
        "window_ms": 1000,
        "inference_hop_ms": 500,
        "stft_frame_length": STFT_FRAME_LENGTH,
        "stft_frame_step": STFT_FRAME_STEP,
        "fft_length": FFT_LENGTH,
        "mel_bins": MEL_BINS,
        "lower_hz": LOWER_HZ,
        "upper_hz": UPPER_HZ,
        "feature_shape": [TIME_FRAMES, MEL_BINS, 1],
        "normalization": "per-window log-mel mean/std",
    }
    (MODEL_DIR / "feature_config.json").write_text(
        json.dumps(feature_config, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    interpreter = tf.lite.Interpreter(model_content=int8_model)
    interpreter.allocate_tensors()
    input_detail = interpreter.get_input_details()[0]
    output_detail = interpreter.get_output_details()[0]
    return {
        "float32_model": str(float_path.relative_to(ROOT)),
        "float32_bytes": len(float_model),
        "int8_model": str(int8_path.relative_to(ROOT)),
        "int8_bytes": len(int8_model),
        "int8_input": {
            "shape": input_detail["shape"].tolist(),
            "dtype": str(input_detail["dtype"]),
            "scale": float(input_detail["quantization"][0]),
            "zero_point": int(input_detail["quantization"][1]),
        },
        "int8_output": {
            "shape": output_detail["shape"].tolist(),
            "dtype": str(output_detail["dtype"]),
            "scale": float(output_detail["quantization"][0]),
            "zero_point": int(output_detail["quantization"][1]),
        },
    }


def write_report(
    history: tf.keras.callbacks.History,
    model: tf.keras.Model,
    threshold: float,
    validation_metrics: dict[str, float | int],
    test_window_metrics: dict[str, float | int],
    test_file_metrics: dict[str, float | int],
    export_info: dict[str, object],
    window_counts: dict[str, dict[str, int]],
    run_config: dict[str, object],
) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    history_path = OUTPUT_DIR / "training_history.csv"
    keys = list(history.history.keys())
    with history_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["epoch", *keys])
        for epoch in range(len(history.history[keys[0]])):
            writer.writerow([epoch + 1, *[history.history[key][epoch] for key in keys]])

    result = {
        "seed": SEED,
        "tensorflow_version": tf.__version__,
        "parameters": model.count_params(),
        "epochs_completed": len(history.history["loss"]),
        "selected_threshold": threshold,
        "window_counts": window_counts,
        "validation_window_metrics": validation_metrics,
        "test_window_metrics": test_window_metrics,
        "test_file_metrics": test_file_metrics,
        "export": export_info,
        "run_config": run_config,
    }
    (OUTPUT_DIR / "metrics.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    report = f"""# 婴儿哭声模型训练报告

## 结果摘要

- TensorFlow：{tf.__version__}
- 随机种子：{SEED}
- 损失函数：{run_config['loss']}
- 模型参数量：{model.count_params():,}
- 完成轮数：{len(history.history['loss'])}
- 验证集召回率约束：≥ {float(run_config['min_recall']):.2%}
- 验证集选择阈值：{threshold:.2f}
- int8 模型大小：{int(export_info['int8_bytes']) / 1024:.1f} KB
- 新增训练干扰：按说话人隔离的 Speech Commands 语音
- 难负样本强化：猫叫、狗叫、笑声、咳嗽和吸尘器声

## 原独立测试集：窗口级

- Accuracy：{float(test_window_metrics['accuracy']):.4f}
- Precision：{float(test_window_metrics['precision']):.4f}
- Recall：{float(test_window_metrics['recall']):.4f}
- Specificity：{float(test_window_metrics['specificity']):.4f}
- F1：{float(test_window_metrics['f1']):.4f}
- TP/TN/FP/FN：{test_window_metrics['tp']}/{test_window_metrics['tn']}/{test_window_metrics['fp']}/{test_window_metrics['fn']}

## 原独立测试集：文件级

- Accuracy：{float(test_file_metrics['accuracy']):.4f}
- Precision：{float(test_file_metrics['precision']):.4f}
- Recall：{float(test_file_metrics['recall']):.4f}
- Specificity：{float(test_file_metrics['specificity']):.4f}
- F1：{float(test_file_metrics['f1']):.4f}

## 说明

阈值只在验证集上选择；冻结外测与新来源外测均不参与调参。
"""
    (OUTPUT_DIR / "training_report.md").write_text(report, encoding="utf-8")


def main() -> None:
    global MANIFEST, PREPARED_DIR, FEATURE_DIR, MODEL_DIR, OUTPUT_DIR, SEED
    parser = argparse.ArgumentParser(description="Train a compact infant-cry MFE CNN.")
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--rebuild-features", action="store_true")
    parser.add_argument("--initial-model", type=Path)
    parser.add_argument("--learning-rate", type=float, default=1.0e-3)
    parser.add_argument("--freeze-batchnorm", action="store_true")
    parser.add_argument("--train-head-only", action="store_true")
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--prepared-dir", type=Path, default=PREPARED_DIR)
    parser.add_argument("--feature-dir", type=Path, default=FEATURE_DIR)
    parser.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--min-recall", type=float, default=0.92)
    parser.add_argument("--loss", choices=("bce", "focal"), default="bce")
    parser.add_argument("--focal-gamma", type=float, default=1.5)
    parser.add_argument("--teacher-model", type=Path)
    parser.add_argument("--old-label-weight", type=float, default=0.2)
    parser.add_argument("--new-source", default="tut_rare_2017")
    parser.add_argument("--hard-categories", nargs="*", default=[])
    args = parser.parse_args()

    MANIFEST = resolve_project_path(args.manifest)
    PREPARED_DIR = resolve_project_path(args.prepared_dir)
    FEATURE_DIR = resolve_project_path(args.feature_dir)
    MODEL_DIR = resolve_project_path(args.model_dir)
    OUTPUT_DIR = resolve_project_path(args.output_dir)
    SEED = args.seed
    if not 0.0 < args.min_recall <= 1.0:
        raise ValueError("--min-recall must be in (0, 1]")

    set_reproducible_seed()
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    rows = read_manifest()
    data = {
        split: build_feature_cache(split, rows, args.rebuild_features)
        for split in ("train", "validation", "test")
    }
    window_counts = {
        split: {
            "cry": int(np.sum(values["y"] == 1)),
            "non_cry": int(np.sum(values["y"] == 0)),
        }
        for split, values in data.items()
    }
    print("Window counts:", window_counts)

    if args.initial_model:
        model = tf.keras.models.load_model(resolve_project_path(args.initial_model))
    else:
        model = build_model()
    if args.train_head_only:
        for layer in model.layers:
            layer.trainable = isinstance(layer, tf.keras.layers.Dense)
    if args.freeze_batchnorm:
        for layer in model.layers:
            if isinstance(layer, tf.keras.layers.BatchNormalization):
                layer.trainable = False
    loss = (
        tf.keras.losses.BinaryCrossentropy(label_smoothing=0.02)
        if args.loss == "bce"
        else tf.keras.losses.BinaryFocalCrossentropy(
            gamma=args.focal_gamma,
            apply_class_balancing=False,
            label_smoothing=0.01,
        )
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=args.learning_rate),
        loss=loss,
        metrics=[
            tf.keras.metrics.BinaryAccuracy(name="accuracy"),
            tf.keras.metrics.AUC(name="auc"),
            tf.keras.metrics.Precision(name="precision"),
            tf.keras.metrics.Recall(name="recall"),
        ],
        weighted_metrics=[tf.keras.metrics.AUC(name="source_balanced_auc")],
    )
    model.summary()

    training_weights, weight_summary = source_balanced_weights(data["train"])
    validation_weights, validation_weight_summary = source_balanced_weights(data["validation"])
    training_targets = None
    teacher_path = resolve_project_path(args.teacher_model) if args.teacher_model else None
    if teacher_path:
        teacher_model = tf.keras.models.load_model(teacher_path)
        teacher_probabilities = teacher_model.predict(
            data["train"]["x"], batch_size=256, verbose=0
        ).reshape(-1)
        training_targets = distilled_targets(
            data["train"],
            teacher_probabilities,
            new_source=args.new_source,
            old_label_weight=args.old_label_weight,
            hard_categories=tuple(args.hard_categories),
        )
        del teacher_model, teacher_probabilities
    print("Source-balanced training weights:", json.dumps(weight_summary, indent=2))
    print("Source-balanced validation weights:", json.dumps(validation_weight_summary, indent=2))

    checkpoint = MODEL_DIR / "baby_cry_mfe_best.keras"
    initial_monitor_value = None
    if args.initial_model:
        initial_metrics = model.evaluate(
            make_dataset(
                data["validation"],
                args.batch_size,
                training=False,
                sample_weights=validation_weights,
            ),
            verbose=0,
            return_dict=True,
        )
        initial_monitor_value = float(initial_metrics["source_balanced_auc"])
        model.save(checkpoint)
        print("Initial model validation metrics:", json.dumps(initial_metrics, indent=2))
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            checkpoint,
            monitor="val_source_balanced_auc",
            mode="max",
            save_best_only=True,
            initial_value_threshold=initial_monitor_value,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_source_balanced_auc", mode="max", patience=8, restore_best_weights=True
        ),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1.0e-5),
        tf.keras.callbacks.CSVLogger(OUTPUT_DIR / "fit_log.csv"),
    ]
    history = model.fit(
        make_dataset(
            data["train"],
            args.batch_size,
            training=True,
            sample_weights=training_weights,
            targets=training_targets,
        ),
        validation_data=make_dataset(
            data["validation"], args.batch_size, training=False, sample_weights=validation_weights
        ),
        epochs=args.epochs,
        callbacks=callbacks,
        verbose=2,
    )

    model = tf.keras.models.load_model(checkpoint)
    validation_probabilities = model.predict(data["validation"]["x"], batch_size=256, verbose=0).reshape(-1)
    threshold, validation_metrics = select_threshold(
        data["validation"]["y"], validation_probabilities, min_recall=args.min_recall
    )

    test_probabilities = model.predict(data["test"]["x"], batch_size=256, verbose=0).reshape(-1)
    test_window_metrics = confusion(data["test"]["y"], test_probabilities, threshold)
    file_y, file_probabilities = file_level_probabilities(data["test"], test_probabilities)
    test_file_metrics = confusion(file_y, file_probabilities, threshold)

    export_info = export_tflite(model, data["train"]["x"])
    run_config = {
        "manifest": str(MANIFEST.relative_to(ROOT)),
        "manifest_sha256": file_sha256(MANIFEST),
        "prepared_dir": str(PREPARED_DIR.relative_to(ROOT)),
        "feature_dir": str(FEATURE_DIR.relative_to(ROOT)),
        "model_dir": str(MODEL_DIR.relative_to(ROOT)),
        "output_dir": str(OUTPUT_DIR.relative_to(ROOT)),
        "seed": SEED,
        "loss": args.loss,
        "focal_gamma": args.focal_gamma if args.loss == "focal" else None,
        "min_recall": args.min_recall,
        "learning_rate": args.learning_rate,
        "batch_size": args.batch_size,
        "requested_epochs": args.epochs,
        "teacher_model": str(teacher_path.relative_to(ROOT)) if teacher_path else None,
        "teacher_model_sha256": file_sha256(teacher_path) if teacher_path else None,
        "old_label_weight": args.old_label_weight if teacher_path else None,
        "new_source": args.new_source if teacher_path else None,
        "hard_categories": args.hard_categories if teacher_path else None,
    }
    (OUTPUT_DIR / "run_config.json").write_text(
        json.dumps(run_config, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    write_report(
        history,
        model,
        threshold,
        validation_metrics,
        test_window_metrics,
        test_file_metrics,
        export_info,
        window_counts,
        run_config,
    )

    print("Validation metrics:", json.dumps(validation_metrics, indent=2))
    print("Test window metrics:", json.dumps(test_window_metrics, indent=2))
    print("Test file metrics:", json.dumps(test_file_metrics, indent=2))
    print("Export:", json.dumps(export_info, indent=2))


if __name__ == "__main__":
    main()
