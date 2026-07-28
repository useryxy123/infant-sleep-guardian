from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import tensorflow as tf

from train_model import (
    FEATURE_DIR,
    MEL_BINS,
    MODEL_DIR,
    OUTPUT_DIR,
    SEED,
    TIME_FRAMES,
    augment_feature,
    set_reproducible_seed,
)
from validate_tflite import run_interpreter


def load_split(split: str) -> dict[str, np.ndarray]:
    with np.load(FEATURE_DIR / f"{split}.npz", allow_pickle=False) as cached:
        return {name: cached[name] for name in cached.files}


def speech_labels(data: dict[str, np.ndarray]) -> np.ndarray:
    window_sources = data["file_sources"][data["file_ids"]]
    return (window_sources == "speech_commands_mini").astype(np.float32)


def balanced_weights(data: dict[str, np.ndarray]) -> np.ndarray:
    sources = data["file_sources"][data["file_ids"]]
    cry = data["y"] == 1
    speech = sources == "speech_commands_mini"
    environment = (~speech) & (~cry)
    masks = {
        "speech": (speech, 0.50),
        "cry": (cry, 0.35),
        "environment": (environment, 0.15),
    }
    result = np.zeros(len(sources), dtype=np.float32)
    for name, (mask, mass) in masks.items():
        count = int(np.sum(mask))
        if count == 0:
            raise RuntimeError(f"Missing speech-veto stratum: {name}")
        result[mask] = mass / count
    result *= len(result) / np.sum(result)
    return result


def make_dataset(data: dict[str, np.ndarray], batch_size: int, training: bool) -> tf.data.Dataset:
    labels = speech_labels(data)
    weights = balanced_weights(data)
    dataset = tf.data.Dataset.from_tensor_slices((data["x"], labels, weights))
    if training:
        dataset = dataset.shuffle(min(len(labels), 12_000), seed=SEED, reshuffle_each_iteration=True)
        dataset = dataset.map(augment_feature, num_parallel_calls=tf.data.AUTOTUNE)
    return dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)


def build_model() -> tf.keras.Model:
    inputs = tf.keras.Input(shape=(TIME_FRAMES, MEL_BINS, 1), name="mfe")
    x = tf.keras.layers.Conv2D(8, 5, strides=2, padding="same", use_bias=False)(inputs)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.ReLU()(x)
    x = tf.keras.layers.DepthwiseConv2D(3, padding="same", use_bias=False)(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.ReLU()(x)
    x = tf.keras.layers.MaxPooling2D(2)(x)
    x = tf.keras.layers.SeparableConv2D(16, 3, strides=2, padding="same", use_bias=False)(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.ReLU()(x)
    x = tf.keras.layers.SeparableConv2D(32, 3, strides=2, padding="same", use_bias=False)(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.ReLU()(x)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.20)(x)
    x = tf.keras.layers.Dense(16, activation="relu")(x)
    outputs = tf.keras.layers.Dense(1, activation="sigmoid", name="speech_probability")(x)
    return tf.keras.Model(inputs, outputs, name="speech_veto_mfe_cnn")


def export_int8(model: tf.keras.Model, train_x: np.ndarray) -> Path:
    rng = np.random.default_rng(SEED + 1)
    indexes = rng.choice(len(train_x), min(300, len(train_x)), replace=False)

    def representative_dataset():
        for index in indexes:
            yield [train_x[index : index + 1].astype(np.float32)]

    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = representative_dataset
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8
    path = MODEL_DIR / "speech_veto_int8.tflite"
    path.write_bytes(converter.convert())
    return path


def select_threshold(
    validation: dict[str, np.ndarray], probabilities: np.ndarray
) -> tuple[float, dict[str, float]]:
    labels = speech_labels(validation).astype(bool)
    cry = validation["y"] == 1
    candidates = []
    for threshold in np.arange(0.30, 0.991, 0.005):
        predicted = probabilities >= threshold
        speech_recall = float(np.mean(predicted[labels]))
        cry_veto_rate = float(np.mean(predicted[cry]))
        candidates.append((float(threshold), speech_recall, cry_veto_rate))
    # A veto is allowed only when it suppresses no cry window in validation.
    # This is deliberately more conservative than maximizing speech recall.
    viable = [item for item in candidates if item[2] == 0.0]
    best = max(viable or candidates, key=lambda item: (item[1], -item[2], item[0]))
    return best[0], {"speech_recall": best[1], "cry_window_veto_rate": best[2]}


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a conservative adult-speech veto model.")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    set_reproducible_seed()
    train = load_split("train")
    validation = load_split("validation")
    model = build_model()
    model.compile(
        optimizer=tf.keras.optimizers.Adam(8.0e-4),
        loss=tf.keras.losses.BinaryCrossentropy(label_smoothing=0.01),
        metrics=[tf.keras.metrics.AUC(name="auc"), tf.keras.metrics.Recall(name="recall")],
        weighted_metrics=[tf.keras.metrics.AUC(name="balanced_auc")],
    )
    checkpoint = MODEL_DIR / "speech_veto_best.keras"
    history = model.fit(
        make_dataset(train, args.batch_size, True),
        validation_data=make_dataset(validation, args.batch_size, False),
        epochs=args.epochs,
        callbacks=[
            tf.keras.callbacks.ModelCheckpoint(
                checkpoint, monitor="val_balanced_auc", mode="max", save_best_only=True
            ),
            tf.keras.callbacks.EarlyStopping(
                monitor="val_balanced_auc", mode="max", patience=6, restore_best_weights=True
            ),
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss", factor=0.5, patience=2, min_lr=1.0e-5
            ),
        ],
        verbose=2,
    )
    model = tf.keras.models.load_model(checkpoint)
    int8_path = export_int8(model, train["x"])
    probabilities = run_interpreter(int8_path, validation["x"])
    threshold, threshold_metrics = select_threshold(validation, probabilities)

    interpreter = tf.lite.Interpreter(model_content=int8_path.read_bytes())
    interpreter.allocate_tensors()
    output = interpreter.get_output_details()[0]
    scale, zero = output["quantization"]
    config = {
        "speech_probability_threshold": threshold,
        "threshold_selected_on": "validation speakers; zero cry-window veto constraint",
        "quantized_output_threshold": int(round(threshold / scale + zero)),
        "validation": threshold_metrics,
        "parameters": model.count_params(),
        "epochs_completed": len(history.history["loss"]),
        "model_bytes": int8_path.stat().st_size,
        "model_sha256": hashlib.sha256(int8_path.read_bytes()).hexdigest(),
    }
    (MODEL_DIR / "speech_veto_config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (OUTPUT_DIR / "speech_veto_metrics.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(config, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
