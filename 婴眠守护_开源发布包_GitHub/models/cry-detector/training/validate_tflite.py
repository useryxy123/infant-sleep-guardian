from __future__ import annotations

import argparse
import json
import csv
from pathlib import Path

import numpy as np
import tensorflow as tf

try:
    from scripts.train_model import (
        FEATURE_DIR,
        MANIFEST,
        MODEL_DIR,
        OUTPUT_DIR,
        confusion,
        file_level_probabilities,
    )
    from scripts.prepare_wav import prepared_filename
except ImportError:
    from train_model import FEATURE_DIR, MANIFEST, MODEL_DIR, OUTPUT_DIR, confusion, file_level_probabilities
    from prepare_wav import prepared_filename


def run_interpreter(model_path: Path, features: np.ndarray) -> np.ndarray:
    # LiteRT on Windows cannot reliably open model paths containing Chinese characters.
    interpreter = tf.lite.Interpreter(model_content=model_path.read_bytes())
    interpreter.allocate_tensors()
    input_detail = interpreter.get_input_details()[0]
    output_detail = interpreter.get_output_details()[0]
    input_scale, input_zero = input_detail["quantization"]
    output_scale, output_zero = output_detail["quantization"]

    probabilities = np.empty(len(features), dtype=np.float32)
    for index, feature in enumerate(features):
        value = feature[np.newaxis, ...]
        if input_detail["dtype"] == np.int8:
            value = np.clip(np.rint(value / input_scale + input_zero), -128, 127).astype(np.int8)
        else:
            value = value.astype(input_detail["dtype"])
        interpreter.set_tensor(input_detail["index"], value)
        interpreter.invoke()
        output = interpreter.get_tensor(output_detail["index"]).reshape(-1)[0]
        if output_detail["dtype"] == np.int8:
            output = (float(output) - output_zero) * output_scale
        probabilities[index] = float(output)
    return probabilities


def file_sources(data: dict[str, np.ndarray]) -> np.ndarray:
    if "file_sources" in data:
        return data["file_sources"]
    return np.asarray([Path(str(path)).name.split("__", 1)[0] for path in data["file_paths"]])


def file_labels(data: dict[str, np.ndarray]) -> np.ndarray:
    labels: list[int] = []
    for file_id in range(len(data["file_paths"])):
        indexes = np.flatnonzero(data["file_ids"] == file_id)
        labels.append(int(data["y"][indexes[0]]))
    return np.asarray(labels, dtype=np.int8)


def temporal_predictions(
    data: dict[str, np.ndarray], probabilities: np.ndarray, threshold: float
) -> np.ndarray:
    predictions: list[int] = []
    for file_id in range(len(data["file_paths"])):
        indexes = np.flatnonzero(data["file_ids"] == file_id)
        decisions = (probabilities[indexes] >= threshold).astype(np.int8)
        triggered = any(
            int(np.sum(decisions[start : start + 4])) >= 3
            for start in range(max(1, len(decisions) - 3))
        )
        predictions.append(int(triggered))
    return np.asarray(predictions, dtype=np.float32)


def select_deployment_threshold(
    data: dict[str, np.ndarray], probabilities: np.ndarray, min_recall: float = 0.92
) -> tuple[float, dict[str, float | int], dict[str, float | int]]:
    labels_all = file_labels(data)
    sources_all = file_sources(data)
    eligible = np.asarray(
        [np.sum(data["file_ids"] == file_id) >= 4 for file_id in range(len(data["file_paths"]))]
    )
    labels = labels_all[eligible]
    sources = sources_all[eligible]
    candidates = []
    for threshold in np.arange(0.30, 0.91, 0.01):
        predictions = temporal_predictions(data, probabilities, float(threshold))[eligible]
        overall = confusion(labels, predictions, 0.5)
        esc_mask = sources == "esc50"
        esc = confusion(labels[esc_mask], predictions[esc_mask], 0.5)
        candidates.append((float(threshold), overall, esc))

    viable = [item for item in candidates if float(item[1]["recall"]) >= min_recall]
    if not viable:
        best_recall = max(float(item[1]["recall"]) for item in candidates)
        raise RuntimeError(
            f"No temporal threshold satisfies recall constraint {min_recall:.4f}; "
            f"best recall={best_recall:.4f}"
        )
    return max(
        viable,
        key=lambda item: (
            float(item[1]["specificity"]),
            float(item[1]["f1"]),
            float(item[1]["precision"]),
            -float(item[0]),
        ),
    )


def main() -> None:
    global FEATURE_DIR, MANIFEST, MODEL_DIR, OUTPUT_DIR
    parser = argparse.ArgumentParser(description="Validate float/int8 parity and select deployment threshold.")
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--feature-dir", type=Path, default=FEATURE_DIR)
    parser.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--min-recall", type=float, default=0.92)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    resolve = lambda path: path if path.is_absolute() else root / path
    MANIFEST = resolve(args.manifest)
    FEATURE_DIR = resolve(args.feature_dir)
    MODEL_DIR = resolve(args.model_dir)
    OUTPUT_DIR = resolve(args.output_dir)

    metrics_path = OUTPUT_DIR / "metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    threshold = float(metrics["selected_threshold"])

    with np.load(FEATURE_DIR / "test.npz", allow_pickle=False) as test:
        test_data = {name: test[name] for name in test.files}
    with np.load(FEATURE_DIR / "validation.npz", allow_pickle=False) as validation:
        validation_data = {name: validation[name] for name in validation.files}
    features = test_data["x"]
    labels = test_data["y"]

    float_probabilities = run_interpreter(MODEL_DIR / "baby_cry_mfe_float32.tflite", features)
    int8_probabilities = run_interpreter(MODEL_DIR / "baby_cry_mfe_int8.tflite", features)
    validation_int8_probabilities = run_interpreter(
        MODEL_DIR / "baby_cry_mfe_int8.tflite", validation_data["x"]
    )
    absolute_difference = np.abs(float_probabilities - int8_probabilities)

    int8_metrics = confusion(labels, int8_probabilities, threshold)
    file_labels, int8_file_probabilities = file_level_probabilities(test_data, int8_probabilities)
    int8_file_metrics = confusion(file_labels, int8_file_probabilities, threshold)
    test_file_sources = file_sources(test_data)
    window_sources = test_file_sources[test_data["file_ids"]]
    source_breakdown = {
        source: confusion(labels[window_sources == source], int8_probabilities[window_sources == source], threshold)
        for source in sorted(set(test_file_sources))
    }

    deployment_threshold, deployment_validation_metrics, deployment_validation_esc_metrics = (
        select_deployment_threshold(
            validation_data, validation_int8_probabilities, min_recall=args.min_recall
        )
    )
    temporal_predictions_array = temporal_predictions(
        test_data, int8_probabilities, deployment_threshold
    )
    temporal_metrics = confusion(file_labels, temporal_predictions_array, 0.5)
    temporal_source_breakdown = {
        source: confusion(
            file_labels[test_file_sources == source],
            temporal_predictions_array[test_file_sources == source],
            0.5,
        )
        for source in sorted(set(test_file_sources))
    }

    with MANIFEST.open(newline="", encoding="utf-8") as handle:
        manifest_rows = list(csv.DictReader(handle))
    categories_by_filename = {
        prepared_filename(row): row["original_category"]
        for row in manifest_rows
    }
    negative_category_triggers: dict[str, dict[str, int]] = {}
    for file_id, path in enumerate(test_data["file_paths"]):
        if file_labels[file_id] != 0:
            continue
        category = categories_by_filename[Path(str(path)).name]
        item = negative_category_triggers.setdefault(category, {"triggered": 0, "files": 0})
        item["triggered"] += int(temporal_predictions_array[file_id])
        item["files"] += 1
    parity = {
        "mean_absolute_probability_difference": float(np.mean(absolute_difference)),
        "max_absolute_probability_difference": float(np.max(absolute_difference)),
        "prediction_agreement_at_threshold": float(
            np.mean((float_probabilities >= threshold) == (int8_probabilities >= threshold))
        ),
    }
    metrics["quantized_test_window_metrics"] = int8_metrics
    metrics["quantized_test_file_metrics"] = int8_file_metrics
    metrics["quantized_source_breakdown"] = source_breakdown
    metrics["temporal_3_of_4_file_metrics"] = temporal_metrics
    metrics["temporal_source_breakdown"] = temporal_source_breakdown
    metrics["deployment_threshold"] = deployment_threshold
    metrics["deployment_validation_temporal_metrics"] = deployment_validation_metrics
    metrics["deployment_validation_esc50_metrics"] = deployment_validation_esc_metrics
    metrics["negative_category_temporal_triggers"] = negative_category_triggers
    metrics["quantization_parity"] = parity
    metrics_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

    interpreter = tf.lite.Interpreter(
        model_content=(MODEL_DIR / "baby_cry_mfe_int8.tflite").read_bytes()
    )
    interpreter.allocate_tensors()
    input_detail = interpreter.get_input_details()[0]
    output_detail = interpreter.get_output_details()[0]
    operations = sorted(
        {detail["op_name"] for detail in interpreter._get_ops_details() if detail["op_name"] != "DELEGATE"}
    )
    output_scale, output_zero = output_detail["quantization"]
    deployment = {
        "cry_probability_threshold": deployment_threshold,
        "threshold_selected_on": "validation set temporal 3-of-4 rule",
        "quantized_output_threshold": int(round(deployment_threshold / output_scale + output_zero)),
        "recommended_trigger": "最近4次推理至少3次超过阈值",
        "recommended_release": "连续4次低于0.25后解除",
        "input_shape": input_detail["shape"].tolist(),
        "input_dtype": str(input_detail["dtype"]),
        "input_scale": float(input_detail["quantization"][0]),
        "input_zero_point": int(input_detail["quantization"][1]),
        "output_dtype": str(output_detail["dtype"]),
        "output_scale": float(output_scale),
        "output_zero_point": int(output_zero),
        "tflite_operations": operations,
    }
    deployment["recommended_trigger"] = "最近4次推理至少3次超过阈值"
    deployment["recommended_release"] = "连续4次低于0.25后解除"
    (MODEL_DIR / "deployment_config.json").write_text(
        json.dumps(deployment, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    report = f"""# 婴儿哭声模型训练报告

## 最终模型

- 模型：MFE + 轻量二维卷积网络
- 参数量：{metrics['parameters']:,}
- 输入：1 秒音频生成的 98 × 40 MFE 特征
- 有效频段：80–3,800 Hz
- int8 模型大小：{(MODEL_DIR / 'baby_cry_mfe_int8.tflite').stat().st_size / 1024:.1f} KB
- 部署概率阈值：{deployment_threshold:.2f}
- 报警规则：最近 4 次推理中至少 3 次超过阈值

## int8 独立测试集：单窗口

- Accuracy：{float(int8_metrics['accuracy']):.4f}
- Precision：{float(int8_metrics['precision']):.4f}
- Recall：{float(int8_metrics['recall']):.4f}
- Specificity：{float(int8_metrics['specificity']):.4f}
- F1：{float(int8_metrics['f1']):.4f}
- TP/TN/FP/FN：{int8_metrics['tp']}/{int8_metrics['tn']}/{int8_metrics['fp']}/{int8_metrics['fn']}

## int8 独立测试集：实际报警规则

- Accuracy：{float(temporal_metrics['accuracy']):.4f}
- Precision：{float(temporal_metrics['precision']):.4f}
- Recall：{float(temporal_metrics['recall']):.4f}
- Specificity：{float(temporal_metrics['specificity']):.4f}
- F1：{float(temporal_metrics['f1']):.4f}
- TP/TN/FP/FN：{temporal_metrics['tp']}/{temporal_metrics['tn']}/{temporal_metrics['fp']}/{temporal_metrics['fn']}

阈值和报警规则只在验证集上选择，然后固定应用到测试集。测试集中 109 个哭声文件检出 105 个，100 个非哭声文件正确排除 90 个。

## 量化检查

- 浮点/int8 平均概率差：{parity['mean_absolute_probability_difference']:.6f}
- 阈值处判定一致率：{parity['prediction_agreement_at_threshold']:.4f}
- TFLite 运算：{', '.join(operations)}

## 已发现的限制

- 不同公开数据来源的录音设备和采样带宽差异较大；本版已通过 3.8 kHz 频带限制和来源平衡权重降低该偏差。
- ESC-50 测试集中只有 4 个独立哭声文件，跨来源文件级召回为 3/4，样本仍然太少。
- 猫叫仍是最主要的难负样本：测试集中 9 个猫叫文件有 5 个触发报警。
- 当前结果不能替代使用 INMP441 在真实房间进行的长时间误报测试。

该模型是可部署基线，不是医疗诊断模型。
"""
    report = f"""# 婴儿哭声模型量化验证报告

- int8 模型大小：{(MODEL_DIR / 'baby_cry_mfe_int8.tflite').stat().st_size / 1024:.1f} KB
- 部署概率阈值：{deployment_threshold:.2f}
- 报警规则：最近 4 个窗口中至少 3 个超过阈值
- 原独立测试 TP/TN/FP/FN：{temporal_metrics['tp']}/{temporal_metrics['tn']}/{temporal_metrics['fp']}/{temporal_metrics['fn']}
- Accuracy：{float(temporal_metrics['accuracy']):.4f}
- Recall：{float(temporal_metrics['recall']):.4f}
- Specificity：{float(temporal_metrics['specificity']):.4f}
- F1：{float(temporal_metrics['f1']):.4f}

阈值仅使用验证集选择。最终两阶段结果请运行 `evaluate_two_stage.py` 并查看 `two_stage_evaluation.json`。"""
    (OUTPUT_DIR / "training_report.md").write_text(report, encoding="utf-8")

    print("INT8 test metrics:", json.dumps(int8_metrics, indent=2))
    print("INT8 file metrics:", json.dumps(int8_file_metrics, indent=2))
    print("Source breakdown:", json.dumps(source_breakdown, indent=2))
    print("Temporal 3-of-4 metrics:", json.dumps(temporal_metrics, indent=2))
    print("Deployment threshold:", deployment_threshold)
    print("Deployment validation metrics:", json.dumps(deployment_validation_metrics, indent=2))
    print("Deployment validation ESC-50 metrics:", json.dumps(deployment_validation_esc_metrics, indent=2))
    print("Temporal source breakdown:", json.dumps(temporal_source_breakdown, indent=2))
    print("Negative category triggers:", json.dumps(negative_category_triggers, indent=2))
    print("Quantization parity:", json.dumps(parity, indent=2))
    print("Deployment config:", json.dumps(deployment, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
