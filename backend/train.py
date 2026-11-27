"""Train a small CNN from class-named image folders."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

IMAGE_SIZE = (224, 224)


def collect_split(data_dir: Path, validation_fraction: float, seed: int):
    class_dirs = sorted(path for path in data_dir.iterdir() if path.is_dir())
    if len(class_dirs) < 2:
        raise ValueError(f"Expected at least two class folders in {data_dir}")
    rng = random.Random(seed)
    train_paths, train_labels, val_paths, val_labels = [], [], [], []
    for label, class_dir in enumerate(class_dirs):
        files = sorted(path for path in class_dir.rglob("*") if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"})
        if len(files) < 2:
            raise ValueError(f"Class folder {class_dir} needs at least two supported images")
        rng.shuffle(files)
        val_count = max(1, round(len(files) * validation_fraction))
        val_paths.extend(str(path) for path in files[:val_count])
        val_labels.extend([label] * val_count)
        train_paths.extend(str(path) for path in files[val_count:])
        train_labels.extend([label] * (len(files) - val_count))
    return [path.name for path in class_dirs], (train_paths, train_labels), (val_paths, val_labels)


def image_dataset(tf, paths, labels, batch_size, training=False, seed=42):
    dataset = tf.data.Dataset.from_tensor_slices((paths, labels))
    if training:
        dataset = dataset.shuffle(len(paths), seed=seed, reshuffle_each_iteration=True)

    def load_image(path, label):
        content = tf.io.read_file(path)
        image = tf.io.decode_image(content, channels=3, expand_animations=False)
        image.set_shape([None, None, 3])
        image = tf.image.resize(image, IMAGE_SIZE)
        return image, label

    return dataset.map(load_image, num_parallel_calls=tf.data.AUTOTUNE).batch(batch_size).prefetch(tf.data.AUTOTUNE)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--test-dir", type=Path, help="Optional independent test directory with the same class folders")
    parser.add_argument("--output", type=Path, default=Path("models/brain_mri.keras"))
    parser.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if not args.data_dir.is_dir():
        parser.error(f"Dataset directory does not exist: {args.data_dir}")

    try:
        class_names, train_items, val_items = collect_split(args.data_dir, 0.2, args.seed)
    except ValueError as exc:
        parser.error(str(exc))
    train = image_dataset(tf, *train_items, args.batch_size, training=True, seed=args.seed)
    val = image_dataset(tf, *val_items, args.batch_size)
    test = None
    if args.test_dir:
        if not args.test_dir.is_dir():
            parser.error(f"Test directory does not exist: {args.test_dir}")
        test_dirs = sorted(path for path in args.test_dir.iterdir() if path.is_dir())
        test_names = [path.name for path in test_dirs]
        if test_names != class_names:
            parser.error(f"Test classes {test_names} do not match training classes {class_names}.")
        test_paths, test_labels = [], []
        for label, class_dir in enumerate(test_dirs):
            files = sorted(path for path in class_dir.rglob("*") if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"})
            test_paths.extend(str(path) for path in files)
            test_labels.extend([label] * len(files))
        if not test_paths:
            parser.error("Test directory contains no supported images.")
        test = image_dataset(tf, test_paths, test_labels, args.batch_size)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.artifacts_dir.mkdir(parents=True, exist_ok=True)
    (args.output.parent / "labels.json").write_text(json.dumps(class_names, indent=2), encoding="utf-8")

    augment = tf.keras.Sequential([
        tf.keras.layers.RandomRotation(0.05),
        tf.keras.layers.RandomZoom(0.08),
        tf.keras.layers.RandomFlip("horizontal"),
    ])
    backbone = tf.keras.applications.MobileNetV2(
        input_shape=(*IMAGE_SIZE, 3), include_top=False, weights="imagenet"
    )
    backbone.trainable = False
    inputs = tf.keras.layers.Input(shape=(*IMAGE_SIZE, 3))
    x = augment(inputs)
    x = tf.keras.layers.Rescaling(1.0 / 127.5, offset=-1)(x)
    x = backbone(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    x = tf.keras.layers.Dense(128, activation="relu")(x)
    outputs = tf.keras.layers.Dense(len(class_names), activation="softmax")(x)
    model = tf.keras.Model(inputs, outputs)
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    history = model.fit(
        train, validation_data=val,
        epochs=args.epochs,
        callbacks=[tf.keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=3, restore_best_weights=True)],
    )
    model.save(args.output)
    evaluation_data = test if test is not None else val
    predictions = np.argmax(model.predict(evaluation_data, verbose=0), axis=1)
    actual = np.concatenate([y.numpy() for _, y in evaluation_data])
    evaluation_accuracy = float(np.mean(predictions == actual))
    matrix = tf.math.confusion_matrix(actual, predictions, num_classes=len(class_names)).numpy()
    class_metrics = {}
    for index, class_name in enumerate(class_names):
        true_positive = int(matrix[index, index])
        support = int(matrix[index].sum())
        predicted_count = int(matrix[:, index].sum())
        class_metrics[class_name] = {
            "precision": true_positive / predicted_count if predicted_count else 0.0,
            "recall": true_positive / support if support else 0.0,
            "support": support,
        }
    np.savetxt(args.artifacts_dir / "confusion_matrix.csv", matrix, delimiter=",", fmt="%d", header=",".join(class_names), comments="")
    (args.artifacts_dir / "evaluation.json").write_text(json.dumps({
        "evaluation_split": "test" if test is not None else "validation",
        "accuracy": evaluation_accuracy,
        "class_names": class_names,
        "sample_count": int(len(actual)),
        "confusion_matrix": matrix.tolist(),
        "per_class": class_metrics,
    }, indent=2), encoding="utf-8")
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.imshow(matrix, cmap="Blues")
    ax.set(xticks=range(len(class_names)), yticks=range(len(class_names)), xticklabels=class_names, yticklabels=class_names, xlabel="Predicted", ylabel="Actual", title="Validation confusion matrix")
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    fig.tight_layout(); fig.savefig(args.artifacts_dir / "confusion_matrix.png", dpi=160); plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(history.history["accuracy"], label="train")
    ax.plot(history.history["val_accuracy"], label="validation")
    ax.set(xlabel="Epoch", ylabel="Accuracy", title="Training and validation accuracy"); ax.legend(); fig.tight_layout()
    fig.savefig(args.artifacts_dir / "accuracy.png", dpi=160); plt.close(fig)
    print(f"Saved model to {args.output}; {('test' if test is not None else 'validation')} accuracy: {evaluation_accuracy:.4f}")
    print("Dataset accuracy is a development metric, not evidence of clinical performance.")


if __name__ == "__main__":
    main()
