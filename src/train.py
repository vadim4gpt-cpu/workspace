import argparse
import json
import os
from typing import Optional, Tuple

import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt

from .data import make_tf_dataset_h5, guess_input_size_from_h5
from .model import build_model_auto


def save_label_index(class_names, out_dir: str):
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "labels.json"), "w", encoding="utf-8") as f:
        json.dump({i: name for i, name in enumerate(class_names)}, f, ensure_ascii=False, indent=2)


def plot_history(history: tf.keras.callbacks.History, out_dir: str):
    os.makedirs(out_dir, exist_ok=True)
    # accuracy
    plt.figure()
    plt.plot(history.history["accuracy"], label="train_acc")
    if "val_accuracy" in history.history:
        plt.plot(history.history["val_accuracy"], label="val_acc")
    plt.xlabel("epoch"); plt.ylabel("accuracy"); plt.legend(); plt.title("Accuracy")
    plt.savefig(os.path.join(out_dir, "acc.png"), bbox_inches="tight")
    plt.close()

    # loss
    plt.figure()
    plt.plot(history.history["loss"], label="train_loss")
    if "val_loss" in history.history:
        plt.plot(history.history["val_loss"], label="val_loss")
    plt.xlabel("epoch"); plt.ylabel("loss"); plt.legend(); plt.title("Loss")
    plt.savefig(os.path.join(out_dir, "loss.png"), bbox_inches="tight")
    plt.close()


def evaluate_model(model: tf.keras.Model, ds: tf.data.Dataset, class_names, out_dir: str):
    os.makedirs(out_dir, exist_ok=True)
    y_true = []
    y_pred = []
    for xb, yb in ds:
        preds = model.predict(xb, verbose=0)
        y_pred.extend(np.argmax(preds, axis=1))
        y_true.extend(yb.numpy().tolist())
    report = classification_report(y_true, y_pred, target_names=class_names, digits=4)
    with open(os.path.join(out_dir, "classification_report.txt"), "w", encoding="utf-8") as f:
        f.write(report)

    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    fig = plt.figure(figsize=(8, 8))
    plt.imshow(cm, interpolation="nearest")
    plt.title("Confusion Matrix")
    plt.xlabel("Pred"); plt.ylabel("True")
    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, "confusion_matrix.png"), bbox_inches="tight")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--train_h5", required=True, help="Path to training .h5")
    p.add_argument("--val_h5", help="Optional validation .h5")
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--model_type", choices=["auto"], default="auto")
    p.add_argument("--target_size", type=int, nargs=2, default=None, help="Resize e.g. --target_size 96 96")
    p.add_argument("--model_dir", default="models/latest")
    args = p.parse_args()

    h, w, c = guess_input_size_from_h5(args.train_h5)
    target_size = tuple(args.target_size) if args.target_size else (h, w)

    train_ds, n_train, num_classes, class_names = make_tf_dataset_h5(
        args.train_h5, batch_size=args.batch_size, shuffle=True, augment=True, target_size=target_size
    )
    if args.val_h5:
        val_ds, n_val, _, _ = make_tf_dataset_h5(
            args.val_h5, batch_size=args.batch_size, shuffle=False, augment=False, target_size=target_size
        )
    else:
        # Fallback: reuse train as val (not ideal, for demo only)
        val_ds = train_ds

    model = build_model_auto((target_size[0], target_size[1], 3), num_classes)
    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=2, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=1),
        tf.keras.callbacks.ModelCheckpoint(filepath=os.path.join(args.model_dir, "ckpt"), save_weights_only=True, save_best_only=True),
        tf.keras.callbacks.CSVLogger(os.path.join(args.model_dir, "history.csv"), append=False),
    ]
    history = model.fit(train_ds, validation_data=val_ds, epochs=args.epochs, callbacks=callbacks)

    os.makedirs(args.model_dir, exist_ok=True)
    model.save(os.path.join(args.model_dir, "model.keras"))
    save_label_index(class_names, args.model_dir)
    plot_history(history, args.model_dir)

    # quick evaluation
    evaluate_model(model, val_ds, class_names, args.model_dir)

    print(f"Saved model to {args.model_dir}")


if __name__ == "__main__":
    main()
