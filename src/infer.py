import argparse
import json
import os
from typing import Tuple

import numpy as np
import tensorflow as tf
from PIL import Image


def load_labels(model_dir: str):
    with open(os.path.join(model_dir, "labels.json"), "r", encoding="utf-8") as f:
        m = json.load(f)
    return [m[str(i)] for i in range(len(m))]


def preprocess_image(path: str, size: Tuple[int, int]) -> np.ndarray:
    img = Image.open(path).convert("RGB")
    img = img.resize(size, Image.BILINEAR)
    x = np.asarray(img).astype("float32") / 255.0
    return x


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model_dir", default="models/latest")
    p.add_argument("--image", required=True)
    p.add_argument("--topk", type=int, default=5)
    p.add_argument("--size", type=int, nargs=2, default=[96, 96])
    args = p.parse_args()

    model = tf.keras.models.load_model(os.path.join(args.model_dir, "model.keras"))
    labels = load_labels(args.model_dir)
    x = preprocess_image(args.image, tuple(args.size))
    preds = model.predict(np.expand_dims(x, 0), verbose=0)[0]
    topk_idx = np.argsort(preds)[::-1][: args.topk]
    print("Top predictions:")
    for i in topk_idx:
        print(f"{labels[i]}: {preds[i]:.3f}")


if __name__ == "__main__":
    main()
