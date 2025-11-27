import os
from typing import Tuple, Optional, List

import h5py
import numpy as np
import tensorflow as tf


def _scale_images(x: np.ndarray) -> np.ndarray:
    # Normalize to [0,1] float32 if uint8, or map [-1,1] float32 to [0,1]
    if x.dtype == np.uint8:
        return (x.astype("float32") / 255.0)
    if x.dtype == np.float32:
        mn, mx = float(np.nanmin(x)), float(np.nanmax(x))
        if mn < -0.5 and mx <= 1.0:
            return (x + 1.0) / 2.0
        return x
    return x.astype("float32")


def _ensure_3channels(x: np.ndarray) -> np.ndarray:
    # Make sure images are (H,W,3)
    if x.ndim == 3:
        if x.shape[-1] == 1:
            return np.repeat(x, 3, axis=-1)
        return x
    if x.ndim == 4 and x.shape[-1] == 1:
        return np.repeat(x, 3, axis=-1)
    if x.ndim == 3:
        return np.repeat(x[..., None], 3, axis=-1)
    return x


def read_h5(path: str):
    """Reads HDF5 file and returns (images, labels, class_names)."""
    with h5py.File(path, "r") as f:
        images = f["images"][:]
        labels = f["category"][:]
        names = f["category_names"][:]
    class_names = [n.decode("utf-8") if isinstance(n, (bytes, bytearray)) else str(n) for n in names]
    images = _scale_images(images)
    images = _ensure_3channels(images)
    return images, labels.astype("int64"), class_names


def _h5_len(path: str) -> int:
    with h5py.File(path, "r") as f:
        return f["images"].shape[0]


def make_tf_dataset_h5(path: str,
                       batch_size: int = 64,
                       shuffle: bool = True,
                       augment: bool = True,
                       target_size: Optional[Tuple[int, int]] = None):
    """Stream images from HDF5 by index using a generator -> tf.data.Dataset."""
    file = h5py.File(path, "r")
    images = file["images"]
    labels = file["category"]
    names = file["category_names"]
    num_samples = images.shape[0]
    class_names = [n.decode("utf-8") if isinstance(n, (bytes, bytearray)) else str(n) for n in names[:]]
    num_classes = len(class_names)

    def gen():
        idx = np.arange(num_samples)
        if shuffle:
            np.random.shuffle(idx)
        for i in idx:
            x = images[i]
            y = int(labels[i])
            x = _scale_images(x)
            x = _ensure_3channels(x)
            if target_size is not None:
                x = tf.image.resize(x, target_size, method="bilinear").numpy()
            yield x.astype("float32"), y

    output_signature = (
        tf.TensorSpec(shape=(None, None, 3), dtype=tf.float32),
        tf.TensorSpec(shape=(), dtype=tf.int32),
    )
    ds = tf.data.Dataset.from_generator(gen, output_signature=output_signature)
    if augment:
        aug = tf.keras.Sequential([
            tf.keras.layers.RandomFlip("horizontal"),
            tf.keras.layers.RandomRotation(0.05),
            tf.keras.layers.RandomZoom(0.1),
        ])
        ds = ds.map(lambda x, y: (aug(x, training=True), y), num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return ds, num_samples, num_classes, class_names


def guess_input_size_from_h5(path: str):
    with h5py.File(path, "r") as f:
        s = f["images"].shape
    return int(s[1]), int(s[2]), int(s[3])
