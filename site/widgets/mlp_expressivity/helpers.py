import js
import numpy as np


def init_weights(fan_in, fan_out, rng):
    """weights and biases from U[-10, 10], as in the book."""
    weight = rng.uniform(-10, 10, (fan_in, fan_out)).astype(np.float32)
    bias = rng.uniform(-10, 10, fan_out).astype(np.float32)
    return weight, bias


def sigmoid(x):
    return 0.5 * (1 + np.tanh(0.5 * x))


tanh = np.tanh


def mish(x):
    return x * np.tanh(np.logaddexp(0, x))


def sine(x, w0=0.05):
    return np.sin(w0 * x)


def show_image(z):
    """each channel scaled to [0, 1], drawn into the page's canvas."""
    low, high = z.min(axis=(0, 1)), z.max(axis=(0, 1))
    z = (z - low) / np.maximum(high - low, 1e-8)
    h, w = z.shape[:2]
    rgba = np.concatenate([z * 255, np.full((h, w, 1), 255, np.float32)], axis=2).astype(np.uint8)
    js.showImage(rgba.tobytes(), w, h)
