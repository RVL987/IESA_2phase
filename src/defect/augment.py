"""Offline augmentation. All randomness comes from the generator passed in."""
import cv2
import numpy as np


def add_gaussian_noise(image: np.ndarray, rng: np.random.Generator, sigma: float = 15.0) -> np.ndarray:
    """Zero-mean noise, added in float and clipped so negative values do not wrap around."""
    noisy = image.astype(np.float32) + rng.normal(0.0, sigma, image.shape)
    return np.clip(np.rint(noisy), 0, 255).astype(np.uint8)


def augment_image(image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    image = np.rot90(image, int(rng.integers(4))).copy()
    if rng.random() < 0.5:
        image = cv2.flip(image, 1)
    if rng.random() < 0.5:
        image = cv2.flip(image, 0)
    # Contrast and brightness, clipped (not mirrored) at 0 and 255.
    alpha, beta = rng.uniform(0.75, 1.25), rng.uniform(-40, 40)
    image = np.clip(image.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
    gamma = rng.uniform(0.8, 1.2)
    table = (((np.arange(256) / 255.0) ** (1.0 / gamma)) * 255).astype(np.uint8)
    image = cv2.LUT(image, table)
    if rng.random() < 0.3:
        image = add_gaussian_noise(image, rng)
    return image
