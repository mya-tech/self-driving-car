import cv2
import numpy as np


def load_image(img_path: str) -> np.ndarray:
    """
    Reads an image from disk and converts it to RGB.

    cv2 reads images as BGR, but the simulator sends RGB images during
    testing, so we use RGB everywhere to keep training and testing the same.

    Args:
        img_path (str): The path to the image.

    Returns:
        np.ndarray: The RGB image (160 x 320 x 3).
    """
    img = cv2.imread(img_path)
    if img is None:
        raise FileNotFoundError("Could not read image: " + img_path)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def pan(img: np.ndarray) -> np.ndarray:
    """
    Moves the image left/right and up/down by up to 10%.
    """
    h, w = img.shape[:2]
    tx = np.random.uniform(-0.1, 0.1) * w
    ty = np.random.uniform(-0.1, 0.1) * h
    matrix = np.float32([[1, 0, tx], [0, 1, ty]])
    return cv2.warpAffine(img, matrix, (w, h), borderMode=cv2.BORDER_REFLECT)


def zoom(img: np.ndarray) -> np.ndarray:
    """
    Zooms into the centre of the image by up to 20%.
    """
    h, w = img.shape[:2]
    scale = np.random.uniform(1.0, 1.2)
    matrix = cv2.getRotationMatrix2D((w / 2, h / 2), 0, scale)
    return cv2.warpAffine(img, matrix, (w, h), borderMode=cv2.BORDER_REFLECT)


def rotate(img: np.ndarray) -> np.ndarray:
    """
    Rotates the image by a small angle (-10 to +10 degrees).
    The angle is small, so the steering angle stays the same.
    """
    h, w = img.shape[:2]
    angle = np.random.uniform(-10, 10)
    matrix = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(img, matrix, (w, h), borderMode=cv2.BORDER_REFLECT)


def change_brightness(img: np.ndarray) -> np.ndarray:
    """
    Makes the image darker or brighter (40% to 120% of the original).
    """
    factor = np.random.uniform(0.4, 1.2)
    img = img.astype(np.float32) * factor
    return np.clip(img, 0, 255).astype(np.uint8)


def flip(img: np.ndarray, steering: float) -> tuple:
    """
    Mirrors the image left/right. A left turn becomes a right turn,
    so the steering angle is multiplied by -1.
    """
    return cv2.flip(img, 1), -steering


def augment_image(img_path: str, steering: float) -> tuple:
    """
    Loads an image and applies random augmentations to it.

    Each augmentation has a 50% chance of being applied, so only part of
    the images are changed, and each one in a different way.

    Args:
        img_path (str): The path to the image.
        steering (float): The steering angle of the image.

    Returns:
        tuple: (augmented RGB image, new steering angle)
    """
    img = load_image(img_path)

    if np.random.rand() < 0.5:
        img = pan(img)
    if np.random.rand() < 0.5:
        img = zoom(img)
    if np.random.rand() < 0.5:
        img = rotate(img)
    if np.random.rand() < 0.5:
        img = change_brightness(img)
    if np.random.rand() < 0.5:
        img, steering = flip(img, steering)

    return img, steering