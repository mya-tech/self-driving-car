import cv2
import numpy as np


def preprocess(img: np.ndarray) -> np.ndarray:
    """
    Prepares an RGB image for the NVIDIA model.

    Steps: crop the road area, convert to YUV, blur, resize to 200x66,
    and normalize to values between 0 and 1.

    Args:
        img (np.ndarray): The RGB image (160 x 320 x 3).

    Returns:
        np.ndarray: The preprocessed image (66 x 200 x 3).
    """
    img = img[60:135, :, :]                         # keep the road, remove sky and car hood
    img = cv2.cvtColor(img, cv2.COLOR_RGB2YUV)      # colour space used by NVIDIA
    img = cv2.GaussianBlur(img, (3, 3), 0)          # reduce noise
    img = cv2.resize(img, (200, 66))                # (width, height) for the NVIDIA model
    img = img / 255.0                               # normalize
    return img