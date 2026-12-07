import numpy as np
import matplotlib.pyplot as plt
from augmentation import load_image, augment_image
from preprocessing import preprocess


def batch_generator(img_paths: np.ndarray, steerings: np.ndarray,
                    batch_size: int, is_training: bool):
    """
    Creates batches of images and steering angles forever, for model.fit().

    Images are loaded only when needed, so the whole dataset does not have
    to fit in memory. Augmentation is applied only when is_training is True.

    Args:
        img_paths (np.ndarray): The image paths.
        steerings (np.ndarray): The steering angles.
        batch_size (int): The number of images per batch.
        is_training (bool): True for training data, False for validation data.

    Yields:
        tuple: (batch of images, batch of steering angles)
    """
    while True:
        batch_img = []
        batch_steering = []

        for _ in range(batch_size):
            index = np.random.randint(0, len(img_paths))

            if is_training:
                img, steering = augment_image(img_paths[index], steerings[index])
            else:
                img = load_image(img_paths[index])
                steering = steerings[index]

            batch_img.append(preprocess(img))
            batch_steering.append(steering)

        yield np.asarray(batch_img), np.asarray(batch_steering)


def show_augmentation(img_path: str, steering: float) -> None:
    """
    Shows an original image next to an augmented and a preprocessed one.
    Useful for checking the augmentation and for the documentation.
    """
    original = load_image(img_path)
    augmented, new_steering = augment_image(img_path, steering)
    processed = preprocess(original)

    plt.figure(figsize=(12, 3))
    plt.subplot(131)
    plt.imshow(original)
    plt.title("Original (steering %.2f)" % steering)
    plt.subplot(132)
    plt.imshow(augmented)
    plt.title("Augmented (steering %.2f)" % new_steering)
    plt.subplot(133)
    plt.imshow(processed)
    plt.title("Preprocessed (YUV, 200x66)")
    plt.show()