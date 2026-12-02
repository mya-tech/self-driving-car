import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from data_balancing import show_histogram, balance_data


def get_name(path: str) -> str:
    """
    Keeps only the image file name from a full path (Mac or Windows).

    Args:
        path (str): The full path saved by the simulator.

    Returns:
        str: The file name, e.g. "center_2026_11_29_....jpg"
    """
    return path.replace("\\", "/").split("/")[-1]


def load_data(path: str) -> pd.DataFrame:
    """
    Reads driving_log.csv and keeps only the image file names.

    Args:
        path (str): The folder containing driving_log.csv and IMG/.

    Returns:
        pd.DataFrame: The driving data with named columns.
    """
    columns = ["center", "left", "right", "steering", "throttle", "brake", "speed"]
    data = pd.read_csv(path + "/driving_log.csv", names=columns)
    data["center"] = data["center"].apply(get_name)
    print("Total samples:", len(data))
    return data


def load_img_steering(path: str, data: pd.DataFrame) -> tuple:
    """
    Builds the list of image paths and the list of steering angles.

    Args:
        path (str): The data folder.
        data (pd.DataFrame): The balanced driving data.

    Returns:
        tuple: (image paths, steering angles) as NumPy arrays.
    """
    img_paths = []
    steerings = []
    for i in range(len(data)):
        row = data.iloc[i]                            # by position (rows were removed)
        img_paths.append(path + "/IMG/" + row["center"])
        steerings.append(float(row["steering"]))
    return np.array(img_paths), np.array(steerings)


def process_data(path: str, nb_bins: int, samples_per_bin: int ) -> tuple:
    """
    Reads the driving data, balances it and splits it into training and validation sets.

    Args:
        path (str): The data folder.
        nb_bins (int): The number of steering ranges for the histogram.
        samples_per_bin (int): The maximum samples kept per range.

    Returns:
        tuple: X_train, X_val, y_train, y_val
    """
    data = load_data(path)
    show_histogram(data, nb_bins, samples_per_bin)        # before balancing
    data = balance_data(data, nb_bins, samples_per_bin)
    show_histogram(data, nb_bins, samples_per_bin)        # after balancing

    img_paths, steerings = load_img_steering(path, data)

    X_train, X_val, y_train, y_val = train_test_split(
        img_paths, steerings)
    print("Training:", len(X_train), "| Validation:", len(X_val))

    return X_train, X_val, y_train, y_val

