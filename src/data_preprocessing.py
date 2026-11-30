import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.utils import shuffle
from sklearn.model_selection import train_test_split

def process_data(PATH: str, nb_bins: int, samples_per_bin: int, test_size: float):
    """
    This function reads the driving data, balances it and splits it.

    Arg:
    PATH: the path to the data folder
    nb_bins: the number of steering ranges for the histogram
    samples_per_bin: the maximum samples kept per range
    test_size: the part of the data kept for validation

    Returns:
    X_train, X_val, y_train, y_val: the sets for training and validation
    """
    data = load_data(PATH)
    show_histogram(data, nb_bins, samples_per_bin)        # before balancing
    data = balance_data(data, nb_bins, samples_per_bin)
    show_histogram(data, nb_bins, samples_per_bin)        # after balancing

    img_paths, steerings = load_img_steering(PATH, data)

    X_train, X_val, y_train, y_val = train_test_split(
        img_paths, steerings, test_size=test_size, random_state=42
    )
    print("Training:", len(X_train), "| Validation:", len(X_val))

    return X_train, X_val, y_train, y_val


def get_name(path: str) -> str:
    """
    Keeps only the image file name from a full path.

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

def balance_data(data: pd.DataFrame, nb_bins: int, samples_per_bin: int) -> pd.DataFrame:
    """
    Removes extra samples so no steering range has more than samples_per_bin samples.

    Args:
        data (pd.DataFrame): The driving data.
        nb_bins (int): The number of steering ranges (same as the histogram).
        samples_per_bin (int): The maximum number of samples kept per range.

    Returns:
        pd.DataFrame: The balanced data.
    """
    hist, bins = np.histogram(data["steering"], nb_bins)
    remove_list = []

    for j in range(nb_bins):
        bin_list = []
        for i in range(len(data["steering"])):
            if bins[j] <= data["steering"][i] <= bins[j + 1]:
                bin_list.append(i)
        bin_list = shuffle(bin_list)                 # remove random samples, not one lap
        remove_list.extend(bin_list[samples_per_bin:])

    data = data.drop(data.index[remove_list])
    print("Removed:", len(remove_list), "| Remaining:", len(data))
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
        row = data.iloc[i]
        img_paths.append(path + "/IMG/" + row["center"])
        steerings.append(float(row["steering"]))
    return np.array(img_paths), np.array(steerings)

def show_histogram(data: pd.DataFrame, nb_bins: int, samples_per_bin: int) -> None:
    """
    Plots the distribution of the steering angles.

    Args:
        data (pd.DataFrame): The driving data.
        nb_bins (int): The number of bars in the histogram (odd, so 0 has its own bar).
        samples_per_bin (int): The maximum number of samples kept per range (for the limit line).
    """
    hist, bins = np.histogram(data["steering"], nb_bins)
    center = (bins[:-1] + bins[1:]) / 2
    plt.bar(center, hist, width=0.06)
    plt.plot((-1, 1), (samples_per_bin, samples_per_bin))    # the limit line
    plt.title("Steering angle distribution")
    plt.xlabel("Steering angle")
    plt.ylabel("Number of samples")
    plt.show()