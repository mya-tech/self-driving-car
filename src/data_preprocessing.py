import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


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


def show_histogram(data: pd.DataFrame, nb_bins: int) -> None:
    """
    Plots the distribution of the steering angles.

    Args:
        data (pd.DataFrame): The driving data.
        nb_bins (int): The number of bars in the histogram (odd, so 0 has its own bar).
    """
    hist, bins = np.histogram(data["steering"], nb_bins)
    center = (bins[:-1] + bins[1:]) / 2
    plt.bar(center, hist, width=0.06)
    plt.title("Steering angle distribution")
    plt.xlabel("Steering angle")
    plt.ylabel("Number of samples")
    plt.show()