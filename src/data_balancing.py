import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.utils import shuffle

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