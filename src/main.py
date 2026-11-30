from data_preprocessing import load_data, show_histogram

PATH = "data"
NB_BINS = 31


# DATA
data = load_data(PATH)
show_histogram(data, NB_BINS)


# MODEL


# EVALUATE