from pathlib import Path
from data_preprocessing import process_data


PATH = str(Path(__file__).parent / "data")
NB_BINS = 31
SAMPLES_PER_BIN = 1000
TEST_SIZE = 0.2

X_train, X_val, y_train, y_val = process_data(PATH, NB_BINS, SAMPLES_PER_BIN, TEST_SIZE)