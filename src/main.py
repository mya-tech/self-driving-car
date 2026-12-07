from pathlib import Path
from data_loading import process_data
from model import create_model
from evaluation import  plot_history


PATH = str(Path(__file__).parent / "data")
NB_BINS = 31
SAMPLES_PER_BIN = 1000
EPOCHS = 10
BATCH_SIZE = 32

X_train, X_val, y_train, y_val = process_data(PATH, NB_BINS, SAMPLES_PER_BIN)

model = create_model(X_train, X_val, y_train, y_val, EPOCHS, BATCH_SIZE)
plot_history(model, EPOCHS)
model.save("model.h5")
