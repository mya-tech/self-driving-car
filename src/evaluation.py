import matplotlib.pyplot as plt
import numpy as np

def plot_history(history, EPOCHS):
    plt.subplot(121)
    plt.plot(np.arange(EPOCHS), history.history['loss'], label='train loss')
    plt.plot(np.arange(EPOCHS), history.history['val_loss'], label='train loss')

    plt.legend()
    plt.show()