import matplotlib.pyplot as plt
import numpy as np

def plot_history(history, EPOCHS):
    plt.subplot(121)
    plt.plot(np.arange(EPOCHS), history.history['loss'], label='train loss')
    plt.plot(np.arange(EPOCHS), history.history['val_loss'], label='train loss')

    plt.subplot(122)
    plt.plot(np.arange(EPOCHS), history.history['accuracy'], label='train accuracy')
    plt.plot(np.arange(EPOCHS), history.history['val_accuracy'], label='train accuracy')

    plt.legend()
    plt.show()