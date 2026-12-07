import matplotlib.pyplot as plt
import numpy as np

def plot_history(history, EPOCHS):
    plt.plot(np.arange(EPOCHS), history.history['loss'], label='train loss')
    plt.plot(np.arange(EPOCHS), history.history['val_loss'], label='validation loss')
    plt.title('Training and Validation Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss (MSE)')
    plt.legend()
    plt.savefig('loss.png')  # Save the plot as a PNG file
    plt.show()