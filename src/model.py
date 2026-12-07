from keras import layers, Sequential
from keras.optimizers import Adam

def batch_generator(X, y, batch_size: int):
    num_samples = len(X)
    while True:
        for offset in range(0, num_samples, batch_size):
            X_batch = X[offset:offset + batch_size]
            y_batch = y[offset:offset + batch_size]
            yield X_batch, y_batch

def create_model(X_train, X_test, y_train, y_test, EPOCHS: int, BATCH_SIZE: int) -> Sequential:

    model = Sequential([
        layers.Input(shape=(66, 200, 3)),        
        layers.Conv2D(24, (5,5), strides=(2,2), activation="relu"),
        layers.Conv2D(36, (5,5), strides=(2,2), activation="relu"),
        layers.Conv2D(48, (5,5), strides=(2,2), activation="relu"),
        layers.Conv2D(64, (3,3), strides=(1,1), activation="relu"),
        layers.Conv2D(64, (3,3), strides=(1,1), activation="relu"),
        layers.Flatten(),        
        layers.Dense(100, activation="relu"),
        layers.Dense(50, activation="relu"),
        layers.Dense(10, activation="relu"),
        layers.Dense(1)
    ])
    opt = Adam(learning_rate=0.001)
    model.compile(optimizer=opt,
                  loss='mse',
                  metrics=['mae'])

    H = model.fit(X_train, y_train, validation_data=(X_test, y_test), epochs=EPOCHS, batch_size=BATCH_SIZE)

    return H