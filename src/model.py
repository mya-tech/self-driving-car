from keras import layers, Sequential
from keras.optimizers import Adam
from batch_generator import batch_generator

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
    opt = Adam(learning_rate=0.0001)
    model.compile(optimizer=opt,
                  loss='mse',
                  metrics=['mae'])

    H = model.fit(batch_generator(X_train, y_train, BATCH_SIZE, True),
                    steps_per_epoch=300,
                    validation_data=batch_generator(X_test, y_test, BATCH_SIZE, False),
                    validation_steps=100,
                    epochs=EPOCHS)
    model.save("model.h5")
    return H