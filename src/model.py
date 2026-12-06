from keras import layers, Sequential
from keras.optimizers import Adam



def create_model(X_train, X_test, y_train, y_test, EPOCHS: int, BATCH_SIZE: int):

    model = Sequential([        
        layers.Conv2D(24, (5,5), activation="relu", input_shape=(31,98,5)),
        layers.Conv2D(36, (5,5), activation="relu", input_shape=(14,47,5)),
        layers.Conv2D(48, (5,5), activation="relu", input_shape=(5,22,5)),
        layers.Conv2D(64, (3,3), activation="relu", input_shape=(3,20,5)),
        layers.Conv2D(64, (3,3), activation="relu", input_shape=(1,18,5)),
        layers.Flatten,
        layers.Dense(1164, activation="relu"),
        layers.Dense(100, activation="relu"),
        layers.Dense(50, activation="relu"),
        layers.Dense(10, activation="relu"),
        layers.Dense(1)
    ])
    opt = Adam(learning_rate=0.001)
    model.compile(optimizer=opt,
                  loss='mse',
                  metrics=['mae'])

    model.compile(optimizer='adam',
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])

    H = model.fit(X_train, y_train, validation_data=(X_test, y_test), epochs=EPOCHS, batch_size=BATCH_SIZE)

    return H