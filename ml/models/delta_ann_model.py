
import tensorflow as tf
from keras import Sequential
from keras.layers import Input, Flatten, Dense


def build_delta_ann_model():
    model = Sequential([
        Input(shape=(12, 10)),
        Flatten(),
        Dense(128, activation="relu"),
        Dense(64, activation="relu"),
        Dense(32, activation="relu"),
        Dense(2, activation="linear")
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss="mse",
        metrics=["mae"]
    )

    return model


if __name__ == "__main__":
    model = build_delta_ann_model()
    model.summary()
