
import tensorflow as tf
from keras import Sequential
from keras.layers import Input, Flatten, Dense, Dropout
from keras.regularizers import l2


def build_regularized_delta_ann():
    model = Sequential([
        Input(shape=(12, 10)),
        Flatten(),

        Dense(
            64,
            activation="relu",
            kernel_regularizer=l2(0.0001)
        ),

        Dropout(0.2),

        Dense(
            32,
            activation="relu",
            kernel_regularizer=l2(0.0001)
        ),

        Dense(
            2,
            activation="linear",
            kernel_initializer="zeros",
            bias_initializer="zeros"
        )
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=0.0005
        ),
        loss="mse",
        metrics=["mae"]
    )

    return model


if __name__ == "__main__":
    model = build_regularized_delta_ann()
    model.summary()

    print("\nInitial prediction:")
    print(model.predict(
        tf.zeros((1, 12, 10)),
        verbose=0
    ))
