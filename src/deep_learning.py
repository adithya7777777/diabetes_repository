
import tensorflow as tf
import numpy as np
import joblib
import os

from src.preprocessing import preprocess_data

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)


def train_ann():

    # Retrieve preprocessed data
    X_train, X_test, y_train, y_test, scaler, features = preprocess_data()

    # Build ANN
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(8,)),

        tf.keras.layers.Dense(16, activation="relu"),

        tf.keras.layers.Dense(8, activation="relu"),

        tf.keras.layers.Dense(1, activation="sigmoid")
    ])

    # Compile model
    model.compile(
        optimizer="adam",
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )

    # Train model
    history = model.fit(
        X_train,
        y_train,
        epochs=50,
        batch_size=16,
        validation_split=0.2,
        verbose=1
    )

    # Predictions
    probabilities = model.predict(X_test)

    predictions = (probabilities >= 0.5).astype(int).ravel()

    # Evaluation
    print("\nANN MODEL RESULTS")

    print("Accuracy:", accuracy_score(y_test, predictions))

    print("Precision:", precision_score(y_test, predictions, zero_division=0))

    print("Recall:", recall_score(y_test, predictions, zero_division=0))

    print("F1 Score:", f1_score(y_test, predictions, zero_division=0))

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, predictions))

    print("\nClassification Report:")
    print(classification_report(y_test, predictions, zero_division=0))

    # Save model
    os.makedirs("models", exist_ok=True)

    model.save("models/diabetes_ann.keras")

    print("\nANN model saved successfully!")

    return history


if __name__ == "__main__":
    train_ann()
