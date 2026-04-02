import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.datasets import cifar10
from tensorflow.keras.utils import to_categorical
import numpy as np

# --- Configuration --- #
IMG_HEIGHT = 32
IMG_WIDTH = 32
CHANNELS = 3
NUM_CLASSES = 10
BATCH_SIZE = 64
EPOCHS = 10

# --- Data Loading and Preprocessing --- #
def load_and_preprocess_data():
    """Loads CIFAR-10 dataset and preprocesses it for TensorFlow model."""
    print("Loading CIFAR-10 dataset...")
    (train_images, train_labels), (test_images, test_labels) = cifar10.load_data()

    # Normalize pixel values to be between 0 and 1
    train_images = train_images.astype("float32") / 255.0
    test_images = test_images.astype("float32") / 255.0

    # Convert labels to one-hot encoding
    train_labels = to_categorical(train_labels, NUM_CLASSES)
    test_labels = to_categorical(test_labels, NUM_CLASSES)

    print(f"Train images shape: {train_images.shape}")
    print(f"Test images shape: {test_images.shape}")
    print("Data preprocessing complete.")
    return train_images, train_labels, test_images, test_labels

# --- Model Definition --- #
def create_cnn_model():
    """Creates a simple Convolutional Neural Network model using Keras."""
    model = models.Sequential([
        layers.Conv2D(32, (3, 3), activation="relu", input_shape=(IMG_HEIGHT, IMG_WIDTH, CHANNELS)),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(64, (3, 3), activation="relu"),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(64, (3, 3), activation="relu"),
        layers.Flatten(),
        layers.Dense(64, activation="relu"),
        layers.Dense(NUM_CLASSES, activation="softmax")
    ])
    print("CNN model created.")
    model.summary()
    return model

# --- Model Compilation and Training --- #
def compile_and_train_model(model, train_images, train_labels):
    """Compiles and trains the given TensorFlow Keras model."""
    print("Compiling model...")
    model.compile(optimizer="adam",
                  loss="categorical_crossentropy",
                  metrics=["accuracy"])
    print("Model compilation complete. Starting training...")
    history = model.fit(train_images, train_labels, epochs=EPOCHS, batch_size=BATCH_SIZE,
                        validation_split=0.1, verbose=1)
    print("Model training complete.")
    return history

# --- Model Evaluation --- #
def evaluate_model(model, test_images, test_labels):
    """Evaluates the trained model on the test dataset."""
    print("Evaluating model...")
    test_loss, test_acc = model.evaluate(test_images, test_labels, verbose=2)
    print(f"\nTest accuracy: {test_acc:.4f}")
    print(f"Test loss: {test_loss:.4f}")

# --- Main Execution Flow --- #
if __name__ == "__main__":
    print("--- TensorFlow CNN Example ---")
    train_images, train_labels, test_images, test_labels = load_and_preprocess_data()
    model = create_cnn_model()
    history = compile_and_train_model(model, train_images, train_labels)
    evaluate_model(model, test_images, test_labels)
    print("TensorFlow CNN example finished.")
