
import tensorflow as tf
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# --- Constants ---
IMG_WIDTH, IMG_HEIGHT = 224, 224
BATCH_SIZE = 32
TEST_DIR = 'test'
MODEL_PATH = 'chest_xray_model.h5'

def main():
    """Main function to evaluate the model."""
    # --- Load Model ---
    print(f"Loading model from {MODEL_PATH}")
    model = tf.keras.models.load_model(MODEL_PATH)

    # --- Test Data Generator ---
    test_datagen = ImageDataGenerator(rescale=1./255)

    test_generator = test_datagen.flow_from_directory(
        TEST_DIR,
        target_size=(IMG_WIDTH, IMG_HEIGHT),
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        shuffle=False  # Important for evaluation
    )

    # --- Evaluate the Model ---
    print("Evaluating model on the test set...")
    predictions = model.predict(test_generator, steps=test_generator.samples // BATCH_SIZE + 1)
    y_pred = np.argmax(predictions, axis=1)
    y_true = test_generator.classes

    # --- Classification Report and Confusion Matrix ---
    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, target_names=test_generator.class_indices.keys()))

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_true, y_pred))

if __name__ == '__main__':
    main()
