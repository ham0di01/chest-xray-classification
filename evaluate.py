
"""
Chest X-Ray Classification Model Evaluation Script
"""

import tensorflow as tf
import numpy as np
import os
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# Configuration
IMG_WIDTH, IMG_HEIGHT = 224, 224
BATCH_SIZE = 32
TEST_DIR = 'test'
MODEL_PATH = 'chest_xray_model.h5'

def main():
    """Evaluate the trained model on test data."""
    print("=== Chest X-Ray Classification Model Evaluation ===")
    
    # Check if model and test data exist
    if not os.path.exists(MODEL_PATH):
        print(f"Error: Model file '{MODEL_PATH}' not found!")
        return
    
    if not os.path.exists(TEST_DIR):
        print(f"Error: Test directory '{TEST_DIR}' not found!")
        return
    
    # Load model
    print(f"Loading model from '{MODEL_PATH}'...")
    model = tf.keras.models.load_model(MODEL_PATH)

    # Prepare test data
    print(f"Preparing test data from '{TEST_DIR}'...")
    test_datagen = ImageDataGenerator(rescale=1./255)

    test_generator = test_datagen.flow_from_directory(
        TEST_DIR,
        target_size=(IMG_WIDTH, IMG_HEIGHT),
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        shuffle=False
    )
    
    num_test_samples = test_generator.samples
    class_names = list(test_generator.class_indices.keys())
    
    print(f"Test samples: {num_test_samples}")
    print(f"Classes: {class_names}")

    # Make predictions
    print(f"Making predictions...")
    steps = (num_test_samples // BATCH_SIZE) + (1 if num_test_samples % BATCH_SIZE > 0 else 0)
    predictions = model.predict(test_generator, steps=steps)
    
    y_pred = np.argmax(predictions, axis=1)
    y_true = test_generator.classes
    
    # Calculate accuracy
    accuracy = np.mean(y_pred == y_true)
    print(f"\nTest Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
    
    # Classification report
    print(f"\nClassification Report:")
    print(classification_report(y_true, y_pred, target_names=class_names))
    
    # Confusion matrix
    print(f"\nConfusion Matrix:")
    cm = confusion_matrix(y_true, y_pred)
    print(cm)
    
    print("Evaluation complete!")

if __name__ == '__main__':
    main()
