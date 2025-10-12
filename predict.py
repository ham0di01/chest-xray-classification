
import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image
import argparse

# --- Constants ---
IMG_WIDTH, IMG_HEIGHT = 224, 224
MODEL_PATH = 'chest_xray_model.h5'

def predict_image(model, img_path, class_labels):
    """Load, preprocess, and predict a single image."""
    img = image.load_img(img_path, target_size=(IMG_WIDTH, IMG_HEIGHT))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array /= 255.0

    prediction = model.predict(img_array)
    predicted_class_index = np.argmax(prediction, axis=1)[0]
    predicted_class_label = class_labels[predicted_class_index]
    confidence = np.max(prediction)

    return predicted_class_label, confidence

def main():
    """Main function to load model and make prediction."""
    parser = argparse.ArgumentParser(description='Predict the class of a chest X-ray image.')
    parser.add_argument('--image', type=str, required=True, help='Path to the image file.')
    args = parser.parse_args()

    # --- Load Model ---
    print(f"Loading model from {MODEL_PATH}")
    try:
        model = tf.keras.models.load_model(MODEL_PATH)
    except IOError:
        print(f"Error: Model file not found at {MODEL_PATH}. Please train the model first by running train.py.")
        return

    # --- Define Class Labels (must match the training order) ---
    # This is based on the alphabetical order of the subdirectories in train/
    class_labels = ['normal', 'pneumonia', 'tuberculosis']

    # --- Make Prediction ---
    try:
        predicted_class, confidence = predict_image(model, args.image, class_labels)
        print(f"\nPrediction for image: {args.image}")
        print(f"  - Predicted Class: {predicted_class}")
        print(f"  - Confidence: {confidence:.2%}")
    except FileNotFoundError:
        print(f"Error: Image file not found at {args.image}")

if __name__ == '__main__':
    main()
