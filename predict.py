
"""
Chest X-Ray Classification Prediction Script
"""

import tensorflow as tf
import numpy as np
import os
import argparse
from tensorflow.keras.preprocessing import image

# Configuration
IMG_WIDTH, IMG_HEIGHT = 224, 224
MODEL_PATH = 'chest_xray_model.h5'

def predict_image(model, img_path, class_labels):
    """Predict the class of a single image."""
    print(f"Processing image: {img_path}")
    
    # Load and preprocess image
    img = image.load_img(img_path, target_size=(IMG_WIDTH, IMG_HEIGHT))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = img_array / 255.0
    
    # Make prediction
    prediction = model.predict(img_array, verbose=0)
    predicted_class_index = np.argmax(prediction, axis=1)[0]
    predicted_class_label = class_labels[predicted_class_index]
    confidence = np.max(prediction)
    
    # Show probabilities
    print(f"  Prediction probabilities:")
    for i, class_name in enumerate(class_labels):
        prob = prediction[0][i]
        print(f"    {class_name}: {prob:.3f}")
    
    return predicted_class_label, confidence

def main():
    """Main prediction function."""
    parser = argparse.ArgumentParser(description='Predict chest X-ray image class.')
    parser.add_argument('--image', type=str, required=True, help='Path to image file.')
    args = parser.parse_args()

    print("=== Chest X-Ray Classification Prediction ===")
    
    # Check if files exist
    if not os.path.exists(args.image):
        print(f"Error: Image file not found at '{args.image}'")
        return
    
    if not os.path.exists(MODEL_PATH):
        print(f"Error: Model file '{MODEL_PATH}' not found!")
        print("Please train the model first by running: python train.py")
        return
    
    # Load model
    print(f"Loading model from '{MODEL_PATH}'...")
    model = tf.keras.models.load_model(MODEL_PATH)

    # Class labels (must match training order)
    class_labels = ['normal', 'pneumonia', 'tuberculosis']

    # Make prediction
    try:
        predicted_class, confidence = predict_image(model, args.image, class_labels)
        
        print(f"\nResults:")
        print(f"Image: {os.path.basename(args.image)}")
        print(f"Predicted: {predicted_class.upper()}")
        print(f"Confidence: {confidence:.2%}")
        
        if confidence < 0.6:
            print(f"\nNote: Low confidence prediction. Consider medical consultation.")
        
    except Exception as e:
        print(f"Error during prediction: {e}")

if __name__ == '__main__':
    main()
