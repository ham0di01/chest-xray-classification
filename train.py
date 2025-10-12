

import tensorflow as tf


# --- Constants ---
IMG_WIDTH, IMG_HEIGHT = 224, 224
BATCH_SIZE = 32
EPOCHS = 10
TRAIN_DIR = 'train'
VAL_DIR = 'val'
MODEL_SAVE_PATH = 'chest_xray_model.h5'

def build_model(input_shape, num_classes):
    """
    Builds a simple CNN model for image classification.
    """
    model = tf.keras.models.Sequential([
        tf.keras.layers.Conv2D(32, (3, 3), activation='relu', input_shape=input_shape),
        tf.keras.layers.MaxPooling2D(2, 2),
        
        tf.keras.layers.Conv2D(64, (3, 3), activation='relu'),
        tf.keras.layers.MaxPooling2D(2, 2),
        
        tf.keras.layers.Conv2D(128, (3, 3), activation='relu'),
        tf.keras.layers.MaxPooling2D(2, 2),
        
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(512, activation='relu'),
        tf.keras.layers.Dropout(0.5),
        tf.keras.layers.Dense(num_classes, activation='softmax')
    ])
    
    model.compile(optimizer='adam',
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])
    return model

def main():
    """Main function to train the model."""
    # --- Data Loading ---
    train_dataset = tf.keras.utils.image_dataset_from_directory(
        TRAIN_DIR,
        labels='inferred',
        label_mode='categorical',
        image_size=(IMG_WIDTH, IMG_HEIGHT),
        batch_size=BATCH_SIZE,
        shuffle=True,
        seed=123
    )

    validation_dataset = tf.keras.utils.image_dataset_from_directory(
        VAL_DIR,
        labels='inferred',
        label_mode='categorical',
        image_size=(IMG_WIDTH, IMG_HEIGHT),
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    class_names = train_dataset.class_names
    num_classes = len(class_names)

    # --- Data Augmentation ---
    data_augmentation = tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal"),
        tf.keras.layers.RandomRotation(0.1),
        tf.keras.layers.RandomZoom(0.1),
    ])

    # --- Preprocessing and Performance Optimization ---
    def preprocess(image, label):
        image = tf.cast(image, tf.float32) / 255.0
        return image, label

    train_dataset = train_dataset.map(preprocess).map(lambda x, y: (data_augmentation(x, training=True), y)).prefetch(buffer_size=tf.data.AUTOTUNE)
    validation_dataset = validation_dataset.map(preprocess).prefetch(buffer_size=tf.data.AUTOTUNE)

    
    model = build_model((IMG_WIDTH, IMG_HEIGHT, 3), num_classes)
    
    print("Starting model training...")
    history = model.fit(
        train_dataset,
        epochs=EPOCHS,
        validation_data=validation_dataset
    )
    
    # --- Save the Model ---
    print(f"Training complete. Saving model to {MODEL_SAVE_PATH}")
    model.save(MODEL_SAVE_PATH)

if __name__ == '__main__':
    main()
