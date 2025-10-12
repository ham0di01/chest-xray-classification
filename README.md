
# Chest X-Ray Classification

A deep learning model to classify chest X-ray images into three categories: Normal, Pneumonia, and Tuberculosis.

## Table of Contents

- [Installation](#installation)
- [Usage](#usage)
- [Dataset](#dataset)
- [Model Architecture](#model-architecture)
- [Results](#results)
- [Contributing](#contributing)
- [License](#license)

## Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/your-username/chest-xray-classification.git
   cd chest-xray-classification
   ```

2. Create and activate a virtual environment (recommended):
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   ```

3. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Dataset

Download the dataset from Kaggle: [Chest X-Ray Dataset](https://www.kaggle.com/datasets/muhammadrehan00/chest-xray-dataset/data)

## Usage

### Training the Model

To train the model, run the `train.py` script:

```bash
python train.py
```

### Evaluating the Model

To evaluate the trained model on the test set, run the `evaluate.py` script:

```bash
python evaluate.py
```

### Making Predictions

To make a prediction on a new image, use the `predict.py` script:

```bash
python predict.py --image /path/to/your/image.jpg
```

## Dataset

The dataset contains chest X-ray images organized into three classes: Normal, Pneumonia, and Tuberculosis. The data is automatically organized into `train`, `test`, and `val` directories by the download script, which are used for training, testing, and validation of the model, respectively.


## Model Architecture

The model is a Convolutional Neural Network (CNN) built from scratch using TensorFlow/Keras. The architecture consists of the following layers:

1.  **Four Convolutional Blocks:** Each block contains:
    *   A `Conv2D` layer with a `relu` activation function. The number of filters in the four blocks are 32, 64, 128, and 256, respectively.
    *   A `BatchNormalization` layer to stabilize and accelerate training.
    *   A `MaxPooling2D` layer to downsample the feature maps.

2.  **A Flatten Layer:** To convert the 2D feature maps into a 1D vector.

3.  **A Dense (Fully Connected) Layer:** With 512 units and a `relu` activation function.

4.  **A Dropout Layer:** With a rate of 0.5 to prevent overfitting.

5.  **A Final Dense Output Layer:** With 3 units (one for each class) and a `softmax` activation function to produce the final class probabilities.

## Results

Here are the performance metrics of the improved model on the test set:

### Classification Report

```
              precision    recall  f1-score   support

      normal       0.61      0.80      0.69       925
   pneumonia       0.80      0.95      0.87       580
tuberculosis       0.92      0.57      0.71      1064

    accuracy                           0.74      2569
   macro avg       0.77      0.77      0.75      2569
weighted avg       0.78      0.74      0.74      2569
```

### Confusion Matrix

```
[[736 138  51]
 [ 27 550   3]
 [452   2 610]]
```

## Contributing

Contributions are welcome! Please open an issue or submit a pull request.

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
