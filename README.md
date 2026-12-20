# Handwritten Letter Recognition

A handwritten lowercase letter recognition project based on a Multilayer Perceptron (MLP) implemented from scratch using Python and NumPy.

## Project Overview

The goal of this project is to classify handwritten lowercase letters from images using a neural network.

The MLP is implemented without using deep learning frameworks such as PyTorch or TensorFlow. Forward propagation, backpropagation, gradient computation and weight updates are all implemented using NumPy.

## Model Architecture

The network consists of:

- **Input layer:** 784 neurons (28 × 28 pixels)
- **First hidden layer:** 128 neurons
- **Second hidden layer:** 64 neurons
- **Output layer:** 26 neurons (letters a–z)

The hidden layers use the sigmoid activation function, while the output layer uses softmax to obtain class probabilities.

The model is trained using:
- Cross-entropy loss
- Backpropagation
- Gradient descent with mini-batches

## Dataset

The project uses the **EMNIST ByClass** dataset, from which only lowercase letters (a–z) are selected.

The original dataset is not included in this repository. It is automatically downloaded and processed by `dataset.py`.

The script:
- Downloads the original EMNIST ByClass training and test sets.
- Extracts lowercase letters.
- Corrects image orientation.
- Normalizes the images and converts labels to one-hot encoding.
- Splits the training data into training and validation sets (90/10).

After running the script, the following files are generated in the `data/` directory:

- `emnist_lowercase_train.npz`: filtered training images and labels.
- `emnist_lowercase_test.npz`: filtered test images and labels.
- `dataset_prepared.npz`: prepared training and validation data.
- `emnist_lowercase_test_final.npz`: prepared test data.

## Pre-trained Weights

Pre-trained model weights are provided in:

`data/updated_weights.npz`

These weights allow the model to be evaluated without training it from scratch, provided that the test dataset has been prepared.

## Results

The model achieved approximately **92% validation accuracy** during training.

The `predict.py` script allows the user to:
- Evaluate model accuracy on the test set.
- Display predictions for randomly selected test images.
- Visualize the normalized confusion matrix.

### Training Loss

![Training Loss](images/training_loss.png)

### Training Accuracy

![Training Accuracy](images/training_accuracy.png)

### Normalized Confusion Matrix

![Confusion Matrix](images/confusion_matrix.png)

### Example Prediction

![Letter Prediction](images/letter_prediction.png)

## Project Structure

```text
Handwritten-Letter-Recognition/
│
├── neural_network.py
├── dataset.py
├── train.py
├── predict.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── images/
│   ├── training_loss.png
│   ├── training_accuracy.png
│   ├── confusion_matrix.png
│   └── letter_prediction.png
│
└── data/
    └── updated_weights.npz
```

## Installation

Clone the repository:

```bash
git clone https://github.com/max2005-mp4/Handwritten-Letter-Recognition.git
cd Handwritten-Letter-Recognition
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

## Usage

### 1. Dataset Preparation

Run:

```bash
python dataset.py
```

The script automatically downloads the original EMNIST dataset and generates the required files in the `data/` directory.

### 2. Training

Run:

```bash
python train.py
```

The script allows you to load the provided pre-trained weights or initialize a new model. During training, the weights are saved whenever a new best validation accuracy is achieved.

### 3. Prediction and Evaluation

Run:

```bash
python predict.py
```

The interactive menu allows you to evaluate the model, inspect individual predictions and display the confusion matrix.

## Technologies

- Python
- NumPy
- Matplotlib
- Scikit-learn
- PyTorch
- Torchvision

## License

The project's original source code is released under the MIT License.

The EMNIST dataset is subject to its own licensing terms. The dataset files are not included in this repository. Users should refer to the original dataset terms before downloading, using or redistributing the data.
