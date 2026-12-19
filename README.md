# Handwritten Letter Recognition

A handwritten lowercase letter recognition project based on a Multilayer Perceptron (MLP) implemented from scratch using Python and NumPy.

## Project Overview

The goal of this project is to classify handwritten lowercase letters from images using a neural network.

The MLP is implemented from scratch, without using deep learning frameworks such as PyTorch or TensorFlow. Forward propagation, backpropagation, gradient computation and weight updates are all implemented using NumPy.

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

The project uses the **EMNIST Lowercase** dataset, containing handwritten lowercase letters from a to z.

Images are represented as 28 × 28 grayscale images and normalized before being fed into the network.

The dataset files are not included in this repository. The following prepared files are required:

- `data/dataset_prepared.npz`: training and validation data.
- `data/emnist_lowercase_test_final.npz`: test data.

These files must be obtained and prepared separately before running the training or evaluation scripts.

## Pre-trained Weights

The repository includes the trained model weights:

- `data/updated_weights.npz`

These weights allow the model to be loaded without training it from scratch.

The training script can also initialize a new model or continue training from previously saved weights.

## Results

The model achieved approximately **92% validation accuracy** during training.

The following plots show the training process and model performance.

### Training Loss

![Training Loss](images/training_loss.png)

### Training Accuracy

![Training Accuracy](images/training_accuracy.png)

### Normalized Confusion Matrix

![Confusion Matrix](images/confusion_matrix.png)

### Example Prediction

![Example Prediction](images/letter_prediction.png)

The `predict.py` script allows the user to:
- Evaluate model accuracy on the test set.
- Display predictions for randomly selected test images.
- Visualize the normalized confusion matrix.

## Project Structure

```text
Handwritten-Letter-Recognition-/
│
├── dataset.py
├── neural_network.py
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
git clone https://github.com/max2005-mp4/Handwritten-Letter-Recognition-.git
cd Handwritten-Letter-Recognition-
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

Make sure the required dataset files are available in the `data/` directory.

## Usage

### Training

Run:

```bash
python train.py
```

The script trains the network and saves the weights whenever a new best validation accuracy is achieved.

### Prediction and Evaluation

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

## License

The project's original source code is released under the MIT License.

The EMNIST dataset is subject to its own licensing terms. Please refer to the original dataset terms before downloading, modifying or redistributing it.
