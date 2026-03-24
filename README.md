# MNIST Digit Classifier Portfolio Project

This project is a GitHub-ready deep learning portfolio project for handwritten digit recognition using the MNIST dataset.

## Project overview

The project builds and compares two deep learning approaches:

- **ANN baseline** using fully connected layers
- **CNN improved model** using convolution and pooling layers

The CNN performs better for image classification because it preserves spatial features in the handwritten digits.

## Features

- Loads and preprocesses the MNIST dataset
- Trains an ANN baseline model
- Trains an improved CNN model
- Uses validation split and early stopping
- Plots training accuracy and loss
- Evaluates performance with:
  - test accuracy
  - confusion matrix
  - classification report
- Displays incorrect predictions
- Saves the trained model
- Includes a simple Streamlit app for prediction on uploaded images

## Project structure

```text
mnist-digit-classifier/
├── MNIST_ANN_Upgraded_Portfolio.ipynb
├── app.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation

Create and activate a virtual environment, then install dependencies:

```bash
pip install -r requirements.txt
```

## Run the notebook

Open:

```bash
MNIST_ANN_Upgraded_Portfolio.ipynb
```

Run all cells to train the models and generate results.

## Run the Streamlit app

```bash
streamlit run app.py
```

## Example portfolio description

**Handwritten Digit Recognition using ANN and CNN**

- Built and compared a baseline Artificial Neural Network and an improved Convolutional Neural Network for image classification
- Preprocessed grayscale image data and created an inference pipeline for custom handwritten digit images
- Evaluated models using accuracy, confusion matrix, classification report, and wrong prediction analysis
- Saved the trained model and created a simple Streamlit app for interactive digit prediction

## Suggested GitHub tags

`python` `tensorflow` `keras` `deep-learning` `computer-vision` `mnist` `streamlit` `machine-learning`

## Future improvements

- Add data augmentation
- Test on EMNIST or custom handwritten data
- Deploy the Streamlit app online
- Add Docker support
