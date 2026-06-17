# Neural Network from Scratch using NumPy

## Overview

This project demonstrates the implementation of an Artificial Neural Network (ANN) from scratch using NumPy. The objective was to understand the mathematical foundations of neural networks by implementing forward propagation, backpropagation, gradient descent, and loss computation without relying on deep learning frameworks.

The network was evaluated on the Pima Indians Diabetes Dataset and compared against a Keras Sequential model.

---

## Project Goals

* Build a Neural Network from scratch using only NumPy.
* Understand Forward Propagation and Backpropagation mathematically.
* Implement Gradient Descent optimization manually.
* Explore the impact of different activation functions.
* Compare a custom implementation against a Keras Sequential model.
* Visualize learning behaviour using loss curves and confusion matrices.

---

## Features

* Fully Connected Neural Network implemented with NumPy
* Mini-Batch Gradient Descent
* Forward Propagation
* Backpropagation
* Cross-Entropy Loss
* Softmax Output Layer
* Configurable Hidden Layer Size
* Multiple Activation Functions
* Multi-Class Classification Support
* Performance Comparison with Keras Sequential API
* Visualization of Training and Evaluation Metrics

---

## Network Architecture

The custom implementation is intentionally constrained to:

* **One Hidden Layer**
* **One Output Layer**

Although the architecture is limited to a single hidden layer, it is generalized to support:

* Any number of input features
* Any number of hidden neurons
* Binary classification
* Multi-class classification through Softmax activation
* Different activation functions

The focus of this project is understanding the mechanics of neural networks rather than building a fully configurable deep learning framework.

---

## Project Structure

```text
Binary_Classifier/
│
├── data/
│   └── diabetes.csv
│
├── notebooks/
│   ├── 01_data_preparation.ipynb
│   ├── 02_numpy_ann.ipynb
│   ├── 03_keras_ann.ipynb
│   └── 04_activation_function_analysis.ipynb
│
├── src/
│   ├── __init__.py
│   ├── activations.py
│   ├── network.py
│   └── utils.py
│
├── plots/
│
├── requirements.txt
└── README.md
```

---

## Dataset

This project uses the **Pima Indians Diabetes Dataset**, a binary classification dataset used to predict whether a patient is diabetic based on several medical measurements.

### Features

* Pregnancies
* Glucose
* Blood Pressure
* Skin Thickness
* Insulin
* BMI
* Diabetes Pedigree Function
* Age

### Target

* 0 → Non-Diabetic
* 1 → Diabetic

---

## Custom Neural Network Implementation

The custom ANN includes:

* Weight Initialization
* Bias Initialization
* ReLU / Sigmoid / Tanh / Leaky ReLU Activations
* Softmax Output Layer
* Cross-Entropy Loss
* Forward Propagation
* Backpropagation
* Mini-Batch Gradient Descent

Implemented entirely using NumPy without external deep learning libraries.

---

## Keras Implementation

For comparison, the same classification task was implemented using TensorFlow/Keras' Sequential API.

This provides a benchmark against a production-grade deep learning framework and validates the correctness of the custom implementation.

---

## Model Performance Comparison

| Model                       | Test Accuracy |
| --------------------------- | ------------: |
| Keras Sequential Model      |        77.92% |
| Custom NumPy Neural Network |        77.92% |

The custom implementation achieved performance comparable to the Keras implementation while providing complete transparency into the learning process.

---

## Activation Function Analysis

An additional notebook explores the effect of different activation functions on model performance.

### Activation Function Comparison

| Activation Function       | Accuracy |
| ------------------------- | -------- |
| ReLU                      | 79.22 %   |
| Leaky ReLU                | 78.52 %   |
| Sigmoid                   | 76.62 %   |
| Tanh                      | 77.92 %   |
| Relu SGD (Baseline Experiment) | 74.02 %   |

The activation function analysis notebook investigates how different non-linearities affect convergence behaviour and classification performance.

---

## Visualizations

The project includes:

### Training Analysis

* Training Loss Curves
* Activation Function Visualizations

### Model Evaluation

* Confusion Matrices
* Accuracy Comparison Charts

### Activation Function Experiments

* ReLU Analysis
* Leaky ReLU Analysis
* Sigmoid Analysis
* Tanh Analysis

---

## Installation

Clone the repository:

```bash
git clone https://github.com/shivansh0209/neural-network-from-scratch.git
cd neural-network-from-scratch
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## Usage

### 1. Data Preparation

Run:

```text
01_data_preparation.ipynb
```

This notebook performs:

* Dataset loading
* Feature scaling
* Train/Test split
* Data preprocessing

### 2. Train Custom ANN

Run:

```text
02_numpy_ann.ipynb
```

This notebook:

* Trains the NumPy implementation
* Evaluates classification performance
* Generates loss curves and confusion matrices

### 3. Train Keras ANN

Run:

```text
03_keras_ann.ipynb
```

This notebook:

* Implements the same task using Keras Sequential
* Evaluates performance
* Generates training curves and confusion matrices

### 4. Activation Function Analysis

Run:

```text
04_activation_function_analysis.ipynb
```

This notebook compares:

* ReLU
* Leaky ReLU
* Sigmoid
* Tanh

and evaluates their effect on model performance.

### 5. Gradient Desecnt analysis

Run:

```text
05_batch_and_stochastic_gd.ipynb
```

It compares:
* Pure SGD Gradient Descent
* Mini-Batch Gradient Descent
* Batch Gradient Descent

and evaluates their effect on model performance.

---

## Learning Outcomes

Through this project, the following concepts were implemented and explored:

* Neural Network Architecture
* Weight and Bias Initialization
* Forward Propagation
* Backpropagation
* Cross-Entropy Loss
* Softmax Classification
* Activation Functions
* Mini-Batch Gradient Descent
* Model Evaluation Metrics
* Neural Networks with NumPy
* Comparison with Keras/TensorFlow

This project serves as a bridge between the mathematical foundations of neural networks and their practical implementation in modern deep learning frameworks.
