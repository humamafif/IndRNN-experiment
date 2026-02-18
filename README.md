# Stock Price Prediction using Independently Recurrent Neural Networks (IndRNN)

[![Python Version](https://img.shields.io/badge/python-3.8%2B-blue)](https://www.python.org/)
[![Deep Learning](https://img.shields.io/badge/Deep%20Learning-IndRNN-orange)](https://arxiv.org/abs/1803.04831)

A comprehensive implementation of **Independently Recurrent Neural Networks (IndRNN)** to predict the stock prices of **Bank Syariah Indonesia (BRIS)**. This project explores various neural network configurations, including different activation functions and hyperparameters, to achieve the most accurate forecasting.

## 📌 Overview

Traditional RNNs often suffer from vanishing and exploding gradient problems. **IndRNN** addresses these issues by making neurons in the same layer independent of each other, allowing for deeper networks and better long-term dependency tracking. This project evaluates IndRNN's performance on the financial time-series data of BRIS for the 2020-2025 period.

## 🚀 Key Features

- **Custom IndRNN Implementation**: Built from scratch using NumPy for core logic and modular design.
- **Multiple Activations**: Supports `ReLU`, `PReLU`, `ELU`, and `Tanh`.
- **Flexible Configuration**: Easily adjust `hidden_size`, `window_size`, and `train_ratio`.
- **Comprehensive Evaluation**: Metrics include **RMSE** (Root Mean Square Error), **MAPE** (Mean Absolute Percentage Error), and **DA** (Directional Accuracy).
- **Automated Experimentation**: `main_full.py` script to run batch training across multiple model variants.
- **Rich Visualization**: Tools to generate loss curves, prediction plots, and performance heatmaps.

## 📁 Project Structure

```text
├── data/                       # Contains the BRIS stock price dataset
├── src/                        # Core model logic
│   ├── indrnn.py               # IndRNN layer and model definitions
│   ├── activation_function.py  # Implementation of ReLU, PReLU, ELU, Tanh
│   ├── optimizer.py            # Adam Optimizer from scratch
│   ├── preprocessing.py        # Sliding window and data splitting logic
│   ├── evaluation.py           # Metric calculations (RMSE, MAPE, DA)
│   └── min_max_scaler.py       # Data normalization utility
├── utils/                      # Helper utilities
│   └── visualizer.py           # Plotting loss and prediction graphs
├── final_results_single_step/  # Folder for generated plots and result logs
├── indrnn.ipynb                # Exploration and demonstration notebook
├── main_full.py                # Main script for automated batch experiments
└── requirements.txt            # Project dependencies
```

## 🛠️ Installation

1. **Clone the repository**:

   ```bash
   git clone https://github.com/yourusername/IndRNN-BRIS-Prediction.git
   cd IndRNN-BRIS-Prediction
   ```

2. **Create a virtual environment** (optional but recommended):

   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

## 📊 Usage

### Running Experiments

To train and evaluate all model configurations (A through D) with various activation functions:

```bash
python main_full.py
```

This will iterate through the predefined `CONFIGS` and save the results in the `final_results_single_step` directory.

### Interactive Exploration

Open the Jupyter Notebook to see a step-by-step breakdown of data loading, training, and visualization:

```bash
jupyter notebook indrnn.ipynb
```

## 📈 Evaluation Results

The models are evaluated based on their ability to predict the next day's "Close" price. Typical findings from the experiments:

- **Directional Accuracy (DA)**: Often reaches >50%, providing valuable insights into market trends.
- **Error Metrics**: RMSE and MAPE are used to fine-tune the window size and hidden layer capacity.

_(Optional: Add a table or bar chart screenshot here to showcase your best performing model!)_

## 🛠 Tech Stack

- **Language**: Python
- **Data Analysis**: Pandas, NumPy
- **Visualization**: Matplotlib, Seaborn
- **Deep Learning Theory**: Independently Recurrent Neural Networks

---

_Developed for research purposes in Financial Time Series Forecasting._
