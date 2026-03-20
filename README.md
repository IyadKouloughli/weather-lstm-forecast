# LSTM Weather Forecaster: Deep Learning for Temperature Prediction

A professional Deep Learning solution for time-series temperature forecasting using **Long Short-Term Memory (LSTM)** neural networks. This project leverages historical hourly weather data to predict future temperatures, demonstrating the power of Recurrent Neural Networks (RNNs) in capturing long-term temporal dependencies.

## Project Overview

Weather forecasting is a classic time-series challenge. This repository provides a complete, end-to-end pipeline—from raw data ingestion and feature engineering to model training and performance evaluation.

**Key Highlights:**
- **Robust Preprocessing:** Automated handling of missing values, timezone normalization, and hourly resampling with interpolation.
- **Advanced Feature Engineering:** Creation of 24-hour lag features, rolling statistics, and cyclical encoding for temporal features.
- **Stacked LSTM Architecture:** A sophisticated neural network design using multiple LSTM layers and dropout for better generalization.
- **Data Integrity:** Strict chronological splitting (70/15/15) to ensure zero data leakage during training and validation.

## Repository Structure

- `LSTM.ipynb`: Comprehensive Jupyter Notebook documenting the entire research and development process.
- `weatherHistory.csv`: (Required) Historical dataset containing hourly weather observations.
- `lstm_model/`: Directory containing the saved weights (`weather_lstm.h5`) and data scalers.

## Getting Started

### Prerequisites

```bash
pip install pandas numpy matplotlib seaborn tensorflow scikit-learn joblib
```

### Usage

1.  **Clone the Repository:**
    ```bash
    git clone https://github.com/IyadKouloughli/weather-lstm-forecast
    cd weather-lstm-forecast
    ```

2.  **Run the Notebook:**
    ```bash
    jupyter notebook LSTM.ipynb
    ```

## Model Architecture

The deep learning model is built using a sequential architecture:
1.  **LSTM Layer (64 units):** Captures high-level temporal patterns with `return_sequences=True`.
2.  **Dropout (0.2):** Regularization layer to prevent overfitting.
3.  **LSTM Layer (32 units):** Refines patterns into a single temporal context.
4.  **Dropout (0.2):** Secondary regularization.
5.  **Dense Layer (16 units):** Non-linear feature extraction via ReLU activation.
6.  **Output Layer (1 unit):** Linear activation for continuous temperature prediction.

## Performance & Visualization

The model is evaluated using **Mean Absolute Error (MAE)** and **Root Mean Squared Error (RMSE)**. 

### Training Progress
*Visual feedback of loss curves ensures the model is learning effectively without overfitting.*

### Reality vs. Prediction
*The project includes high-resolution plots comparing the model's forecasts against actual historical observations for the test period.*