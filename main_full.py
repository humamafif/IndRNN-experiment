import numpy as np
import time
import random
import pandas as pd
import os

from src.indrnn import IndRNNModel
from src.min_max_scaler import MinMaxScaler
from src.evaluation import calculate_rmse, calculate_mape, calculate_da
from src.preprocessing import create_sliding_window, split_data
from utils.visualizer import IndRNNVisualizer

# ======================================================
# FIXED TRAINING SETTINGS (TIDAK DIUBAH)
# ======================================================
EPOCHS = 1000
BATCH_SIZE = 32
LEARNING_RATE = 0.001
SEED = 42

DATA_PATH = "data/BRIS_2020_2025.csv"
BASE_RESULTS_DIR = "final_results_single_step"

# ======================================================
# MODEL CONFIGURATIONS (A–D, 70:30 & 80:20)
# ======================================================
CONFIGS = [

    # ===================== RELU =====================
    {'name': 'ModelA_RELU_7030', 'activation': 'relu', 'hidden_size': 64,  'window_size': 5,  'train_ratio': 0.7},
    {'name': 'ModelA_RELU_8020', 'activation': 'relu', 'hidden_size': 64,  'window_size': 5,  'train_ratio': 0.8},

    {'name': 'ModelB_RELU_7030', 'activation': 'relu', 'hidden_size': 128, 'window_size': 5,  'train_ratio': 0.7},
    {'name': 'ModelB_RELU_8020', 'activation': 'relu', 'hidden_size': 128, 'window_size': 5,  'train_ratio': 0.8},

    {'name': 'ModelC_RELU_7030', 'activation': 'relu', 'hidden_size': 64,  'window_size': 10, 'train_ratio': 0.7},
    {'name': 'ModelC_RELU_8020', 'activation': 'relu', 'hidden_size': 64,  'window_size': 10, 'train_ratio': 0.8},

    {'name': 'ModelD_RELU_7030', 'activation': 'relu', 'hidden_size': 128, 'window_size': 10, 'train_ratio': 0.7},
    {'name': 'ModelD_RELU_8020', 'activation': 'relu', 'hidden_size': 128, 'window_size': 10, 'train_ratio': 0.8},

    # ===================== PRELU =====================
    {'name': 'ModelA_PRELU_7030', 'activation': 'prelu', 'hidden_size': 64,  'window_size': 5,  'train_ratio': 0.7},
    {'name': 'ModelA_PRELU_8020', 'activation': 'prelu', 'hidden_size': 64,  'window_size': 5,  'train_ratio': 0.8},

    {'name': 'ModelB_PRELU_7030', 'activation': 'prelu', 'hidden_size': 128, 'window_size': 5,  'train_ratio': 0.7},
    {'name': 'ModelB_PRELU_8020', 'activation': 'prelu', 'hidden_size': 128, 'window_size': 5,  'train_ratio': 0.8},

    {'name': 'ModelC_PRELU_7030', 'activation': 'prelu', 'hidden_size': 64,  'window_size': 10, 'train_ratio': 0.7},
    {'name': 'ModelC_PRELU_8020', 'activation': 'prelu', 'hidden_size': 64,  'window_size': 10, 'train_ratio': 0.8},

    {'name': 'ModelD_PRELU_7030', 'activation': 'prelu', 'hidden_size': 128, 'window_size': 10, 'train_ratio': 0.7},
    {'name': 'ModelD_PRELU_8020', 'activation': 'prelu', 'hidden_size': 128, 'window_size': 10, 'train_ratio': 0.8},

    # ===================== ELU =====================
    {'name': 'ModelA_ELU_7030', 'activation': 'elu', 'hidden_size': 64,  'window_size': 5,  'train_ratio': 0.7},
    {'name': 'ModelA_ELU_8020', 'activation': 'elu', 'hidden_size': 64,  'window_size': 5,  'train_ratio': 0.8},

    {'name': 'ModelB_ELU_7030', 'activation': 'elu', 'hidden_size': 128, 'window_size': 5,  'train_ratio': 0.7},
    {'name': 'ModelB_ELU_8020', 'activation': 'elu', 'hidden_size': 128, 'window_size': 5,  'train_ratio': 0.8},

    {'name': 'ModelC_ELU_7030', 'activation': 'elu', 'hidden_size': 64,  'window_size': 10, 'train_ratio': 0.7},
    {'name': 'ModelC_ELU_8020', 'activation': 'elu', 'hidden_size': 64,  'window_size': 10, 'train_ratio': 0.8},

    {'name': 'ModelD_ELU_7030', 'activation': 'elu', 'hidden_size': 128, 'window_size': 10, 'train_ratio': 0.7},
    {'name': 'ModelD_ELU_8020', 'activation': 'elu', 'hidden_size': 128, 'window_size': 10, 'train_ratio': 0.8},

    # ===================== TANH =====================
    {'name': 'ModelA_TANH_7030', 'activation': 'tanh', 'hidden_size': 64,  'window_size': 5,  'train_ratio': 0.7},
    {'name': 'ModelA_TANH_8020', 'activation': 'tanh', 'hidden_size': 64,  'window_size': 5,  'train_ratio': 0.8},

    {'name': 'ModelB_TANH_7030', 'activation': 'tanh', 'hidden_size': 128, 'window_size': 5,  'train_ratio': 0.7},
    {'name': 'ModelB_TANH_8020', 'activation': 'tanh', 'hidden_size': 128, 'window_size': 5,  'train_ratio': 0.8},

    {'name': 'ModelC_TANH_7030', 'activation': 'tanh', 'hidden_size': 64,  'window_size': 10, 'train_ratio': 0.7},
    {'name': 'ModelC_TANH_8020', 'activation': 'tanh', 'hidden_size': 64,  'window_size': 10, 'train_ratio': 0.8},

    {'name': 'ModelD_TANH_7030', 'activation': 'tanh', 'hidden_size': 128, 'window_size': 10, 'train_ratio': 0.7},
    {'name': 'ModelD_TANH_8020', 'activation': 'tanh', 'hidden_size': 128, 'window_size': 10, 'train_ratio': 0.8},
]


# ======================================================
# TRAINING FUNCTION
# ======================================================
def train_single_config(config, data):

    np.random.seed(SEED)
    random.seed(SEED)

    name = config['name']
    activation = config['activation']

    print("\n" + "=" * 70)
    print(f"TRAINING: {name}")
    print("=" * 70)

    model_group = name.split("_")[0]   # ModelA / ModelB / ...
    activation_dir = activation.upper()

    save_dir = os.path.join(BASE_RESULTS_DIR, activation_dir, model_group)
    os.makedirs(save_dir, exist_ok=True)

    start_time = time.time()

    # ===================== DATA SPLIT & SCALING =====================
    train_data, test_data = split_data(data, config['train_ratio'])

    scaler = MinMaxScaler()
    train_norm = scaler.fit_transform(train_data)
    test_norm = scaler.transform(test_data)

    # ===================== SLIDING WINDOW =====================
    X_train, y_train = create_sliding_window(train_norm, config['window_size'])
    X_test, y_test = create_sliding_window(test_norm, config['window_size'])

    print(f"Train samples: {len(X_train)} | Test samples: {len(X_test)}")

    # ===================== MODEL =====================
    model = IndRNNModel(
        hidden_size=config['hidden_size'],
        input_size=1,
        output_size=1,
        learning_rate=LEARNING_RATE,
        activation=activation
    )

    # ===================== TRAIN =====================
    model.fit(
        X_train, y_train,
        X_val=X_test, y_val=y_test,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        verbose=True
    )

    training_time = time.time() - start_time

    # ===================== EVALUATION =====================
    y_pred_test = model.predict(X_test)
    y_true = scaler.inverse_transform(y_test)
    y_pred = scaler.inverse_transform(y_pred_test)

    rmse = calculate_rmse(y_true, y_pred)
    mape = calculate_mape(y_true, y_pred)
    da = calculate_da(y_true, y_pred)

    print(f"RESULT → RMSE={rmse:.4f} | MAPE={mape:.2f}% | DA={da:.2f}%")

    # ===================== VISUALIZATION =====================
    viz = IndRNNVisualizer()

    viz.plot_loss_curves(
        model.train_losses,
        model.val_losses,
        save_path=f"{save_dir}/{name}_loss.png",
        show=False
    )

    viz.plot_predictions(
    y_true=y_true,
    y_pred=y_pred,
    rmse=rmse,
    mape=mape,
    title=f"{name} | Prediction vs Actual",
    save_path=f"{save_dir}/{name}_prediction.png",
    show=False
    )


    return {
        "config_name": name,
        "activation": activation,
        "hidden_size": config["hidden_size"],
        "window_size": config["window_size"],
        "train_ratio": config["train_ratio"],
        "rmse": rmse,
        "mape": mape,
        "da": da,
        "training_time": training_time
    }

# ======================================================
# MAIN
# ======================================================
if __name__ == "__main__":

    print("\n" + "=" * 70)
    print(" SINGLE-STEP INDRNN TRAINING ")
    print("=" * 70)

    df = pd.read_csv(DATA_PATH)
    data = df["Close"].values.astype(float)

    all_results = []

    for i, config in enumerate(CONFIGS, 1):
        print(f"\n[{i}/{len(CONFIGS)}]")
        result = train_single_config(config, data)
        all_results.append(result)

    df_results = pd.DataFrame(all_results)
    df_results.to_csv(f"{BASE_RESULTS_DIR}/GLOBAL_SUMMARY.csv", index=False)

    print("\nTRAINING COMPLETED.")
