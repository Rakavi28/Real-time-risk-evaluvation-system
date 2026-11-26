"""Preprocessing, anomaly detection, classification, and forecasting pipeline."""

import argparse
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, MinMaxScaler, StandardScaler
from sklearn.svm import OneClassSVM, SVC
from tensorflow.keras.layers import Dense, GRU, LSTM
from tensorflow.keras.models import Sequential
from xgboost import XGBClassifier, XGBRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import PROJECT_ROOT, categorize_aqi, get_mongo_collection  # noqa: E402

OUTPUTS_DIR = PROJECT_ROOT / "outputs"


def load_air_quality_dataframe() -> pd.DataFrame:
    """Load and clean AQI time-series records from MongoDB Atlas."""
    collection = get_mongo_collection()
    records = list(collection.find({}, {"_id": 0, "timestamp": 1, "aqi": 1, "city": 1, "dominentpol": 1}))
    if not records:
        raise ValueError("No records found in MongoDB collection. Run src/ingest.py first.")

    df = pd.DataFrame(records)
    df["aqi"] = pd.to_numeric(df["aqi"], errors="coerce")
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce", utc=True)
    df = df.dropna(subset=["aqi", "timestamp"]).sort_values("timestamp").reset_index(drop=True)
    df["aqi_category"] = df["aqi"].apply(categorize_aqi)
    return df


def save_or_show_plot(fig_name: str, show_plots: bool) -> None:
    """Save figure to outputs/ and optionally display it interactively."""
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUTPUTS_DIR / fig_name
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    print(f"Saved plot: {out_path}")
    if show_plots:
        plt.show()
    plt.close()


def run_anomaly_detection(df: pd.DataFrame, show_plots: bool) -> pd.DataFrame:
    """Detect AQI anomalies using One-Class SVM."""
    scaler = MinMaxScaler()
    values = scaler.fit_transform(df[["aqi"]])
    oc_svm = OneClassSVM(kernel="rbf", nu=0.05, gamma=0.1)
    df = df.copy()
    df["anomaly"] = oc_svm.fit_predict(values)

    anomalies = df[df["anomaly"] == -1]
    print(f"\n[Anomaly Detection] Detected {len(anomalies)} anomalies out of {len(df)} records.")

    plt.figure(figsize=(10, 5))
    plt.plot(df["timestamp"], df["aqi"], label="AQI", color="skyblue")
    plt.scatter(anomalies["timestamp"], anomalies["aqi"], color="red", label="Anomaly", s=45)
    plt.title("AQI Anomaly Detection (One-Class SVM)")
    plt.xlabel("Timestamp")
    plt.ylabel("AQI")
    plt.legend()
    save_or_show_plot("svm_anomalies.png", show_plots)
    return df


def run_classification(df: pd.DataFrame, show_plots: bool) -> None:
    """Train and evaluate SVM, Random Forest, and XGBoost AQI classifiers."""
    print("\n--- AQI Risk Classification ---")
    category_counts = df["aqi_category"].value_counts()

    plt.figure(figsize=(6, 6))
    plt.pie(
        category_counts,
        labels=category_counts.index,
        autopct="%1.1f%%",
        startangle=90,
        colors=sns.color_palette("Set2"),
    )
    plt.title("AQI Category Distribution")
    save_or_show_plot("aqi_category_distribution.png", show_plots)

    if df["aqi_category"].nunique() < 2:
        print("Skipping multi-class classification: need at least 2 distinct AQI categories in data.")
        return

    df_cls = df.copy()
    df_cls["hour"] = df_cls["timestamp"].dt.hour
    df_cls["day"] = df_cls["timestamp"].dt.day
    df_cls["month"] = df_cls["timestamp"].dt.month
    df_cls["prev_aqi"] = df_cls["aqi"].shift(1)
    df_cls = df_cls.dropna(subset=["prev_aqi"])

    if df_cls["aqi_category"].nunique() < 2 or len(df_cls) < 10:
        print("Skipping classification: insufficient samples or classes after lag feature creation.")
        return

    features = ["prev_aqi", "hour", "day", "month"]
    X = df_cls[features].values
    le = LabelEncoder()
    y = le.fit_transform(df_cls["aqi_category"])

    stratify = y if np.min(np.bincount(y)) >= 2 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=stratify
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    models = {
        "SVM": (SVC(kernel="rbf", random_state=42), X_train_scaled, X_test_scaled),
        "RandomForest": (RandomForestClassifier(n_estimators=100, random_state=42), X_train, X_test),
        "XGBoost": (XGBClassifier(n_estimators=200, learning_rate=0.05, random_state=42), X_train, X_test),
    }

    for name, (clf, x_tr, x_te) in models.items():
        clf.fit(x_tr, y_train)
        preds = clf.predict(x_te)
        acc = accuracy_score(y_test, preds)
        print(f"\n[{name}] Accuracy: {acc:.4f}")
        present_labels = np.unique(np.concatenate([y_test, preds]))
        target_names = [le.classes_[idx] for idx in present_labels]
        print(classification_report(y_test, preds, labels=present_labels, target_names=target_names, zero_division=0))

        if name == "RandomForest":
            cm = confusion_matrix(y_test, preds, labels=present_labels)
            disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=target_names)
            disp.plot(cmap="Blues", values_format="d")
            plt.title("Random Forest Confusion Matrix")
            save_or_show_plot("rf_confusion_matrix.png", show_plots)


def create_sequences(values: np.ndarray, seq_length: int) -> tuple[np.ndarray, np.ndarray]:
    """Create sliding-window sequences for recurrent neural network training."""
    xs, ys = [], []
    for idx in range(len(values) - seq_length):
        xs.append(values[idx : idx + seq_length])
        ys.append(values[idx + seq_length])
    return np.array(xs), np.array(ys)


def build_rnn_model(cell_type: str, seq_length: int) -> Sequential:
    """Build an LSTM or GRU sequence forecasting model."""
    layer_cls = LSTM if cell_type.upper() == "LSTM" else GRU
    model = Sequential(
        [
            layer_cls(64, return_sequences=True, input_shape=(seq_length, 1)),
            layer_cls(32),
            Dense(1),
        ]
    )
    model.compile(optimizer="adam", loss="mse")
    return model


def print_regression_metrics(name: str, y_true: np.ndarray, y_pred: np.ndarray) -> None:
    """Print MAE, RMSE, and R2 score for a forecasting model."""
    mae = mean_absolute_error(y_true, y_pred)
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = r2_score(y_true, y_pred)
    print(f"[{name}] MAE: {mae:.4f} | RMSE: {rmse:.4f} | R2: {r2:.4f}")


def run_forecasting(df: pd.DataFrame, seq_length: int, epochs: int, show_plots: bool) -> None:
    """Train and evaluate RF, XGBoost, LSTM, and GRU AQI forecasting models."""
    print("\n--- AQI Time-Series Forecasting ---")

    # 1. Tabular lag + calendar models
    df_reg = df.copy()
    df_reg["hour"] = df_reg["timestamp"].dt.hour
    df_reg["day"] = df_reg["timestamp"].dt.day
    df_reg["month"] = df_reg["timestamp"].dt.month
    df_reg["prev_aqi"] = df_reg["aqi"].shift(1)
    df_reg = df_reg.dropna(subset=["prev_aqi"])

    if len(df_reg) >= 10:
        X_tab = df_reg[["prev_aqi", "hour", "day", "month"]]
        y_tab = df_reg["aqi"]
        X_tr, X_te, y_tr, y_te = train_test_split(X_tab, y_tab, test_size=0.2, shuffle=False)

        rf_reg = RandomForestRegressor(n_estimators=100, random_state=42)
        rf_reg.fit(X_tr, y_tr)
        print_regression_metrics("RandomForestRegressor", y_te.values, rf_reg.predict(X_te))

        xgb_reg = XGBRegressor(n_estimators=200, learning_rate=0.05, random_state=42)
        xgb_reg.fit(X_tr, y_tr)
        print_regression_metrics("XGBRegressor", y_te.values, xgb_reg.predict(X_te))

    # 2. Sequence deep learning models (LSTM & GRU)
    if len(df) < seq_length + 10:
        print(f"Skipping LSTM/GRU: need at least {seq_length + 10} records (found {len(df)}).")
        return

    scaler = MinMaxScaler()
    scaled_aqi = scaler.fit_transform(df[["aqi"]]).flatten()
    X_seq, y_seq = create_sequences(scaled_aqi, seq_length)
    X_seq = X_seq.reshape((X_seq.shape[0], X_seq.shape[1], 1))

    split_idx = int(len(X_seq) * 0.8)
    X_train, X_test = X_seq[:split_idx], X_seq[split_idx:]
    y_train, y_test = y_seq[:split_idx], y_seq[split_idx:]

    y_test_inv = scaler.inverse_transform(y_test.reshape(-1, 1)).flatten()

    for cell_type in ("LSTM", "GRU"):
        model = build_rnn_model(cell_type, seq_length)
        model.fit(X_train, y_train, epochs=epochs, batch_size=16, verbose=0)
        preds_scaled = model.predict(X_test, verbose=0)
        preds_inv = scaler.inverse_transform(preds_scaled).flatten()
        print_regression_metrics(cell_type, y_test_inv, preds_inv)

        if cell_type == "GRU":
            plt.figure(figsize=(10, 5))
            plt.plot(y_test_inv, label="Actual AQI", linewidth=2)
            plt.plot(preds_inv, label="Predicted AQI (GRU)", linestyle="--", linewidth=2)
            plt.title("AQI Forecasting using GRU (Test Split)")
            plt.xlabel("Time Steps")
            plt.ylabel("AQI Level")
            plt.legend()
            plt.grid(True, alpha=0.3)
            save_or_show_plot("gru_forecast.png", show_plots)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate AQI anomaly, classification, and forecasting models.")
    parser.add_argument("--seq-length", type=int, default=10, help="Sequence window length for LSTM/GRU.")
    parser.add_argument("--epochs", type=int, default=20, help="Training epochs for LSTM/GRU.")
    parser.add_argument("--show-plots", action="store_true", help="Display plots interactively in addition to saving.")
    args = parser.parse_args()

    df = load_air_quality_dataframe()
    print(f"Loaded {len(df)} records from MongoDB Atlas.")
    df = run_anomaly_detection(df, args.show_plots)
    run_classification(df, args.show_plots)
    run_forecasting(df, seq_length=args.seq_length, epochs=args.epochs, show_plots=args.show_plots)


if __name__ == "__main__":
    main()
