import math
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, LSTM, Dropout
from tensorflow.keras.callbacks import EarlyStopping

# ── Configuration ─────────────────────────────────────────────
DATA_PATH = "data/stock_data.csv"   # Path to your CSV file
TARGET_SYMBOL = None                # Set e.g. "AAPL" or "RELIANCE.NS", or None for first symbol
FEATURES = ["close", "high", "low", "open"]
WINDOW = 60
EPOCHS = 30
BATCH_SIZE = 32
FORECAST_DAYS = 30

# 1. Load & Clean CSV (fixes KeyError: 'date')
def load_data(path, symbol=None):
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip().str.lower()

    # Auto-detect date column
    for alt in ["date", "datetime", "timestamp", "time"]:
        if alt in df.columns:
            df = df.rename(columns={alt: "date"})
            break

    if "date" not in df.columns:
        raise ValueError(f"No date column found. Columns: {list(df.columns)}")

    df["date"] = pd.to_datetime(df["date"], utc=True, errors="coerce")
    df = df.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)

    # Filter by symbol if the column exists
    if "symbol" in df.columns:
        chosen = symbol if symbol else sorted(df["symbol"].unique())[0]
        df = df[df["symbol"] == chosen].copy().reset_index(drop=True)
        print(f"Selected symbol: {chosen} ({len(df)} rows)")
    else:
        print(f"Loaded {len(df)} rows (no 'symbol' column found)")

    avail = [c for c in FEATURES if c in df.columns]
    if "close" not in avail:
        raise ValueError(f"'close' column is required. Found: {list(df.columns)}")

    return df, avail

# 2. Create 60-day sliding windows
def create_sequences(values, window_size=60):
    X, y = [], []
    for i in range(len(values) - window_size):
        X.append(values[i : i + window_size])
        y.append(values[i + window_size])
    return np.array(X), np.array(y)

# 3. Build LSTM Model (exact LSTM1 architecture from your app.py)
def build_lstm1(window, n_features):
    model = Sequential([
        LSTM(100, return_sequences=True, input_shape=(window, n_features)),
        Dropout(0.2),
        LSTM(100, return_sequences=False),
        Dropout(0.2),
        Dense(n_features),
    ])
    model.compile(optimizer="adam", loss="mean_squared_error", metrics=["mean_absolute_error"])
    return model

# 4. Run End-to-End Training, Evaluation & Future Forecast
def main():
    df, avail = load_data(DATA_PATH, TARGET_SYMBOL)
    raw_values = df[avail].values.astype(np.float32)

    # Leak-free 80/20 split BEFORE fitting scaler
    train_size = int(len(raw_values) * 0.80)
    train_raw = raw_values[:train_size]
    test_raw = raw_values[train_size:]

    scaler = MinMaxScaler()
    train_scaled = scaler.fit_transform(train_raw)
    test_scaled = scaler.transform(test_raw)

    X_train, y_train = create_sequences(train_scaled, WINDOW)
    X_test, y_test = create_sequences(test_scaled, WINDOW)

    print(f"Features used: {avail}")
    print(f"Train samples: {len(X_train)} | Test samples: {len(X_test)}")

    model = build_lstm1(WINDOW, len(avail))
    es = EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True, verbose=1)

    model.fit(
        X_train, y_train,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        validation_data=(X_test, y_test),
        callbacks=[es],
        shuffle=False,
        verbose=1
    )

    # Evaluate on Test Set
    pred_scaled = model.predict(X_test, verbose=0)
    pred_prices = scaler.inverse_transform(pred_scaled)[:, 0]   # close is index 0
    actual_prices = scaler.inverse_transform(y_test)[:, 0]

    rmse = math.sqrt(mean_squared_error(actual_prices, pred_prices))
    mae = mean_absolute_error(actual_prices, pred_prices)
    r2 = r2_score(actual_prices, pred_prices)
    mape = np.mean(np.abs((actual_prices - pred_prices) / actual_prices)) * 100
    accuracy = 100 - mape

    print("\n--- Test Set Evaluation ---")
    print(f"Accuracy (100 - MAPE): {accuracy:.2f}%")
    print(f"RMSE                 : {rmse:.2f}")
    print(f"MAE                  : {mae:.2f}")
    print(f"R2 Score             : {r2:.4f}")

    # Forecast Next N Days using the final WINDOW days
    full_scaled = scaler.transform(raw_values)
    seq = full_scaled[-WINDOW:].reshape(1, WINDOW, len(avail))
    future_scaled = []

    for _ in range(FORECAST_DAYS):
        next_step = model.predict(seq, verbose=0)[0]
        future_scaled.append(next_step)
        seq = np.roll(seq, -1, axis=1)
        seq[0, -1, :] = next_step

    future_close = scaler.inverse_transform(np.array(future_scaled))[:, 0]
    future_dates = pd.date_range(
        start=df["date"].iloc[-1] + pd.Timedelta(days=1),
        periods=FORECAST_DAYS,
        freq="B"  # Business days
    )

    forecast_df = pd.DataFrame({
        "Date": future_dates.strftime("%Y-%m-%d"),
        "Predicted_Close": np.round(future_close, 2)
    })

    print(f"\n--- Next {FORECAST_DAYS}-Day Forecast ---")
    print(forecast_df.head(10).to_string(index=False))
    forecast_df.to_csv("future_forecast.csv", index=False)
    print("\nFull forecast saved to future_forecast.csv")

if __name__ == "__main__":
    main()
