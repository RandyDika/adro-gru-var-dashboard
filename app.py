"""Fixed 90:10 ADRO GRU dashboard using the local Colab output bundle."""
from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from flask import Flask, jsonify, redirect, render_template, request, session, url_for

BASE_DIR = Path(__file__).resolve().parent
MODEL_OUTPUT_DIR = BASE_DIR / "adro_gru_experiment_20261113_outputs"
DATA_PATH = MODEL_OUTPUT_DIR / "data" / "adro_usdidr.csv"
MODEL_CONFIG_PATH = MODEL_OUTPUT_DIR / "deployment" / "deployment_config.json"
MODEL_PATH = MODEL_OUTPUT_DIR / "deployment" / "model.keras"
INPUT_SCALER_PATH = MODEL_OUTPUT_DIR / "deployment" / "input_scaler.joblib"
TARGET_SCALER_PATH = MODEL_OUTPUT_DIR / "deployment" / "target_scaler.joblib"
MODEL_EVALUATION_PATH = MODEL_OUTPUT_DIR / "data" / "selected_models_summary.csv"
PREDICTIONS_PATH = MODEL_OUTPUT_DIR / "predictions" / "selected_S90_A_predictions.csv"
HISTORY_PATH = MODEL_OUTPUT_DIR / "histories" / "selected_S90_A_history.csv"
PREDICTIONS_B_PATH = MODEL_OUTPUT_DIR / "predictions" / "selected_S90_B_predictions.csv"
HISTORY_B_PATH = MODEL_OUTPUT_DIR / "histories" / "selected_S90_B_history.csv"
MODEL_B_PATH = MODEL_OUTPUT_DIR / "models" / "selected_S90_B.keras"
INPUT_SCALER_B_PATH = MODEL_OUTPUT_DIR / "scalers" / "selected_S90_B_input_scaler.joblib"
TARGET_SCALER_B_PATH = MODEL_OUTPUT_DIR / "scalers" / "selected_S90_B_target_scaler.joblib"

FIXED_TRAIN_PERCENT = 90
FIXED_TEST_PERCENT = 10
MAX_FORECAST_DAYS = 5

app = Flask(__name__)
app.secret_key = os.environ.get("FLASK_SECRET_KEY") or os.urandom(32)


def _load_app_data() -> dict:
    if not DATA_PATH.is_file():
        raise FileNotFoundError(
            f"Data penelitian tidak ditemukan: {DATA_PATH}. Letakkan folder "
            "adro_gru_experiment_20261113_outputs/data di dalam folder Project."
        )
    frame = pd.read_csv(DATA_PATH)
    required = {"Date", "ADRO_Close", "USDIDR_Close"}
    if not required.issubset(frame.columns):
        missing = ", ".join(sorted(required.difference(frame.columns)))
        raise ValueError(f"Kolom wajib tidak ditemukan pada data penelitian: {missing}.")
    frame["Date"] = pd.to_datetime(frame["Date"], errors="coerce")
    for col in ("ADRO_Close", "USDIDR_Close"):
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    frame = (frame.dropna(subset=["Date", "ADRO_Close", "USDIDR_Close"])
             .sort_values("Date").drop_duplicates("Date", keep="last").reset_index(drop=True))
    if len(frame) < 20:
        raise ValueError("Data penelitian tidak cukup untuk pembagian 90:10 dan window GRU.")

    split_index = int(len(frame) * FIXED_TRAIN_PERCENT / 100)
    prices = frame["ADRO_Close"].astype(float).to_numpy()
    returns_by_horizon = {}
    for horizon in range(1, MAX_FORECAST_DAYS + 1):
        horizon_returns = [float(prices[i] / prices[i - horizon] - 1)
                           for i in range(split_index, len(prices))
                           if i >= horizon and prices[i - horizon] > 0]
        returns_by_horizon[horizon] = horizon_returns
    eval_metrics = {"RMSE": None, "MAPE": None, "experiment_id": "S90_A_T5_U128_RMSPROP_B64"}
    eval_metrics_b = {"RMSE": None, "MAPE": None, "experiment_id": "S90_B_T5_U128_RMSPROP_B64"}
    if MODEL_EVALUATION_PATH.is_file():
        summary = pd.read_csv(MODEL_EVALUATION_PATH)
        for metrics in (eval_metrics, eval_metrics_b):
            row = summary.loc[summary["experiment_id"].eq(metrics["experiment_id"])]
            if not row.empty:
                metrics["RMSE"] = float(row.iloc[0]["RMSE"])
                metrics["MAPE"] = float(row.iloc[0]["MAPE"])

    actual_prediction = []
    if PREDICTIONS_PATH.is_file():
        predictions = pd.read_csv(PREDICTIONS_PATH, parse_dates=["Date"])
        for row in predictions.tail(180).itertuples(index=False):
            if pd.notna(row.Actual_ADRO_Close) and pd.notna(row.Predicted_ADRO_Close):
                actual_prediction.append({
                    "date": row.Date.strftime("%Y-%m-%d"),
                    "actual": float(row.Actual_ADRO_Close),
                    "predicted": float(row.Predicted_ADRO_Close),
                })

    training_history = []
    if HISTORY_PATH.is_file():
        history = pd.read_csv(HISTORY_PATH)
        for index, row in history.iterrows():
            training_history.append({
                "epoch": int(index + 1),
                "loss": float(row["loss"]) if pd.notna(row.get("loss")) else None,
                "val_loss": float(row["val_loss"]) if pd.notna(row.get("val_loss")) else None,
            })

    actual_prediction_b = []
    if PREDICTIONS_B_PATH.is_file():
        predictions_b = pd.read_csv(PREDICTIONS_B_PATH, parse_dates=["Date"])
        for row in predictions_b.tail(180).itertuples(index=False):
            if pd.notna(row.Actual_ADRO_Close) and pd.notna(row.Predicted_ADRO_Close):
                actual_prediction_b.append({
                    "date": row.Date.strftime("%Y-%m-%d"),
                    "actual": float(row.Actual_ADRO_Close),
                    "predicted": float(row.Predicted_ADRO_Close),
                })

    training_history_b = []
    if HISTORY_B_PATH.is_file():
        history_b = pd.read_csv(HISTORY_B_PATH)
        for index, row in history_b.iterrows():
            training_history_b.append({
                "epoch": int(index + 1),
                "loss": float(row["loss"]) if pd.notna(row.get("loss")) else None,
                "val_loss": float(row["val_loss"]) if pd.notna(row.get("val_loss")) else None,
            })

    model_config = {}
    if MODEL_CONFIG_PATH.is_file():
        model_config = json.loads(MODEL_CONFIG_PATH.read_text(encoding="utf-8"))

    latest = frame.iloc[-1]
    return {
        "row_count": int(len(frame)),
        "date_start": frame["Date"].min().strftime("%Y-%m-%d"),
        "date_end": frame["Date"].max().strftime("%Y-%m-%d"),
        "last_price": float(latest["ADRO_Close"]),
        "last_usdidr": float(latest["USDIDR_Close"]),
        "prices": frame["ADRO_Close"].astype(float).tolist(),
        "usdidr_values": frame["USDIDR_Close"].astype(float).tolist(),
        "history": [{"date": r.Date.strftime("%Y-%m-%d"), "price": float(r.ADRO_Close)}
                    for r in frame.tail(180)[["Date", "ADRO_Close"]].itertuples(index=False)],
        "usdidr_history": [{"date": r.Date.strftime("%Y-%m-%d"), "rate": float(r.USDIDR_Close)}
                           for r in frame.tail(180)[["Date", "USDIDR_Close"]].itertuples(index=False)],
        "actual_prediction": actual_prediction,
        "actual_prediction_b": actual_prediction_b,
        "training_history": training_history,
        "training_history_b": training_history_b,
        "eval_metrics": eval_metrics,
        "eval_metrics_b": eval_metrics_b,
        "model_config": model_config,
        "split_index": split_index,
        "test_rows": int(len(frame) - split_index),
        "prices": prices.tolist(),
        "test_returns_by_horizon": returns_by_horizon,
    }


try:
    DASHBOARD_DATA = _load_app_data()
    DATA_ERROR = None
except (OSError, ValueError, json.JSONDecodeError) as exc:
    DASHBOARD_DATA = None
    DATA_ERROR = str(exc)


@lru_cache(maxsize=1)
def _load_predictor():
    if not all(path.is_file() for path in (MODEL_PATH, INPUT_SCALER_PATH, TARGET_SCALER_PATH)):
        raise FileNotFoundError("Model GRU 90:10 atau scaler penelitian tidak ditemukan di folder output eksperimen.")
    try:
        import joblib
        from tensorflow.keras.models import load_model
    except (ImportError, OSError) as exc:
        raise RuntimeError(
            "TensorFlow gagal dimuat. Aktifkan .venv pada folder Project, jalankan "
            "python -m pip install -r requirements.txt, lalu mulai ulang Flask."
        ) from exc
    model = load_model(MODEL_PATH, compile=False)
    return model, joblib.load(INPUT_SCALER_PATH), joblib.load(TARGET_SCALER_PATH)


@lru_cache(maxsize=1)
def _load_predictor_with_usdidr():
    if not all(path.is_file() for path in (MODEL_B_PATH, INPUT_SCALER_B_PATH, TARGET_SCALER_B_PATH)):
        raise FileNotFoundError("Model GRU dengan fitur ADRO + USD/IDR atau scaler-nya tidak ditemukan.")
    try:
        import joblib
        from tensorflow.keras.models import load_model
    except (ImportError, OSError) as exc:
        raise RuntimeError(
            "TensorFlow gagal dimuat. Aktifkan .venv pada folder Project, jalankan "
            "python -m pip install -r requirements.txt, lalu mulai ulang Flask."
        ) from exc
    model = load_model(MODEL_B_PATH, compile=False)
    return model, joblib.load(INPUT_SCALER_B_PATH), joblib.load(TARGET_SCALER_B_PATH)


def _forecast_dates(horizon: int) -> pd.DatetimeIndex:
    return pd.bdate_range(
        pd.Timestamp(DASHBOARD_DATA["date_end"]) + pd.offsets.BDay(1), periods=horizon
    )


def forecast_prices_adro_usdidr(horizon: int) -> list[dict]:
    model, input_scaler, target_scaler = _load_predictor_with_usdidr()
    window = int(model.input_shape[1])
    if model.input_shape[-1] != 2:
        raise ValueError("Model ADRO + USD/IDR harus menerima dua fitur masukan.")
    raw_window = np.column_stack((
        DASHBOARD_DATA["prices"][-window:], DASHBOARD_DATA["usdidr_values"][-window:]
    )).astype("float64")
    if len(raw_window) != window:
        raise ValueError(f"Model memerlukan {window} observasi historis ADRO dan USD/IDR.")
    forecast_dates = _forecast_dates(horizon)
    results = []
    for step in range(horizon):
        x_scaled = input_scaler.transform(raw_window[-window:]).reshape(1, window, 2)
        y_scaled = model.predict(x_scaled, verbose=0)
        price = float(target_scaler.inverse_transform(np.asarray(y_scaled).reshape(-1, 1))[0, 0])
        previous_price = float(raw_window[-1, 0])
        last_rate = float(raw_window[-1, 1])
        results.append({
            "step": step + 1,
            "date": forecast_dates[step].strftime("%Y-%m-%d"),
            "price": price,
            "return_pct": (price / previous_price - 1) * 100 if previous_price else 0.0,
            "usdidr_assumption": last_rate,
        })
        # Model ini memprediksi ADRO; untuk langkah berikutnya USD/IDR diasumsikan tetap pada kurs terakhir.
        raw_window = np.vstack([raw_window, [price, last_rate]])
    return results


def forecast_prices(horizon: int) -> dict:
    if DASHBOARD_DATA is None:
        raise ValueError(DATA_ERROR or "Data penelitian belum siap.")
    if horizon < 1 or horizon > MAX_FORECAST_DAYS:
        raise ValueError("Horizon prediksi harus antara 1 sampai 5 hari perdagangan.")
    model, input_scaler, target_scaler = _load_predictor()
    config = DASHBOARD_DATA["model_config"]
    window = int(config.get("timestep", model.input_shape[1]))
    raw_window = np.asarray(DASHBOARD_DATA["prices"][-window:], dtype="float64").reshape(-1, 1)
    if len(raw_window) != window:
        raise ValueError(f"Model memerlukan {window} harga historis terakhir.")
    forecast_dates = _forecast_dates(horizon)
    results = []
    for step in range(horizon):
        x_scaled = input_scaler.transform(raw_window[-window:]).reshape(1, window, 1)
        y_scaled = model.predict(x_scaled, verbose=0)
        price = float(target_scaler.inverse_transform(np.asarray(y_scaled).reshape(-1, 1))[0, 0])
        previous_price = float(raw_window[-1, 0])
        results.append({
            "step": step + 1,
            "date": forecast_dates[step].strftime("%Y-%m-%d"),
            "price": price,
            "return_pct": (price / previous_price - 1) * 100 if previous_price else 0.0,
        })
        raw_window = np.vstack([raw_window, [[price]]])
    return {"adro": results, "adro_usdidr": forecast_prices_adro_usdidr(horizon)}


def calculate_var(confidence: int, investment: float, horizon_days: int) -> dict:
    if DASHBOARD_DATA is None:
        raise ValueError(DATA_ERROR or "Data penelitian belum siap.")
    if confidence != 95:
        raise ValueError("Tingkat kepercayaan VaR ditetapkan sebesar 95%.")
    if horizon_days < 1 or horizon_days > MAX_FORECAST_DAYS:
        raise ValueError("Horizon VaR harus mengikuti pilihan prediksi, dari 1 sampai 5 hari.")
    if not np.isfinite(investment) or investment <= 0:
        raise ValueError("Nilai investasi harus lebih besar dari nol.")
    returns = np.asarray(DASHBOARD_DATA["test_returns_by_horizon"][horizon_days], dtype="float64")
    if returns.size < 2:
        raise ValueError("Return pada bagian data uji tidak cukup untuk menghitung VaR.")
    threshold = float(np.quantile(returns, 1 - confidence / 100))
    loss_pct = max(0.0, -threshold * 100)
    return {
        "confidence": confidence,
        "investment": investment,
        "threshold_return_pct": threshold * 100,
        "loss_pct": loss_pct,
        "amount": investment * loss_pct / 100,
        "observations": int(returns.size),
        "horizon_days": horizon_days,
    }


def render_page(error: str | None = None):
    forecast_result = session.get("forecast_result") or {}
    # Abaikan bentuk list dari cookie sesi lama sebelum struktur hasil dipisah per model.
    if not isinstance(forecast_result, dict):
        forecast_result = {}
    var_result = session.get("var_result")
    return render_template(
        "index.html", data=DASHBOARD_DATA, data_error=DATA_ERROR,
        page_error=error, forecast=forecast_result.get("adro"),
        forecast_usdidr=forecast_result.get("adro_usdidr"), var_result=var_result,
        forecast_days=session.get("forecast_days", 1),
        confidence=session.get("confidence", 95),
        investment=session.get("investment", 1_000_000),
        var_horizon=session.get("var_result", {}).get("horizon_days", session.get("forecast_days", 1)),
    )


@app.get("/")
def index():
    if DASHBOARD_DATA is not None:
        session["confidence"] = 95
        current_result = session.get("var_result") or {}
        horizon = session.get("forecast_days", 1)
        investment = float(session.get("investment", 1_000_000))
        if (current_result.get("confidence") != session["confidence"]
                or current_result.get("horizon_days") != horizon
                or current_result.get("investment") != investment):
            session["var_result"] = calculate_var(session["confidence"], investment, horizon)
    return render_page()


@app.post("/forecast")
def forecast():
    try:
        days = int(request.form.get("forecast_days", "1"))
        session["forecast_result"] = forecast_prices(days)
        session["forecast_days"] = days
        session["var_result"] = calculate_var(
            int(session.get("confidence", 95)),
            float(session.get("investment", 1_000_000)), days
        )
    except (ValueError, RuntimeError, OSError) as exc:
        if request.headers.get("X-Requested-With") == "fetch":
            return jsonify(error=str(exc)), 400
        return render_page(str(exc)), 400
    if request.headers.get("X-Requested-With") == "fetch":
        return jsonify(forecast=session["forecast_result"]["adro"],
                       forecast_usdidr=session["forecast_result"]["adro_usdidr"],
                       var_result=session["var_result"], forecast_days=days)
    return redirect(url_for("index", _anchor="forecast"))


@app.post("/var")
def var_calculate():
    try:
        confidence = int(request.form.get("confidence", "95"))
        investment = float(request.form.get("investment", "1000000"))
        horizon_days = int(request.form.get("forecast_days", session.get("forecast_days", 1)))
        session["forecast_result"] = forecast_prices(horizon_days)
        session["var_result"] = calculate_var(confidence, investment, horizon_days)
        session["confidence"] = confidence
        session["investment"] = investment
        session["forecast_days"] = horizon_days
    except (ValueError, RuntimeError, OSError) as exc:
        if request.headers.get("X-Requested-With") == "fetch":
            return jsonify(error=str(exc)), 400
        return render_page(str(exc)), 400
    if request.headers.get("X-Requested-With") == "fetch":
        return jsonify(forecast=session["forecast_result"]["adro"],
                       forecast_usdidr=session["forecast_result"]["adro_usdidr"],
                       var_result=session["var_result"], confidence=confidence,
                       investment=investment, forecast_days=horizon_days)
    return redirect(url_for("index", _anchor="var-analysis"))


if __name__ == "__main__":
    app.run(debug=True)
