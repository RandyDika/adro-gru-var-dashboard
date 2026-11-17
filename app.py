"""Flask dashboard for the ADRO GRU and historical-simulation VaR study."""
from __future__ import annotations

from io import BytesIO
from pathlib import Path
from uuid import uuid4

import pandas as pd
import numpy as np
from flask import Flask, render_template, request

BASE_DIR = Path(__file__).resolve().parent
MODEL_CANDIDATES = {
    70: [
        ("models/selected_S70_A.keras", "scalers/selected_S70_A_input_scaler.joblib",
         "scalers/selected_S70_A_target_scaler.joblib", "S70_A_T10_U512_ADAM_B32"),
    ],
    80: [
        ("models/selected_S80_A.keras", "scalers/selected_S80_A_input_scaler.joblib",
         "scalers/selected_S80_A_target_scaler.joblib", "S80_A_T5_U512_RMSPROP_B64"),
        ("models/A_T5_U512_RMSPROP_B64.keras", "scalers/input_a_scaler.joblib",
         "scalers/target_scaler.joblib", "A_T5_U512_RMSPROP_B64"),
    ],
    90: [
        ("models/selected_S90_A.keras", "scalers/selected_S90_A_input_scaler.joblib",
         "scalers/selected_S90_A_target_scaler.joblib", "S90_A_T5_U128_RMSPROP_B64"),
        ("deployment/model.keras", "deployment/input_scaler.joblib",
         "deployment/target_scaler.joblib", "S90_A_T5_U128_RMSPROP_B64"),
    ],
}
ARTIFACT_ROOTS = (
    BASE_DIR / "adro_gru_experiment_20261113_outputs",
    BASE_DIR / "outputs",
    BASE_DIR / "adro_gru_complete_outputs",
)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024
UPLOAD_CACHE: dict[str, dict] = {}

DATE_NAMES = {"date", "tanggal", "datetime", "time"}
PRICE_PREFERENCE = ("adro_close", "close", "adj close", "closing price", "price", "harga penutupan")


def parse_uploaded_csv(file_storage, requested_price_column: str, window_size: int, train_percent: int) -> dict:
    if not file_storage or not file_storage.filename:
        raise ValueError("Pilih berkas CSV terlebih dahulu.")
    if Path(file_storage.filename).suffix.lower() != ".csv":
        raise ValueError("Format berkas harus CSV (.csv).")

    raw = file_storage.read()
    if not raw:
        raise ValueError("Berkas CSV kosong.")
    try:
        frame = pd.read_csv(BytesIO(raw), encoding="utf-8-sig")
    except UnicodeDecodeError:
        try:
            frame = pd.read_csv(BytesIO(raw), encoding="latin-1")
        except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeError) as exc:
            raise ValueError("CSV tidak dapat dibaca. Simpan ulang sebagai CSV UTF-8.") from exc
    except (pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
        raise ValueError("Struktur CSV tidak valid. Periksa pemisah kolom dan barisnya.") from exc

    if frame.empty or len(frame.columns) < 2:
        raise ValueError("CSV harus berisi header dan minimal satu kolom tanggal serta satu kolom harga.")
    frame.columns = [str(column).strip() for column in frame.columns]
    date_col = next((col for col in frame.columns if col.casefold() in DATE_NAMES), None)
    if date_col is None:
        raise ValueError("Kolom tanggal wajib tersedia (Date, Tanggal, atau Datetime).")

    numeric_columns = []
    for column in frame.columns:
        if column == date_col:
            continue
        converted = pd.to_numeric(frame[column].astype(str).str.replace(",", "", regex=False), errors="coerce")
        if converted.notna().any():
            frame[column] = converted
            numeric_columns.append(column)
    if not numeric_columns:
        raise ValueError("CSV harus memuat minimal satu kolom harga numerik.")

    if requested_price_column and requested_price_column not in numeric_columns:
        raise ValueError(f"Kolom harga '{requested_price_column}' tidak ditemukan atau bukan angka.")
    price_col = requested_price_column if requested_price_column else None
    if price_col is None:
        normalized = {column.casefold(): column for column in numeric_columns}
        price_col = next((normalized[name] for name in PRICE_PREFERENCE if name in normalized), numeric_columns[0])

    date_values = frame[date_col].astype("string").str.strip()
    year_first = date_values.str.match(r"^\d{4}[-/]\d{1,2}[-/]\d{1,2}").all()
    frame[date_col] = pd.to_datetime(
        date_values, format="mixed", errors="coerce", dayfirst=not year_first
    )
    frame = frame.dropna(subset=[date_col, price_col]).sort_values(date_col)
    frame = frame.drop_duplicates(subset=[date_col], keep="last").reset_index(drop=True)
    if len(frame) < 2:
        raise ValueError("Diperlukan minimal dua baris valid dengan tanggal dan harga numerik.")

    frame = frame.rename(columns={date_col: "Date", price_col: "Price"})
    row_count = len(frame)
    split_index = int(len(frame) * train_percent / 100)
    window_size = max(1, min(window_size, len(frame) - 1))
    train_windows = max(0, split_index - window_size)
    test_windows = max(0, len(frame) - split_index)
    series = frame["Price"]
    stats = series.describe()
    stat_rows = [{"name": name, "value": float(stats[name])} for name in ("count", "mean", "std", "min", "25%", "50%", "75%", "max")]
    upload_history = [{"Date": row.Date.strftime("%Y-%m-%d"), "Price": float(row.Price)}
                      for row in frame.tail(180)[["Date", "Price"]].itertuples(index=False)]
    preview = [{"Date": row.Date.strftime("%Y-%m-%d"), "Price": float(row.Price)}
               for row in frame.tail(10)[["Date", "Price"]].iloc[::-1].itertuples(index=False)]
    daily_returns = frame["Price"].pct_change().iloc[split_index:]
    daily_returns = daily_returns.replace([np.inf, -np.inf], np.nan).dropna()
    test_return_rows = [{
        "Date": frame.at[index, "Date"].strftime("%Y-%m-%d"),
        "Price": float(frame.at[index, "Price"]),
        "Return_pct": float(value * 100),
    } for index, value in daily_returns.items()]

    return {"filename": Path(file_storage.filename).name, "price_column": price_col,
        "row_count": row_count, "date_start": frame["Date"].min().strftime("%Y-%m-%d"),
        "date_end": frame["Date"].max().strftime("%Y-%m-%d"), "last_price": float(frame["Price"].iloc[-1]),
        "window_size": window_size, "train_percent": train_percent,
        "test_percent": 100 - train_percent,
        "split_index": split_index, "train_windows": train_windows, "test_windows": test_windows,
        "stats": stat_rows, "history": upload_history, "preview": preview,
        "model_window": frame["Price"].tail(10).astype(float).tolist(),
        "test_returns": daily_returns.astype(float).tolist(),
        "test_return_rows": test_return_rows[:500],
        "test_return_rows_total": len(test_return_rows),
        "var_data_loaded": False, "var_result": None, "var_histogram": []}


def make_return_histogram(returns: list[float]) -> list[dict]:
    values = np.asarray(returns, dtype="float64") * 100
    if values.size == 0:
        return []
    bin_count = min(24, max(6, int(np.ceil(np.sqrt(values.size)))))
    counts, edges = np.histogram(values, bins=bin_count)
    return [{"center": float((edges[i] + edges[i + 1]) / 2), "count": int(counts[i]),
             "left": float(edges[i]), "right": float(edges[i + 1])}
            for i in range(len(counts))]


def load_test_returns(uploaded: dict) -> None:
    returns = uploaded.get("test_returns", [])
    if len(returns) < 2:
        raise ValueError("Data uji belum memiliki minimal dua return harian valid untuk analisis VaR.")
    uploaded["var_data_loaded"] = True
    uploaded["var_histogram"] = make_return_histogram(returns)
    uploaded["var_result"] = None


def calculate_historical_var(uploaded: dict, confidence: float, investment: float) -> dict:
    if not uploaded.get("var_data_loaded"):
        raise ValueError("Klik Ambil Data Uji terlebih dahulu.")
    returns = np.asarray(uploaded.get("test_returns", []), dtype="float64")
    returns = returns[np.isfinite(returns)]
    if returns.size < 2:
        raise ValueError("Data return uji tidak cukup untuk menghitung VaR.")
    threshold = float(np.quantile(returns, 1 - confidence))
    loss_pct = max(0.0, -threshold * 100)
    return {"confidence_pct": int(round(confidence * 100)),
            "threshold_return_pct": threshold * 100,
            "loss_pct": loss_pct,
            "investment": investment,
            "var_amount": investment * loss_pct / 100,
            "observations": int(returns.size),
            "method": "Simulasi historis", "horizon_days": 1}


def predict_next_price(uploaded: dict) -> dict:
    if uploaded["price_column"].casefold() not in {"adro_close", "close"}:
        raise ValueError("Model penelitian dilatih dengan harga ADRO. Pilih kolom ADRO_Close atau Close untuk membuat prediksi.")
    candidates = MODEL_CANDIDATES.get(uploaded["train_percent"], [])
    artifacts = next((
        (root / model_rel, root / input_scaler_rel, root / target_scaler_rel, model_label)
        for root in ARTIFACT_ROOTS
        for model_rel, input_scaler_rel, target_scaler_rel, model_label in candidates
        if (root / model_rel).is_file()
        and (root / input_scaler_rel).is_file()
        and (root / target_scaler_rel).is_file()
    ), None)
    if artifacts is None:
        raise ValueError(f"Model dan scaler untuk rasio {uploaded['train_percent']}/{uploaded['test_percent']} tidak ditemukan. Periksa folder adro_gru_experiment_20261113_outputs dari Colab.")
    model_path, input_scaler_path, target_scaler_path, model_label = artifacts

    try:
        import joblib
        import numpy as np
        from tensorflow.keras.models import load_model
    except (ImportError, OSError) as exc:
        raise ValueError("TensorFlow gagal dimuat pada Python yang menjalankan Flask. Aktifkan .venv di folder Project, lalu jalankan python -m pip install -r requirements.txt dan mulai ulang Flask.") from exc

    values = uploaded.get("model_window", [])
    if not values:
        raise ValueError("CSV tidak memiliki cukup nilai harga untuk prediksi GRU.")
    try:
        input_scaler = joblib.load(input_scaler_path)
        target_scaler = joblib.load(target_scaler_path)
        model = load_model(model_path, compile=False)
        model_window = int(model.input_shape[1])
        if model.input_shape[-1] != 1:
            raise ValueError("Arsitektur model terpilih tidak menerima satu fitur harga.")
        if len(values) < model_window:
            raise ValueError(f"Model terpilih membutuhkan minimal {model_window} harga valid.")
        raw_window = np.asarray(values[-model_window:], dtype="float64").reshape(-1, 1)
        scaled_window = input_scaler.transform(raw_window).reshape(1, model_window, 1)
        scaled_prediction = model.predict(scaled_window, verbose=0)
        predicted_price = float(target_scaler.inverse_transform(
            np.asarray(scaled_prediction).reshape(-1, 1)
        )[0, 0])
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"Prediksi GRU gagal memproses model atau scaler: {exc}") from exc

    return {"price": predicted_price, "model": model_label,
            "based_on_date": uploaded["date_end"], "based_on_price": uploaded["last_price"]}


def render_dashboard(error: str | None = None, uploaded: dict | None = None):
    return render_template("index.html", upload_error=error, uploaded=uploaded)


def remember_upload(uploaded: dict) -> dict:
    while len(UPLOAD_CACHE) >= 8:
        UPLOAD_CACHE.pop(next(iter(UPLOAD_CACHE)))
    uploaded["upload_id"] = uuid4().hex
    UPLOAD_CACHE[uploaded["upload_id"]] = uploaded
    return uploaded


@app.get("/")
def index():
    return render_dashboard()


@app.post("/upload")
def upload_csv():
    try:
        try:
            window_size = int(request.form.get("window_size", "5"))
        except ValueError as exc:
            raise ValueError("Ukuran window harus berupa bilangan bulat.") from exc
        if window_size < 1 or window_size > 365:
            raise ValueError("Ukuran window harus berada pada rentang 1 sampai 365.")
        try:
            train_percent = int(request.form.get("train_percent", "80"))
        except ValueError as exc:
            raise ValueError("Rasio train/test tidak valid.") from exc
        if train_percent not in {70, 80, 90}:
            raise ValueError("Rasio yang tersedia adalah 70/30, 80/20, atau 90/10.")
        uploaded = remember_upload(parse_uploaded_csv(
            request.files.get("file"), request.form.get("price_column", ""), window_size, train_percent
        ))
        return render_dashboard(uploaded=uploaded)
    except ValueError as exc:
        return render_dashboard(error=str(exc)), 400


@app.post("/predict")
def predict():
    upload_id = request.form.get("upload_id", "")
    uploaded = UPLOAD_CACHE.get(upload_id)
    if uploaded is None:
        return render_dashboard(error="Data CSV tidak lagi tersedia di sesi ini. Silakan unggah dan proses CSV kembali."), 400
    try:
        uploaded["prediction"] = predict_next_price(uploaded)
    except ValueError as exc:
        return render_dashboard(error=str(exc), uploaded=uploaded), 400
    return render_dashboard(uploaded=uploaded)


@app.get("/upload/<upload_id>")
def view_upload(upload_id: str):
    uploaded = UPLOAD_CACHE.get(upload_id)
    if uploaded is None:
        return render_dashboard(error="Data CSV tidak lagi tersedia di sesi ini. Silakan unggah dan proses CSV kembali."), 404
    return render_dashboard(uploaded=uploaded)


@app.get("/var/<upload_id>")
def var_page(upload_id: str):
    uploaded = UPLOAD_CACHE.get(upload_id)
    if uploaded is None:
        return render_dashboard(error="Data CSV tidak lagi tersedia di sesi ini. Silakan unggah dan proses CSV kembali."), 404
    return render_template("var.html", uploaded=uploaded, var_error=None)


@app.post("/var/<upload_id>/load")
def var_load_test_data(upload_id: str):
    uploaded = UPLOAD_CACHE.get(upload_id)
    if uploaded is None:
        return render_dashboard(error="Data CSV tidak lagi tersedia di sesi ini. Silakan unggah dan proses CSV kembali."), 404
    try:
        load_test_returns(uploaded)
    except ValueError as exc:
        return render_template("var.html", uploaded=uploaded, var_error=str(exc)), 400
    return render_template("var.html", uploaded=uploaded, var_error=None)


@app.post("/var/<upload_id>/calculate")
def var_calculate(upload_id: str):
    uploaded = UPLOAD_CACHE.get(upload_id)
    if uploaded is None:
        return render_dashboard(error="Data CSV tidak lagi tersedia di sesi ini. Silakan unggah dan proses CSV kembali."), 404
    try:
        confidence = float(request.form.get("confidence", "0.95"))
        investment = float(request.form.get("investment", "1000000"))
        if confidence not in {0.90, 0.95, 0.99}:
            raise ValueError("Pilih tingkat kepercayaan 90%, 95%, atau 99%.")
        if not np.isfinite(investment) or investment <= 0:
            raise ValueError("Nilai investasi harus berupa angka lebih besar dari nol.")
        uploaded["var_result"] = calculate_historical_var(uploaded, confidence, investment)
    except ValueError as exc:
        return render_template("var.html", uploaded=uploaded, var_error=str(exc)), 400
    return render_template("var.html", uploaded=uploaded, var_error=None)


@app.errorhandler(413)
def file_too_large(_error):
    return render_dashboard(error="Ukuran berkas melebihi batas 16 MB."), 413


if __name__ == "__main__":
    app.run(debug=True)
