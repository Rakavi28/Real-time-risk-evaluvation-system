# Real-Time Environmental Risk Evaluation System (Hybrid NoSQL + ML)

An end-to-end environmental air quality monitoring, anomaly detection, and forecasting pipeline using live **WAQI (World Air Quality Index)** API data, **MongoDB Atlas** storage, **Machine Learning / Deep Learning** models (SVM, Random Forest, XGBoost, LSTM, GRU), and interactive **Streamlit** / **Plotly Dash** dashboards.

## Project Structure

```text
NOSQL/
├── .gitignore
├── .env.example                 # Template for MongoDB URI and WAQI API token
├── requirements.txt             # Python dependencies
├── README.md
├── docs/
│   └── Final_report.docx
├── notebooks/
│   └── environmental_risk_pipeline.ipynb
└── src/
    ├── __init__.py
    ├── config.py                # Environment configuration & shared AQI helpers
    ├── ingest.py                # WAQI API -> MongoDB Atlas ingestion script
    ├── train_models.py          # Anomaly detection, classification & forecasting
    ├── streamlit_app.py         # Real-time Streamlit dashboard
    └── dash_app.py              # Real-time Plotly Dash dashboard
```

## Setup in VS Code

1. **Open the `NOSQL` folder in VS Code.**
2. **Create and activate a virtual environment:**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
3. **Install dependencies:**
   ```powershell
   pip install -r requirements.txt
   ```
4. **Configure credentials (never commit `.env`):**
   ```powershell
   Copy-Item .env.example .env
   ```
   Open `.env` and fill in your `MONGO_URI` and `WAQI_API_TOKEN`.

## How to Run

### 1. Ingest Live Air Quality Data
Fetch a single reading:
```powershell
python src/ingest.py --once
```
Or poll continuously (default every 60 seconds, or `--max-records 10`):
```powershell
python src/ingest.py --interval 60
```

### 2. Train & Evaluate Models
Runs One-Class SVM anomaly detection, AQI risk classification (SVM, Random Forest, XGBoost), and forecasting (Random Forest, XGBoost, LSTM, GRU), saving charts to `outputs/`:
```powershell
python src/train_models.py
```

### 3. Launch a Live Dashboard
**Streamlit:**
```powershell
streamlit run src/streamlit_app.py
```
**Plotly Dash:**
```powershell
python src/dash_app.py
```

### 4. Run the Notebook
Open `notebooks/environmental_risk_pipeline.ipynb` in VS Code and select the `.venv` Python kernel.
