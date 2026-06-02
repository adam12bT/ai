# 🤖 AI Dataset Intelligence Pipeline

Upload any dataset → get it automatically cleaned, analysed, and ready for machine learning.
**No ML knowledge required.**

---

## What it does

1. **You upload** a CSV, Excel, JSON, or Parquet file
2. **It reads** the file and understands every column
3. **It detects** which column you're trying to predict (the "target")
4. **It cleans** the data — fills missing values, removes duplicates, fixes types
5. **It engineers** features — encodes categories, scales numbers, extracts date parts
6. **It trains** several ML models and tells you which one is best
7. **It explains** why each feature matters using SHAP
8. **It generates** a full HTML + JSON report you can download

---

## Project Structure

```
ai-pipeline/
│
├── app/
│   ├── api/
│   │   └── main.py              ← FastAPI web server & all endpoints
│   ├── core/
│   │   ├── config.py            ← All settings (file size, paths, etc.)
│   │   ├── logging.py           ← Structured logging setup
│   │   ├── models.py            ← Data shapes (schemas) used everywhere
│   │   └── pipeline.py          ← The main orchestrator (runs all steps)
│   ├── ingestion/
│   │   └── parser.py            ← Reads CSV / Excel / JSON / Parquet
│   ├── profiling/
│   │   └── schema_analyzer.py   ← Analyses every column (stats, types)
│   ├── target_detection/
│   │   └── detector.py          ← Auto-detects which column to predict
│   ├── preprocessing/
│   │   └── cleaner.py           ← Cleans messy data
│   ├── feature_engineering/
│   │   └── engineer.py          ← Transforms data for ML
│   ├── modeling/
│   │   └── trainer.py           ← Trains & evaluates ML models
│   ├── explainability/
│   │   └── explainer.py         ← SHAP feature importance
│   └── reporting/
│       └── report_generator.py  ← Builds HTML & JSON reports
│
├── frontend/
│   └── index.html               ← The web UI (drag & drop interface)
│
├── docker/
│   ├── Dockerfile.backend       ← Docker image for Python server
│   ├── Dockerfile.frontend      ← Docker image for web UI
│   └── docker-compose.yml       ← Starts everything with one command
│
├── tests/
│   └── test_pipeline.py         ← Automated tests for all modules
│
└── requirements.txt             ← Python dependencies
```

---

## Quick Start (Docker — Recommended)

**You only need Docker installed. Nothing else.**

```bash
# 1. Clone / download this project
cd ai-pipeline

# 2. Start everything (backend + frontend + database)
docker compose -f docker/docker-compose.yml up --build

# 3. Open your browser
#    Frontend UI:  http://localhost:3000
#    API docs:     http://localhost:8000/docs
#    MLflow UI:    http://localhost:5001
```

That's it. Upload a file in the browser and watch it run.

---

## Quick Start (Local Python)

```bash
# 1. Create a virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Start the API server
uvicorn app.api.main:app --reload --port 8000

# 4. Open frontend/index.html in your browser
#    (double-click it, or serve it with any static server)
```

---

## API Endpoints

| Method | URL | What it does |
|--------|-----|--------------|
| `POST` | `/upload` | Upload a file, start the pipeline |
| `GET`  | `/status/{run_id}` | Check progress (0–100%) |
| `GET`  | `/result/{run_id}` | Get full results as JSON |
| `GET`  | `/report/{run_id}` | Download HTML report |
| `GET`  | `/report/{run_id}/json` | Download JSON report |
| `GET`  | `/download/{run_id}/cleaned` | Download cleaned CSV |
| `POST` | `/override-target` | Manually set target column |
| `GET`  | `/runs` | List all pipeline runs |
| `GET`  | `/health` | Server health check |
| `GET`  | `/docs` | Interactive API docs (Swagger) |

---

## Running Tests

```bash
pytest tests/ -v
```

---

## Supported File Formats

| Format | Extension |
|--------|-----------|
| CSV | `.csv` |
| Excel | `.xlsx`, `.xls` |
| JSON | `.json` |
| Parquet | `.parquet` |

Max file size: **500 MB** (configurable in `app/core/config.py`)

---

## Configuration

Copy `.env.example` to `.env` and edit as needed:

```env
APP_ENV=development
MAX_FILE_SIZE_MB=500
OPENAI_API_KEY=           # Optional: enables LLM-based reasoning
LLM_ENABLED=false
MLFLOW_TRACKING_URI=http://localhost:5001
```

---

## ML Tasks Supported

| Task | Description | Example |
|------|-------------|---------|
| Binary Classification | Predict yes/no | Churn prediction |
| Multiclass Classification | Predict one of many categories | Product category |
| Regression | Predict a number | House price |

---

## Technology Stack

| Layer | Technology |
|-------|-----------|
| Backend | Python 3.12, FastAPI |
| ML | scikit-learn, XGBoost, LightGBM, CatBoost |
| Explainability | SHAP |
| Embeddings | sentence-transformers |
| MLOps | MLflow |
| Database | PostgreSQL |
| Cache | Redis |
| Frontend | React (CDN), HTML/CSS |
| Deployment | Docker, Docker Compose |

---

## Glossary for Beginners

| Term | Plain English |
|------|---------------|
| **Target column** | The thing you want to predict |
| **Feature** | A column used as input to make predictions |
| **Imputation** | Filling in missing values automatically |
| **Encoding** | Converting text categories to numbers |
| **Scaling** | Making numbers the same size range |
| **ROC-AUC** | A score from 0–1 measuring model quality (higher = better) |
| **SHAP** | A method that explains why a model made a decision |
| **MLflow** | A tool that tracks all your model experiments |
| **Docker** | A way to package the whole app so it runs the same everywhere |
