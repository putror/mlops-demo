# mlops-demo

Simple MLOps demo repo (local) for training, tracking with MLflow, and serving with FastAPI.

## Contents
- `data/save_iris.py` - script to create `data/iris.csv`
- `src/train.py` - training script that logs to MLflow (SQLite backend)
- `src/model.py` - simple model training function
- `src/api.py` - FastAPI app that loads logged model for prediction (edit MODEL_URI)
- `.github/workflows/ci.yml` - simple CI that runs training on push
- `requirements.txt` - Python deps
- `.gitignore`

## Quick start (local)

1. Create virtual environment and activate:
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Create dataset:
   ```bash
   python data/save_iris.py
   ```

4. Run training (this will create `mlflow.db` and `mlruns/`):
   ```bash
   python src/train.py
   ```

5. Start MLflow UI:
   ```bash
   mlflow ui --backend-store-uri sqlite:///mlflow.db --default-artifact-root ./mlruns
   # then open http://127.0.0.1:5000
   ```

6. Update MODEL_URI in `src/api.py` to point to your run/model or a registered model, then run API:
   ```bash
   uvicorn src.api:app --reload
   ```

7. Example prediction:
   ```bash
   curl -X POST "http://127.0.0.1:8000/predict" -H "Content-Type: application/json" -d '{"sepal length (cm)":5.1, "sepal width (cm)":3.5, "petal length (cm)":1.4, "petal width (cm)":0.2}'
   ```

## How to publish to GitHub (create a public repo)
1. Create a new repo on GitHub (via UI).
2. In this project folder:
   ```bash
   git init
   git add .
   git commit -m "Initial commit - mlops-demo"
   git branch -M main
   git remote add origin git@github.com:<your-username>/mlops-demo.git
   git push -u origin main
   ```

## Notes
- The CI workflow calls `python src/train.py` in GitHub Actions; MLflow artifacts will be in the Actions runner unless you push artifacts to remote storage.
- For stable MLflow tracking across machines, consider using a central SQL database + S3 (or local file share).
