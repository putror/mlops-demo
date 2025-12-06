import mlflow
import mlflow.sklearn
import pandas as pd
import os
from model import train_model

# local mlflow sqlite backend
mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("mlops-demo")

def main():
    os.makedirs("mlruns", exist_ok=True)
    df = pd.read_csv("data/iris.csv")
    X = df.drop("target", axis=1)
    y = df["target"]

    with mlflow.start_run() as run:
        n_estimators = 50
        model = train_model(X, y, n_estimators=n_estimators)

        acc = model.score(X, y)
        mlflow.log_metric("accuracy", float(acc))
        mlflow.log_param("n_estimators", n_estimators)

        mlflow.sklearn.log_model(model, artifact_path="model")

        print("Run id:", run.info.run_id)
        print("Training complete. Accuracy:", acc)

if __name__ == "__main__":
    main()
