import sys
from pathlib import Path

import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split


def main() -> None:
    n_estimators = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    max_depth_arg = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    max_depth = None if max_depth_arg <= 0 else max_depth_arg
    dataset_arg = (
        sys.argv[3]
        if len(sys.argv) > 3
        else "online_shoppers_preprocessing/online_shoppers_clean.csv"
    )

    project_dir = Path(__file__).resolve().parent
    dataset_path = Path(dataset_arg)
    if not dataset_path.is_absolute():
        dataset_path = project_dir / dataset_path

    df = pd.read_csv(dataset_path)
    X = df.drop(columns=["Revenue"])
    y = df["Revenue"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    with mlflow.start_run() as run:
        model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        )
        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]

        metrics = {
            "accuracy": float(accuracy_score(y_test, y_pred)),
            "f1_score": float(f1_score(y_test, y_pred)),
            "precision": float(precision_score(y_test, y_pred)),
            "recall": float(recall_score(y_test, y_pred)),
            "roc_auc": float(roc_auc_score(y_test, y_prob)),
        }

        mlflow.log_params(
            {
                "n_estimators": n_estimators,
                "max_depth": str(max_depth),
                "class_weight": "balanced",
                "random_state": 42,
            }
        )
        mlflow.log_metrics(metrics)
        mlflow.sklearn.log_model(
            sk_model=model,
            artifact_path="model",
            input_example=X_train.iloc[:5],
            extra_pip_requirements=["SQLAlchemy==2.0.36", "alembic==1.14.0"],
        )

        run_id_file = project_dir.parent / "run_id.txt"
        run_id_file.write_text(run.info.run_id, encoding="utf-8")
        print(f"CI Training complete | run_id={run.info.run_id} | f1_score={metrics['f1_score']:.4f}")


if __name__ == "__main__":
    main()
