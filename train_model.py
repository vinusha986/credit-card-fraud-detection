import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "creditcard.csv"
MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports"

MODEL_DIR.mkdir(exist_ok=True)
REPORT_DIR.mkdir(exist_ok=True)

RANDOM_STATE = 42
TEST_SIZE = 0.20

print("\n" + "=" * 60)
print(" ENTERPRISE CREDIT CARD FRAUD DETECTION")
print("=" * 60)


# ==========================================
# 2. LOAD DATASET
# ==========================================

def load_dataset():

    if not DATA_FILE.exists():
        raise FileNotFoundError(
            "creditcard.csv not found. "
            "Place the dataset in the project folder."
        )

    print("\n[1/7] Loading dataset...")

    df = pd.read_csv(DATA_FILE)

    required_columns = (
        ["Time", "Amount", "Class"]
        + [f"V{i}" for i in range(1, 29)]
    )

    missing = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    df = df[required_columns].copy()

    df = df.replace([np.inf, -np.inf], np.nan)

    df["Class"] = pd.to_numeric(
        df["Class"], errors="coerce"
    )

    df = df.dropna(subset=["Class"])

    df = df[df["Class"].isin([0, 1])]

    if df["Class"].nunique() != 2:
        raise ValueError(
            "Dataset must contain both genuine and fraud classes."
        )

    for col in required_columns:
        df[col] = pd.to_numeric(
            df[col], errors="coerce"
        )

    df = df.dropna(subset=["Class"])

    df["Class"] = df["Class"].astype(int)

    print("Dataset loaded successfully.")
    print(f"Rows: {len(df):,}")
    print(f"Columns: {len(df.columns)}")
    print(f"Fraud transactions: {(df['Class'] == 1).sum():,}")
    print(f"Genuine transactions: {(df['Class'] == 0).sum():,}")

    return df


# ==========================================
# 3. PREPARE DATA
# ==========================================

def prepare_data(df):

    print("\n[2/7] Preparing data...")

    X = df.drop(columns=["Class"])
    y = df["Class"]

    numeric_features = X.columns.tolist()

    preprocessing = ColumnTransformer(
        transformers=[
            (
                "numeric",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler())
                ]),
                numeric_features
            )
        ],
        remainder="drop"
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y
    )

    print(f"Training rows: {len(X_train):,}")
    print(f"Testing rows: {len(X_test):,}")

    return (
        X_train,
        X_test,
        y_train,
        y_test,
        preprocessing
    )


# ==========================================
# 4. DEFINE MACHINE LEARNING MODELS
# ==========================================

def create_models(preprocessing):

    models = {

        "Logistic Regression": Pipeline([
            ("preprocessing", preprocessing),
            (
                "classifier",
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=1000,
                    solver="liblinear",
                    random_state=RANDOM_STATE
                )
            )
        ]),

        "Random Forest": Pipeline([
            ("preprocessing", preprocessing),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=100,
                    max_depth=12,
                    min_samples_leaf=2,
                    class_weight="balanced_subsample",
                    n_jobs=-1,
                    random_state=RANDOM_STATE
                )
            )
        ])
    }

    return models


# ==========================================
# 5. EVALUATE MODEL
# ==========================================

def evaluate_model(name, model, X_test, y_test):

    predictions = model.predict(X_test)

    probabilities = model.predict_proba(X_test)[:, 1]

    metrics = {

        "model_name": name,

        "accuracy": float(
            accuracy_score(y_test, predictions)
        ),

        "precision": float(
            precision_score(
                y_test, predictions, zero_division=0
            )
        ),

        "recall": float(
            recall_score(
                y_test, predictions, zero_division=0
            )
        ),

        "f1_score": float(
            f1_score(
                y_test, predictions, zero_division=0
            )
        ),

        "roc_auc": float(
            roc_auc_score(y_test, probabilities)
        ),

        "average_precision": float(
            average_precision_score(
                y_test, probabilities
            )
        ),

        "confusion_matrix": confusion_matrix(
            y_test, predictions
        ).tolist(),

        "classification_report": classification_report(
            y_test,
            predictions,
            target_names=["Genuine", "Fraud"],
            zero_division=0,
            output_dict=True
        )
    }

    return metrics


# ==========================================
# 6. TRAIN AND COMPARE
# ==========================================

def train_models(
    models,
    X_train,
    X_test,
    y_train,
    y_test
):

    print("\n[3/7] Training machine learning models...")

    results = []
    trained_models = {}

    for name, model in models.items():

        print(f"\nTraining {name}...")

        model.fit(X_train, y_train)

        metrics = evaluate_model(
            name,
            model,
            X_test,
            y_test
        )

        results.append(metrics)
        trained_models[name] = model

        print(f"Precision: {metrics['precision']:.4f}")
        print(f"Recall: {metrics['recall']:.4f}")
        print(f"F1 Score: {metrics['f1_score']:.4f}")
        print(f"ROC-AUC: {metrics['roc_auc']:.4f}")
        print(
            f"Average Precision: "
            f"{metrics['average_precision']:.4f}"
        )

    return results, trained_models


# ==========================================
# 7. SELECT BEST MODEL
# ==========================================

def select_best_model(results, trained_models):

    print("\n[4/7] Selecting best model...")

    # Primary metric: Average Precision
    # Secondary metric: Recall

    best_result = max(
        results,
        key=lambda item: (
            item["average_precision"],
            item["recall"]
        )
    )

    best_name = best_result["model_name"]

    best_model = trained_models[best_name]

    print(f"\nSelected model: {best_name}")

    return best_name, best_model, best_result


# ==========================================
# 8. SAVE MODEL AND REPORTS
# ==========================================

def save_outputs(
    best_name,
    best_model,
    best_result,
    results,
    X_test,
    y_test
):

    print("\n[5/7] Saving trained model...")

    joblib.dump(
        best_model,
        MODEL_DIR / "fraud_model.joblib"
    )

    with open(
        MODEL_DIR / "model_info.json",
        "w"
    ) as file:

        json.dump(
            {
                "model_name": best_name,
                "features": X_test.columns.tolist(),
                "threshold": 0.5,
                "version": "1.0"
            },
            file,
            indent=4
        )

    print("Model saved successfully.")

    print("\n[6/7] Saving performance reports...")

    with open(
        REPORT_DIR / "metrics.json",
        "w"
    ) as file:

        json.dump(
            best_result,
            file,
            indent=4
        )

    comparison = pd.DataFrame([
        {
            "Model": item["model_name"],
            "Accuracy": item["accuracy"],
            "Precision": item["precision"],
            "Recall": item["recall"],
            "F1 Score": item["f1_score"],
            "ROC AUC": item["roc_auc"],
            "Average Precision": item["average_precision"]
        }
        for item in results
    ])

    comparison.to_csv(
        REPORT_DIR / "model_comparison.csv",
        index=False
    )

    with open(
        REPORT_DIR / "all_model_metrics.json",
        "w"
    ) as file:

        json.dump(results, file, indent=4)

    # Save a sample of held-out transactions
    sample = X_test.copy().head(5000)

    sample["Actual_Class"] = y_test.loc[sample.index]

    sample.to_csv(
        REPORT_DIR / "dashboard_sample.csv",
        index=False
    )

    print("Reports saved successfully.")


# ==========================================
# 9. TRAINING SUMMARY
# ==========================================

def print_summary(best_name, best_result):

    print("\n[7/7] TRAINING COMPLETED")

    print("\n" + "=" * 60)
    print(" FINAL MODEL PERFORMANCE")
    print("=" * 60)

    print(f"Selected Model: {best_name}")
    print(f"Accuracy: {best_result['accuracy']:.4f}")
    print(f"Precision: {best_result['precision']:.4f}")
    print(f"Recall: {best_result['recall']:.4f}")
    print(f"F1 Score: {best_result['f1_score']:.4f}")
    print(f"ROC-AUC: {best_result['roc_auc']:.4f}")
    print(
        "Average Precision: "
        f"{best_result['average_precision']:.4f}"
    )

    print("\nConfusion Matrix:")
    print(
        np.array(best_result["confusion_matrix"])
    )

    print("\nSaved files:")
    print("models/fraud_model.joblib")
    print("models/model_info.json")
    print("reports/metrics.json")
    print("reports/model_comparison.csv")
    print("reports/all_model_metrics.json")
    print("reports/dashboard_sample.csv")

    print("\nProject training completed successfully!")


# ==========================================
# MAIN EXECUTION
# ==========================================

def main():

    df = load_dataset()

    (
        X_train,
        X_test,
        y_train,
        y_test,
        preprocessing
    ) = prepare_data(df)

    models = create_models(preprocessing)

    results, trained_models = train_models(
        models,
        X_train,
        X_test,
        y_train,
        y_test
    )

    best_name, best_model, best_result = select_best_model(
        results,
        trained_models
    )

    save_outputs(
        best_name,
        best_model,
        best_result,
        results,
        X_test,
        y_test
    )

    print_summary(best_name, best_result)


if __name__ == "__main__":
    main()