from pathlib import Path
import json
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report
)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline

from xgboost import XGBClassifier


ROOT = Path(__file__).resolve().parent

DATA_PATH = ROOT / "data" / "creditcard.csv"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"

MODEL_DIR.mkdir(exist_ok=True)
REPORT_DIR.mkdir(exist_ok=True)


def main():

    print("\nLoading dataset...")

    df = pd.read_csv(DATA_PATH)

    print("Dataset shape:", df.shape)

    X = df.drop(columns=["Class"])
    y = df["Class"].astype(int)

    X = X.apply(pd.to_numeric, errors="coerce")
    X = X.fillna(X.median())

    feature_names = X.columns.tolist()
    medians = X.median()

    print("\nDataset information:")
    print(df.info())

    print("\nClass distribution:")
    print(y.value_counts())

    print("\nFraud percentage:")
    print(round(y.mean() * 100, 4), "%")

    # Exploratory Data Analysis

    plt.figure(figsize=(7, 5))

    sns.countplot(x=y)

    plt.title("Legitimate vs Fraudulent Transactions")
    plt.xlabel("Transaction Class")
    plt.ylabel("Count")

    plt.savefig(REPORT_DIR / "class_distribution.png")
    plt.close()

    plt.figure(figsize=(7, 5))

    sns.histplot(
        df["Amount"],
        bins=50,
        kde=True
    )

    plt.title("Transaction Amount Distribution")

    plt.savefig(REPORT_DIR / "amount_distribution.png")
    plt.close()

    # Train-Test Split

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    print("\nTraining samples:", len(X_train))
    print("Testing samples:", len(X_test))

    minority_count = int(y_train.value_counts().min())

    if minority_count < 2:
        raise ValueError("Not enough fraud samples for SMOTE.")

    k_neighbors = min(5, minority_count - 1)

    # Machine Learning Models

    models = {

        "Logistic Regression": ImbPipeline([
            ("scaler", StandardScaler()),
            ("smote", SMOTE(
                random_state=42,
                k_neighbors=k_neighbors
            )),
            ("classifier", LogisticRegression(
                max_iter=2000,
                random_state=42
            ))
        ]),

        "Random Forest": ImbPipeline([
            ("smote", SMOTE(
                random_state=42,
                k_neighbors=k_neighbors
            )),
            ("classifier", RandomForestClassifier(
                n_estimators=200,
                min_samples_leaf=2,
                n_jobs=-1,
                random_state=42
            ))
        ]),

        "XGBoost": ImbPipeline([
            ("smote", SMOTE(
                random_state=42,
                k_neighbors=k_neighbors
            )),
            ("classifier", XGBClassifier(
                n_estimators=250,
                max_depth=5,
                learning_rate=0.05,
                subsample=0.9,
                colsample_bytree=0.9,
                objective="binary:logistic",
                eval_metric="logloss",
                n_jobs=-1,
                random_state=42
            ))
        ])

    }

    results = []
    trained_models = {}

    # Model Training and Evaluation

    for name, model in models.items():

        print("\nTraining:", name)

        model.fit(X_train, y_train)

        predictions = model.predict(X_test)

        probabilities = model.predict_proba(X_test)[:, 1]

        precision = precision_score(
            y_test, predictions, zero_division=0
        )

        recall = recall_score(
            y_test, predictions, zero_division=0
        )

        f1 = f1_score(
            y_test, predictions, zero_division=0
        )

        roc_auc = roc_auc_score(
            y_test, probabilities
        )

        pr_auc = average_precision_score(
            y_test, probabilities
        )

        results.append({
            "Model": name,
            "Precision": precision,
            "Recall": recall,
            "F1 Score": f1,
            "ROC-AUC": roc_auc,
            "PR-AUC": pr_auc
        })

        trained_models[name] = model

        print("\nClassification Report:")
        print(classification_report(
            y_test,
            predictions,
            zero_division=0
        ))

        print("Confusion Matrix:")
        print(confusion_matrix(y_test, predictions))

        cm = confusion_matrix(y_test, predictions)

        plt.figure(figsize=(6, 5))

        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues"
        )

        plt.title(f"{name} Confusion Matrix")
        plt.xlabel("Predicted")
        plt.ylabel("Actual")

        filename = name.lower().replace(" ", "_")

        plt.savefig(
            REPORT_DIR / f"{filename}_confusion_matrix.png"
        )

        plt.close()

    # Model Comparison

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        by="PR-AUC",
        ascending=False
    )

    print("\nMODEL COMPARISON")
    print(results_df.to_string(index=False))

    results_df.to_csv(
        MODEL_DIR / "model_comparison.csv",
        index=False
    )

    # Select Best Model

    best_model_name = results_df.iloc[0]["Model"]

    best_model = trained_models[best_model_name]

    print("\nBest Model:", best_model_name)

    # Save Model

    joblib.dump(
        best_model,
        MODEL_DIR / "fraud_model.joblib"
    )

    metadata = {
        "model_name": best_model_name,
        "features": feature_names,
        "medians": {
            key: float(value)
            for key, value in medians.items()
        },
        "threshold": 0.5
    }

    with open(
        MODEL_DIR / "metadata.json",
        "w"
    ) as file:

        json.dump(metadata, file, indent=4)

    print("\nModel successfully saved!")

    print("\nTraining completed successfully!")


if __name__ == "__main__":
    main()