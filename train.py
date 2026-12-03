"""
train.py
--------
Trains and compares 4 classifiers (Logistic Regression, Random Forest,
Decision Tree, SVM) on the Sleep Quality dataset, then saves the
best-performing model + preprocessing objects for use by gui_app.py.

Run:
    python train.py
"""

import os
import json
import joblib
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")  # safe for headless / VS Code "Run" without a display issue
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from generate_dataset import generate_dataset

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "sleep_data.csv")
MODELS_DIR = os.path.join(BASE_DIR, "models")
OUTPUTS_DIR = os.path.join(BASE_DIR, "outputs")
RANDOM_SEED = 42

os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(OUTPUTS_DIR, exist_ok=True)


def load_data():
    if not os.path.exists(DATA_PATH):
        print("Dataset not found, generating a new one...")
        df = generate_dataset()
        os.makedirs(os.path.dirname(DATA_PATH), exist_ok=True)
        df.to_csv(DATA_PATH, index=False)
    else:
        # keep_default_na=False, na_values=[] prevents pandas from treating the
        # literal string "None" (a valid caffeine_intake category) as a null value.
        df = pd.read_csv(DATA_PATH, keep_default_na=False, na_values=[])
    return df


def preprocess(df):
    df = df.copy()

    caffeine_map = {"None": 0, "Low": 1, "Moderate": 2, "High": 3}
    mood_map = {"Happy": 0, "Neutral": 1, "Sad": 2, "Anxious": 3}
    interruption_map = {"No": 0, "Yes": 1}

    df["caffeine_intake"] = df["caffeine_intake"].map(caffeine_map)
    df["mood_before_sleep"] = df["mood_before_sleep"].map(mood_map)
    df["sleep_interruptions"] = df["sleep_interruptions"].map(interruption_map)

    feature_cols = [
        "sleep_duration_hours",
        "bedtime_hour",
        "wakeup_hour",
        "caffeine_intake",
        "exercise_duration_min",
        "screen_time_min",
        "stress_level",
        "mood_before_sleep",
        "sleep_interruptions",
    ]

    X = df[feature_cols]
    y = df["sleep_quality"]

    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)  # Average/Good/Poor -> 0/1/2 (alphabetical)

    return X, y_encoded, feature_cols, label_encoder, caffeine_map, mood_map, interruption_map


def main():
    df = load_data()
    print(f"Loaded dataset with {len(df)} rows.\n")

    X, y, feature_cols, label_encoder, caffeine_map, mood_map, interruption_map = preprocess(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_SEED, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=RANDOM_SEED),
        "Random Forest": RandomForestClassifier(n_estimators=300, random_state=RANDOM_SEED),
        "Decision Tree": DecisionTreeClassifier(random_state=RANDOM_SEED, max_depth=8),
        "SVM": SVC(kernel="rbf", probability=True, random_state=RANDOM_SEED),
    }

    results = {}
    best_model_name = None
    best_acc = -1.0
    best_model = None

    print("=" * 60)
    print("MODEL TRAINING & EVALUATION")
    print("=" * 60)

    for name, model in models.items():
        # Tree-based models don't need scaling, but scaling doesn't hurt them.
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)
        acc = accuracy_score(y_test, y_pred)
        results[name] = acc

        print(f"\n--- {name} ---")
        print(f"Accuracy: {acc * 100:.2f}%")
        print(
            classification_report(
                y_test, y_pred, target_names=label_encoder.classes_, zero_division=0
            )
        )

        if acc > best_acc:
            best_acc = acc
            best_model_name = name
            best_model = model

    print("=" * 60)
    print("SUMMARY")
    print("=" * 60)
    for name, acc in sorted(results.items(), key=lambda x: -x[1]):
        print(f"{name:22s}: {acc * 100:.2f}%")
    print(f"\nBest model: {best_model_name} ({best_acc * 100:.2f}% accuracy)")

    # ---- Confusion matrix plot for the best model --------------------------
    y_pred_best = best_model.predict(X_test_scaled)
    cm = confusion_matrix(y_test, y_pred_best)
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=label_encoder.classes_,
        yticklabels=label_encoder.classes_,
    )
    plt.title(f"Confusion Matrix - {best_model_name}")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    cm_path = os.path.join(OUTPUTS_DIR, "confusion_matrix.png")
    plt.savefig(cm_path, dpi=150)
    plt.close()

    # ---- Model comparison bar chart -----------------------------------------
    plt.figure(figsize=(7, 5))
    names = list(results.keys())
    accs = [results[n] * 100 for n in names]
    bars = plt.bar(names, accs, color=["#6C63FF", "#4CAF50", "#FF9800", "#03A9F4"])
    plt.ylabel("Accuracy (%)")
    plt.title("Model Accuracy Comparison")
    plt.ylim(0, 100)
    for bar, acc in zip(bars, accs):
        plt.text(bar.get_x() + bar.get_width() / 2, acc + 1, f"{acc:.1f}%", ha="center")
    plt.xticks(rotation=15)
    plt.tight_layout()
    comparison_path = os.path.join(OUTPUTS_DIR, "model_comparison.png")
    plt.savefig(comparison_path, dpi=150)
    plt.close()

    # ---- Save artifacts -------------------------------------------------------
    joblib.dump(best_model, os.path.join(MODELS_DIR, "best_model.pkl"))
    joblib.dump(scaler, os.path.join(MODELS_DIR, "scaler.pkl"))
    joblib.dump(label_encoder, os.path.join(MODELS_DIR, "label_encoder.pkl"))

    meta = {
        "best_model_name": best_model_name,
        "best_accuracy": round(best_acc * 100, 2),
        "all_results": {k: round(v * 100, 2) for k, v in results.items()},
        "feature_cols": feature_cols,
        "caffeine_map": caffeine_map,
        "mood_map": mood_map,
        "interruption_map": interruption_map,
        "classes": label_encoder.classes_.tolist(),
    }
    with open(os.path.join(MODELS_DIR, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    print(f"\nSaved best model ({best_model_name}) to: {MODELS_DIR}\\best_model.pkl")
    print(f"Saved plots to: {OUTPUTS_DIR}")
    print("\nDone. You can now run: python gui_app.py")


if __name__ == "__main__":
    main()
