
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from typing import Optional, Tuple
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import confusion_matrix
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
    roc_curve,
)

# ------------------ File Paths (defaults) ------------------
TARGET = "heart_attack"
RANDOM_STATE = 42


# ------------------ Utility Functions ------------------
def safe_read_csv(path: str) -> Optional[pd.DataFrame]:
    """Return DataFrame if file exists, otherwise return None (no crash)."""
    if not path:
        return None
    if not os.path.exists(path):
        print(f"[WARNING] File not found, skipping: {path}")
        return None
    try:
        return pd.read_csv(path)
    except Exception as e:
        print(f"[WARNING] Failed to read {path}. Skipping. Error: {e}")
        return None


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    """Build preprocessing for numeric + categorical features."""
    numeric_features = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_features = X.select_dtypes(exclude=[np.number]).columns.tolist()

    print("\nNumeric features:", numeric_features)
    print("Categorical features:", categorical_features)

    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_features),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
        ]
    )


def build_nn_model(preprocessor, activation="relu"):
    nn = MLPClassifier(
        hidden_layer_sizes=(32, 16),
        activation=activation,   # ←use the provided activation
        solver="adam",
        alpha=1e-4,
        learning_rate="adaptive",
        max_iter=300,
        random_state=RANDOM_STATE,
    )
    return Pipeline([
        ("preprocess", preprocessor),
        ("nn", nn)
    ])


def save_roc_plot(y_true: pd.Series, y_proba: np.ndarray, auc: float, title: str, filename: str):
    """Save a standalone ROC plot."""
    fpr, tpr, _ = roc_curve(y_true, y_proba)

    plt.figure()
    plt.plot(fpr, tpr, label=f"AUC = {auc:.3f}")
    plt.plot([0, 1], [0, 1], "--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(filename, dpi=300)
    plt.close()
    print(f"Saved ROC figure -> {filename}")


def save_bar_plot(labels, values, title, filename):
    """Save a standalone bar chart."""
    plt.figure()
    plt.bar(labels, values)
    for i, v in enumerate(values):
        plt.text(i, v + 0.02, f"{v:.2f}", ha="center")
    plt.ylim(0, 1)
    plt.ylabel("Heart Attack Rate")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(filename, dpi=300)
    plt.close()
    print(f"Saved bar chart -> {filename}")

def save_validation_curve_hidden_size(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    preprocessor,
    activation: str = "relu",
    hidden_sizes=(8, 16, 32, 64, 128),
    second_layer: int = 16,
    filename: str = "NN_validation_curve_hidden_size.png",
):
    """
    Validation curve for NN model complexity:
    vary the number of neurons in the FIRST hidden layer and compare
    training vs validation error (1 - accuracy).
    """

    train_errors = []
    val_errors = []

    for h in hidden_sizes:
        nn = MLPClassifier(
            hidden_layer_sizes=(h, second_layer),
            activation=activation,
            solver="adam",
            alpha=1e-4,
            learning_rate="adaptive",
            max_iter=300,
            random_state=RANDOM_STATE,
        )

        model = Pipeline([
            ("preprocess", preprocessor),
            ("nn", nn)
        ])

        model.fit(X_train, y_train)

        train_acc = accuracy_score(y_train, model.predict(X_train))
        val_acc = accuracy_score(y_val, model.predict(X_val))

        train_errors.append(1 - train_acc)
        val_errors.append(1 - val_acc)

    # Plot
    plt.figure()
    plt.plot(hidden_sizes, train_errors, marker="o", label="Training Error")
    plt.plot(hidden_sizes, val_errors, marker="o", label="Validation Error")
    plt.xlabel("Hidden Layer Size (First Hidden Layer)")
    plt.ylabel("Error Rate (1 - Accuracy)")
    plt.title("Validation Curve: Neural Network Model Complexity")
    plt.legend()
    plt.tight_layout()
    plt.savefig(filename, dpi=300)
    plt.close()
    print(f"Saved validation curve -> {filename}")



def compute_clinically_normal_rates(df: pd.DataFrame) -> Tuple[float, float, float]:
    male   = df["gender"] == 1
    female = df["gender"] == 2

    normal_bp = (df["blood_pressure_systolic"] < 120) & (df["blood_pressure_diastolic"] < 80)
    normal_fbs = df["fasting_blood_sugar"] < 100
    normal_tc = df["cholesterol_level"] < 200
    normal_hdl = (male & (df["cholesterol_hdl"] > 40)) | (female & (df["cholesterol_hdl"] > 50))
    normal_ldl = df["cholesterol_ldl"] < 130
    normal_trig = df["triglycerides"] < 150
    normal_waist = (male & (df["waist_circumference"] < 102)) | (female & (df["waist_circumference"] < 88))
    normal_ekg = df["EKG_results"] == 1

    no_history = (
        (df["hypertension"] == 0) &
        (df["diabetes"] == 0) &
        (df["obesity"] == 0) &
        (df["previous_heart_disease"] == 0)
    )

    clinically_normal = (
        normal_bp & normal_fbs & normal_tc & normal_hdl &
        normal_ldl & normal_trig & normal_waist & normal_ekg &
        no_history
    )

    overall_rate = df[TARGET].mean()
    normal_rate = df.loc[clinically_normal, TARGET].mean()
    non_normal_rate = df.loc[~clinically_normal, TARGET].mean()

    return overall_rate, normal_rate, non_normal_rate

def evaluate_split(name, X, y, model):
    print(f"\n===== {name} RESULTS =====")

    y_pred = model.predict(X)
    y_proba = model.predict_proba(X)[:, 1]

    acc = accuracy_score(y, y_pred)
    auc = roc_auc_score(y, y_proba)
    cm = confusion_matrix(y, y_pred)

    print(f"{name} Accuracy: {acc:.4f}")
    print(f"{name} ROC AUC : {auc:.4f}")
    print("\nConfusion Matrix:\n", cm)
    print("\nClassification Report:\n", classification_report(y, y_pred))

    return acc, auc, cm, y_proba

def plot_confusion_matrix(cm, title, filename):
    plt.figure()
    plt.imshow(cm, cmap="Blues", interpolation="nearest")
    plt.title(title)
    plt.colorbar()

    ax = plt.gca()
    for spine in ax.spines.values():
        spine.set_visible(False)


    tick_marks = np.arange(2)
    plt.xticks(tick_marks, ["Predicted 0", "Predicted 1"])
    plt.yticks(tick_marks, ["Actual 0", "Actual 1"])

    thresh = cm.max() / 2.0
    for i in range(2):
        for j in range(2):
            plt.text(
                j, i, str(cm[i, j]),
                ha="center", va="center",
                color="white" if cm[i, j] > thresh else "black"
            )

    plt.ylabel("True Label")
    plt.xlabel("Predicted Label")
    plt.tight_layout()
    plt.savefig(filename, dpi=300)
    plt.close()
    print(f"[Saved] {filename}")


# ------------------ Main ------------------
def main():
    # 1) load data
    train_df = safe_read_csv("clean_train_70.csv")
    val_df   = safe_read_csv("clean_val_15.csv")
    test_df  = safe_read_csv("clean_test_15.csv")

    # 2) split X / y
    X_train, y_train = train_df.drop(columns=[TARGET]), train_df[TARGET]
    X_val, y_val     = val_df.drop(columns=[TARGET]),   val_df[TARGET]
    X_test, y_test   = test_df.drop(columns=[TARGET]),  test_df[TARGET]

    datasets = {
        "train": (X_train, y_train),
        "validation": (X_val, y_val),
        "test": (X_test, y_test),
    }

    # 3) preprocessing
    preprocessor = build_preprocessor(X_train)
    
    # 3.5) Validation curve (model complexity)
    save_validation_curve_hidden_size(
        X_train=X_train, y_train=y_train,
        X_val=X_val, y_val=y_val,
        preprocessor=preprocessor,
        activation="relu",                 # fixed activation
        hidden_sizes=(8, 16, 32, 64, 128),
        second_layer=16,
        filename="NN_validation_curve_hidden_size.png",
    )
    
    # 4) Heart attack rate bar charts (same structure for all splits)
    rate_labels = ["Overall", "Clinically Normal", "Clinically Non-normal"]

    for split_name, df_split in [
        ("train", train_df),
        ("validation", val_df),
        ("test", test_df),
    ]:
        if df_split is None:
            print(f"[WARNING] {split_name} dataframe is None, skipping bar chart.")
            continue

        overall_rate, normal_rate, non_normal_rate = compute_clinically_normal_rates(df_split)

        save_bar_plot(
            labels=rate_labels,
            values=[overall_rate, normal_rate, non_normal_rate],
            title=f"Heart Attack Rate ({split_name.upper()})",
            filename=f"HeartAttackRate_{split_name}.png",
        )

    # 5) activation comparison
    activations = ["relu", "tanh", "logistic"]
    summary = []

    for act in activations:
        print(f"\n=== Training NN | activation = {act} ===")
        model = build_nn_model(preprocessor, activation=act)
        model.fit(X_train, y_train)

        for split_name, (X_s, y_s) in datasets.items():
            acc, auc, cm, y_proba = evaluate_split(split_name, X_s, y_s, model)

            save_roc_plot(
                y_true=y_s,
                y_proba=y_proba,
                auc=auc,
                title=f"ROC | {split_name.upper()} | act={act} | AUC={auc:.3f}",
                filename=f"ROC_{act}_{split_name}.png",
            )

            plot_confusion_matrix(
                cm,
                title=f"CM | {split_name.upper()} | act={act}",
                filename=f"ConfusionMatrix_{act}_{split_name}.png",
            )

            tn, fp, fn, tp = cm.ravel()
            summary.append({
                "activation": act,
                "split": split_name,
                "TN": tn, "FP": fp, "FN": fn, "TP": tp,
                "accuracy": acc,
                "auc": auc,
            })

    pd.DataFrame(summary).to_csv("NN_activation_summary.csv", index=False)

if __name__ == "__main__":
    main()
