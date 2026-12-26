"""
Explainable Machine Learning Framework for Workplace Stress Detection
and Analysis Among IT Employees.

Usage:
  1) Quick demo with synthetic IT employee data:
       python stress_detection_xai.py --demo

  2) Run on your own CSV dataset (e.g., OSMI Mental Health in Tech or custom survey):
       python stress_detection_xai.py --data data/it_stress.csv --target stress_level

Outputs (saved in ./outputs/):
  - model_comparison.csv / model_comparison.png
  - confusion_matrix_<best_model>.png
  - roc_curve_<best_model>.png
  - shap_summary_bar.png
  - shap_beeswarm.png
  - shap_waterfall_sample.png
  - lime_explanation_sample.html
  - best_model_pipeline.joblib
"""

from __future__ import annotations

import argparse
import os
import warnings
from pathlib import Path
from typing import Tuple

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore")

# Optional dependencies handled gracefully
try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

try:
    import shap
    HAS_SHAP = True
except ImportError:
    HAS_SHAP = False

try:
    from lime.lime_tabular import LimeTabularExplainer
    HAS_LIME = True
except ImportError:
    HAS_LIME = False


# ---------------------------------------------------------------------------
# 1. Synthetic IT Employee Stress Dataset Generator (for immediate testing)
# ---------------------------------------------------------------------------
def generate_synthetic_it_data(n_samples: int = 1200, random_state: int = 42) -> pd.DataFrame:
    """Create a realistic IT workplace stress survey dataset."""
    rng = np.random.default_rng(random_state)

    age = rng.integers(22, 56, size=n_samples)
    years_exp = np.clip(age - rng.integers(20, 25, size=n_samples), 0, 32)
    weekly_hours = np.clip(rng.normal(46, 8, size=n_samples), 32, 75).round(1)
    overtime_days_month = np.clip(rng.poisson(5.5, size=n_samples), 0, 22)
    sleep_hours = np.clip(rng.normal(6.5, 1.1, size=n_samples), 3.5, 9.5).round(1)
    screen_time_hrs = np.clip(rng.normal(9.5, 1.8, size=n_samples), 5.0, 15.0).round(1)
    meetings_per_day = np.clip(rng.poisson(4.2, size=n_samples), 0, 12)
    deadline_pressure = rng.integers(1, 6, size=n_samples)       # 1 (low) to 5 (very high)
    manager_support = rng.integers(1, 6, size=n_samples)         # 1 (poor) to 5 (excellent)
    work_life_balance = rng.integers(1, 6, size=n_samples)       # 1 (poor) to 5 (excellent)
    job_satisfaction = rng.integers(1, 6, size=n_samples)        # 1 (low) to 5 (high)
    physical_activity_days = rng.integers(0, 7, size=n_samples)  # days/week
    breaks_per_day = rng.integers(0, 6, size=n_samples)

    roles = rng.choice(
        ["Software Engineer", "QA Engineer", "DevOps/SRE", "Data Scientist", "Project Manager", "IT Support"],
        size=n_samples,
        p=[0.38, 0.14, 0.12, 0.12, 0.12, 0.12],
    )
    work_mode = rng.choice(["Remote", "Hybrid", "Onsite"], size=n_samples, p=[0.32, 0.44, 0.24])
    on_call = rng.choice(["Yes", "No"], size=n_samples, p=[0.30, 0.70])
    gender = rng.choice(["Male", "Female", "Non-binary/Other"], size=n_samples, p=[0.60, 0.36, 0.04])

    # Latent stress risk score (domain-informed linear + interaction terms + noise)
    role_effect = pd.Series(roles).map({
        "DevOps/SRE": 0.45,
        "Project Manager": 0.35,
        "Software Engineer": 0.20,
        "Data Scientist": 0.05,
        "QA Engineer": 0.10,
        "IT Support": 0.30,
    }).to_numpy()

    latent = (
        0.10 * (weekly_hours - 42)
        + 0.14 * (overtime_days_month - 4)
        - 0.65 * (sleep_hours - 6.5)
        + 0.18 * (screen_time_hrs - 9.0)
        + 0.16 * (meetings_per_day - 3.5)
        + 0.55 * (deadline_pressure - 3)
        - 0.50 * (manager_support - 3)
        - 0.58 * (work_life_balance - 3)
        - 0.35 * (job_satisfaction - 3)
        - 0.22 * (physical_activity_days - 2.5)
        - 0.15 * (breaks_per_day - 2)
        + 0.75 * (on_call == "Yes").astype(float)
        + role_effect
        + rng.normal(0, 1.15, size=n_samples)
    )

    prob_high_stress = 1.0 / (1.0 + np.exp(-latent))
    stress_level = (prob_high_stress >= 0.50).astype(int)  # 0 = Low/Moderate, 1 = High Stress

    df = pd.DataFrame({
        "age": age,
        "years_experience": years_exp,
        "gender": gender,
        "job_role": roles,
        "work_mode": work_mode,
        "on_call_duty": on_call,
        "weekly_hours": weekly_hours,
        "overtime_days_per_month": overtime_days_month,
        "sleep_hours": sleep_hours,
        "daily_screen_hours": screen_time_hrs,
        "meetings_per_day": meetings_per_day,
        "deadline_pressure": deadline_pressure,
        "manager_support": manager_support,
        "work_life_balance": work_life_balance,
        "job_satisfaction": job_satisfaction,
        "physical_activity_days": physical_activity_days,
        "breaks_per_day": breaks_per_day,
        "stress_level": stress_level,
    })
    return df


# ---------------------------------------------------------------------------
# 2. Data Loading & Feature Engineering
# ---------------------------------------------------------------------------
def add_engineered_features(df: pd.DataFrame, target_col: str) -> pd.DataFrame:
    """Add domain-meaningful interaction features when source columns exist."""
    out = df.copy()
    if {"weekly_hours", "sleep_hours"}.issubset(out.columns):
        out["hours_to_sleep_ratio"] = (out["weekly_hours"] / (out["sleep_hours"] * 7.0)).round(3)
    if {"deadline_pressure", "manager_support"}.issubset(out.columns):
        out["pressure_support_gap"] = out["deadline_pressure"] - out["manager_support"]
    if {"overtime_days_per_month", "meetings_per_day"}.issubset(out.columns):
        out["overload_index"] = (out["overtime_days_per_month"] * 0.6 + out["meetings_per_day"] * 0.4).round(2)
    return out


def build_preprocessor(X: pd.DataFrame) -> Tuple[ColumnTransformer, list[str], list[str]]:
    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = X.select_dtypes(exclude=[np.number]).columns.tolist()

    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", num_pipe, numeric_cols),
            ("cat", cat_pipe, categorical_cols),
        ],
        remainder="drop",
    )
    return preprocessor, numeric_cols, categorical_cols


def get_feature_names(preprocessor: ColumnTransformer, num_cols: list[str], cat_cols: list[str]) -> list[str]:
    names = list(num_cols)
    if cat_cols:
        ohe = preprocessor.named_transformers_["cat"].named_steps["encoder"]
        names.extend(ohe.get_feature_names_out(cat_cols).tolist())
    return names


# ---------------------------------------------------------------------------
# 3. Model Zoo & Benchmarking
# ---------------------------------------------------------------------------
def get_models(random_state: int = 42, is_binary: bool = True) -> dict:
    models = {
        "LogisticRegression": LogisticRegression(max_iter=1000, class_weight="balanced", random_state=random_state),
        "RandomForest": RandomForestClassifier(
            n_estimators=300, max_depth=10, min_samples_leaf=3, class_weight="balanced", random_state=random_state, n_jobs=-1
        ),
        "GradientBoosting": GradientBoostingClassifier(
            n_estimators=200, learning_rate=0.05, max_depth=4, random_state=random_state
        ),
        "SVM_RBF": SVC(kernel="rbf", C=1.5, probability=True, class_weight="balanced", random_state=random_state),
    }
    if HAS_XGB:
        models["XGBoost"] = XGBClassifier(
            n_estimators=250,
            learning_rate=0.05,
            max_depth=4,
            subsample=0.85,
            colsample_bytree=0.85,
            eval_metric="logloss" if is_binary else "mlogloss",
            random_state=random_state,
            n_jobs=-1,
        )
    return models


def evaluate_models(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    preprocessor: ColumnTransformer,
    output_dir: Path,
    random_state: int = 42,
) -> Tuple[str, Pipeline, pd.DataFrame]:
    is_binary = y_train.nunique() == 2
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    scoring = "roc_auc" if is_binary else "f1_macro"

    results = []
    fitted_pipelines = {}

    for name, clf in get_models(random_state=random_state, is_binary=is_binary).items():
        pipe = Pipeline([
            ("preprocessor", preprocessor),
            ("classifier", clf),
        ])

        cv_res = cross_validate(pipe, X_train, y_train, cv=cv, scoring=["accuracy", "f1_macro", scoring], n_jobs=-1)
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)

        row = {
            "Model": name,
            "CV_Accuracy": cv_res["test_accuracy"].mean(),
            "CV_F1_Macro": cv_res["test_f1_macro"].mean(),
            "Test_Accuracy": accuracy_score(y_test, y_pred),
            "Test_Precision": precision_score(y_test, y_pred, average="macro", zero_division=0),
            "Test_Recall": recall_score(y_test, y_pred, average="macro", zero_division=0),
            "Test_F1_Macro": f1_score(y_test, y_pred, average="macro", zero_division=0),
        }

        if is_binary and hasattr(pipe, "predict_proba"):
            y_prob = pipe.predict_proba(X_test)[:, 1]
            row["Test_ROC_AUC"] = roc_auc_score(y_test, y_prob)
        else:
            row["Test_ROC_AUC"] = np.nan

        results.append(row)
        fitted_pipelines[name] = pipe

    results_df = pd.DataFrame(results).sort_values(
        by="Test_ROC_AUC" if is_binary else "Test_F1_Macro", ascending=False
    ).reset_index(drop=True)

    results_df.to_csv(output_dir / "model_comparison.csv", index=False)

    # Bar chart comparison
    plt.figure(figsize=(9, 4.8))
    plot_cols = ["Test_Accuracy", "Test_F1_Macro"] + (["Test_ROC_AUC"] if is_binary else [])
    melted = results_df.melt(id_vars="Model", value_vars=plot_cols, var_name="Metric", value_name="Score")
    sns.barplot(data=melted, x="Model", y="Score", hue="Metric", palette="viridis")
    plt.ylim(0.5, 1.02)
    plt.title("Model Performance Comparison (Test Set)")
    plt.xticks(rotation=15, ha="right")
    plt.tight_layout()
    plt.savefig(output_dir / "model_comparison.png", dpi=180)
    plt.close()

    best_name = results_df.iloc[0]["Model"]
    best_pipe = fitted_pipelines[best_name]

    # Confusion Matrix
    fig, ax = plt.subplots(figsize=(5.2, 4.5))
    ConfusionMatrixDisplay.from_estimator(best_pipe, X_test, y_test, cmap="Blues", ax=ax)
    ax.set_title(f"Confusion Matrix — {best_name}")
    plt.tight_layout()
    plt.savefig(output_dir / f"confusion_matrix_{best_name}.png", dpi=180)
    plt.close()

    # ROC Curve (binary)
    if is_binary and hasattr(best_pipe, "predict_proba"):
        y_prob = best_pipe.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        auc = roc_auc_score(y_test, y_prob)
        plt.figure(figsize=(5.5, 4.5))
        plt.plot(fpr, tpr, color="#1f77b4", lw=2, label=f"{best_name} (AUC = {auc:.3f})")
        plt.plot([0, 1], [0, 1], color="gray", lw=1, linestyle="--")
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.title(f"ROC Curve — {best_name}")
        plt.legend(loc="lower right")
        plt.tight_layout()
        plt.savefig(output_dir / f"roc_curve_{best_name}.png", dpi=180)
        plt.close()

    print("\n=== Classification Report (Best Model:", best_name, ") ===")
    print(classification_report(y_test, best_pipe.predict(X_test)))

    return best_name, best_pipe, results_df


# ---------------------------------------------------------------------------
# 4. Explainability Layer (SHAP + LIME + Permutation Fallback)
# ---------------------------------------------------------------------------
def run_explainability(
    best_name: str,
    best_pipe: Pipeline,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    num_cols: list[str],
    cat_cols: list[str],
    output_dir: Path,
) -> None:
    prep = best_pipe.named_steps["preprocessor"]
    clf = best_pipe.named_steps["classifier"]
    feature_names = get_feature_names(prep, num_cols, cat_cols)

    X_train_t = prep.transform(X_train)
    X_test_t = prep.transform(X_test)
    X_test_df = pd.DataFrame(X_test_t, columns=feature_names)

    # Global & Local SHAP
    if HAS_SHAP:
        try:
            print("\nGenerating SHAP explanations...")
            if best_name in {"RandomForest", "GradientBoosting", "XGBoost"}:
                explainer = shap.TreeExplainer(clf)
                shap_values = explainer(X_test_df)
                # Handle binary classifiers returning (n, f, 2)
                if len(shap_values.shape) == 3:
                    shap_values = shap_values[:, :, 1]
            else:
                background = shap.sample(pd.DataFrame(X_train_t, columns=feature_names), min(100, len(X_train_t)), random_state=42)
                explainer = shap.Explainer(clf.predict_proba, background)
                shap_values = explainer(X_test_df.iloc[:150])
                if len(shap_values.shape) == 3:
                    shap_values = shap_values[:, :, 1]

            plt.figure(figsize=(8.5, 5.5))
            shap.plots.bar(shap_values, max_display=15, show=False)
            plt.title(f"Global Feature Importance (SHAP Bar) — {best_name}")
            plt.tight_layout()
            plt.savefig(output_dir / "shap_summary_bar.png", dpi=180, bbox_inches="tight")
            plt.close()

            plt.figure(figsize=(8.5, 5.5))
            shap.plots.beeswarm(shap_values, max_display=15, show=False)
            plt.title(f"SHAP Beeswarm Plot — {best_name}")
            plt.tight_layout()
            plt.savefig(output_dir / "shap_beeswarm.png", dpi=180, bbox_inches="tight")
            plt.close()

            # Local waterfall explanation for the first test employee
            plt.figure(figsize=(8.5, 5.0))
            shap.plots.waterfall(shap_values[0], max_display=12, show=False)
            plt.title("Single Employee Prediction Explanation (SHAP Waterfall)")
            plt.tight_layout()
            plt.savefig(output_dir / "shap_waterfall_sample.png", dpi=180, bbox_inches="tight")
            plt.close()
        except Exception as exc:
            print(f"[WARN] SHAP generation skipped due to: {exc}")
    else:
        print("\n[INFO] 'shap' not installed; generating permutation importance fallback.")
        perm = permutation_importance(best_pipe, X_test, y_test, n_repeats=10, random_state=42, n_jobs=-1)
        imp_df = pd.DataFrame({"Feature": X_test.columns, "Importance": perm.importances_mean}).sort_values(
            "Importance", ascending=False
        ).head(15)
        plt.figure(figsize=(8.5, 5.0))
        sns.barplot(data=imp_df, x="Importance", y="Feature", palette="mako")
        plt.title(f"Permutation Feature Importance — {best_name}")
        plt.tight_layout()
        plt.savefig(output_dir / "permutation_importance.png", dpi=180)
        plt.close()

    # Local LIME Explanation
    if HAS_LIME:
        try:
            print("Generating LIME local explanation...")
            lime_exp = LimeTabularExplainer(
                training_data=X_train_t,
                feature_names=feature_names,
                class_names=[str(c) for c in sorted(y_test.unique())],
                mode="classification",
                random_state=42,
            )
            explanation = lime_exp.explain_instance(
                data_row=X_test_t[0],
                predict_fn=clf.predict_proba,
                num_features=10,
            )
            explanation.save_to_file(str(output_dir / "lime_explanation_sample.html"))
        except Exception as exc:
            print(f"[WARN] LIME generation skipped due to: {exc}")
    else:
        print("[INFO] 'lime' not installed; skipping LIME HTML export.")


# ---------------------------------------------------------------------------
# 5. Main Entrypoint
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="Explainable ML for IT Employee Workplace Stress Detection")
    parser.add_argument("--data", type=str, default="", help="Path to CSV dataset")
    parser.add_argument("--target", type=str, default="stress_level", help="Target column name")
    parser.add_argument("--demo", action="store_true", help="Run using synthetic IT employee dataset")
    parser.add_argument("--output-dir", type=str, default="outputs", help="Directory for charts and saved model")
    parser.add_argument("--test-size", type=float, default=0.2, help="Test split fraction")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.data and os.path.exists(args.data):
        print(f"Loading dataset from: {args.data}")
        df = pd.read_csv(args.data)
    else:
        print("Running in DEMO mode with synthetic IT employee dataset (1,200 rows)...")
        df = generate_synthetic_it_data(n_samples=1200, random_state=42)
        df.to_csv(output_dir / "synthetic_it_stress.csv", index=False)

    if args.target not in df.columns:
        raise ValueError(f"Target column '{args.target}' not found. Available columns: {list(df.columns)}")

    df = df.dropna(subset=[args.target]).reset_index(drop=True)
    df = add_engineered_features(df, target_col=args.target)

    X = df.drop(columns=[args.target])
    y = df[args.target]

    print(f"Dataset shape: {df.shape} | Target distribution:\n{y.value_counts(normalize=True).round(3)}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, stratify=y, random_state=42
    )

    preprocessor, num_cols, cat_cols = build_preprocessor(X_train)
    best_name, best_pipe, results_df = evaluate_models(
        X_train, X_test, y_train, y_test, preprocessor, output_dir
    )

    print("\n=== Model Comparison Summary ===")
    print(results_df.to_string(index=False))

    run_explainability(best_name, best_pipe, X_train, X_test, y_test, num_cols, cat_cols, output_dir)

    model_path = output_dir / "best_model_pipeline.joblib"
    joblib.dump(
        {
            "model_name": best_name,
            "pipeline": best_pipe,
            "feature_columns": list(X_train.columns),
            "target_column": args.target,
        },
        model_path,
    )
    print(f"\nSaved best model ({best_name}) to: {model_path}")
    print(f"All reports & plots saved in: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
