"""
Machine Learning & Explainable AI (SHAP) Service for MindPulse AI.
Safely handles environments where Windows Application Control blocks scikit-learn's
OpenMP DLL (_openmp_helpers) by falling back to a zero-DLL pure-Python Logistic model.
"""

from __future__ import annotations

import math
import time
import warnings
from pathlib import Path
from typing import Any

warnings.filterwarnings("ignore")

# Graceful imports (handles both ImportError and Windows Application Control DLL blocks)
try:
    import numpy as np
    import pandas as pd
    HAS_NUMPY_PANDAS = True
except (ImportError, OSError):
    np = None  # type: ignore
    pd = None  # type: ignore
    HAS_NUMPY_PANDAS = False

try:
    import joblib
    HAS_JOBLIB = True
except (ImportError, OSError):
    joblib = None  # type: ignore
    HAS_JOBLIB = False

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAS_MPL = True
except (ImportError, OSError):
    plt = None  # type: ignore
    HAS_MPL = False

try:
    import seaborn as sns
    HAS_SNS = True
except (ImportError, OSError):
    sns = None  # type: ignore
    HAS_SNS = False

try:
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import (
        ConfusionMatrixDisplay,
        accuracy_score,
        average_precision_score,
        f1_score,
        precision_recall_curve,
        precision_score,
        recall_score,
        roc_auc_score,
        roc_curve,
    )
    from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    from sklearn.svm import SVC
    from sklearn.tree import DecisionTreeClassifier
    HAS_SKLEARN = True
except (ImportError, OSError) as _sk_err:
    HAS_SKLEARN = False
    SKLEARN_BLOCK_REASON = f"{type(_sk_err).__name__}: {_sk_err}"
else:
    SKLEARN_BLOCK_REASON = ""

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except (ImportError, OSError):
    HAS_XGB = False

try:
    import shap
    HAS_SHAP = True
except (ImportError, OSError):
    HAS_SHAP = False


REQUIRED_INPUT_FEATURES = [
    "age",
    "years_experience",
    "gender",
    "job_role",
    "work_mode",
    "on_call_duty",
    "weekly_hours",
    "overtime_days_per_month",
    "sleep_hours",
    "daily_screen_hours",
    "meetings_per_day",
    "deadline_pressure",
    "manager_support",
    "work_life_balance",
    "job_satisfaction",
    "physical_activity_days",
    "breaks_per_day",
]

FEATURE_LABELS = {
    "age": "Age",
    "years_experience": "Experience (Years)",
    "weekly_hours": "Weekly Work Hours",
    "overtime_days_per_month": "Overtime Days / Month",
    "sleep_hours": "Avg. Sleep Hours",
    "daily_screen_hours": "Daily Screen Hours",
    "meetings_per_day": "Meetings / Day",
    "deadline_pressure": "Deadline Pressure",
    "manager_support": "Manager Support",
    "work_life_balance": "Work-Life Balance",
    "job_satisfaction": "Job Satisfaction",
    "physical_activity_days": "Exercise Days / Week",
    "breaks_per_day": "Short Breaks / Day",
    "hours_to_sleep_ratio": "Work-to-Sleep Ratio",
    "pressure_support_gap": "Pressure–Support Gap",
    "overload_index": "Overload Index",
    "on_call_duty": "On-Call Duty",
    "job_role": "Job Role",
}

ROLE_WEIGHTS = {
    "DevOps/SRE": 0.45,
    "Project Manager": 0.35,
    "IT Support": 0.30,
    "Software Engineer": 0.20,
    "QA Engineer": 0.10,
    "Data Scientist": 0.05,
}


def compute_engineered_dict(row: dict[str, Any]) -> dict[str, float]:
    sleep_safe = max(float(row.get("sleep_hours", 6.5)), 1.0)
    weekly = float(row.get("weekly_hours", 45.0))
    deadline = float(row.get("deadline_pressure", 3.0))
    support = float(row.get("manager_support", 3.0))
    overtime = float(row.get("overtime_days_per_month", 4.0))
    meetings = float(row.get("meetings_per_day", 3.0))
    return {
        "hours_to_sleep_ratio": round(weekly / (sleep_safe * 7.0), 3),
        "pressure_support_gap": round(deadline - support, 2),
        "overload_index": round(overtime * 0.6 + meetings * 0.4, 2),
    }


def classify_stress_tier(prob: float) -> tuple[str, str]:
    if prob < 0.35:
        return "Low", "Minimal"
    if prob < 0.65:
        return "Moderate", "Elevated"
    return "High", "Critical"


def generate_plain_explanation(
    category: str,
    prob: float,
    risk_factors: list[dict[str, Any]],
    protective_factors: list[dict[str, Any]],
) -> str:
    level_phrase = {
        "Low": "low",
        "Moderate": "moderately elevated",
        "High": "elevated (high)",
    }.get(category, "moderate")
    pos_names = [f["feature"].lower() for f in risk_factors[:2]]
    neg_names = [f["feature"].lower() for f in protective_factors[:2]]
    parts = [f"Your predicted workplace stress risk is {level_phrase} ({prob * 100:.1f}%)."]
    if pos_names and neg_names:
        parts.append(
            f"{' and '.join(pos_names).capitalize()} contributed upward toward this risk score, "
            f"while stronger {' and '.join(neg_names)} helped reduce it."
        )
    elif pos_names:
        parts.append(f"{' and '.join(pos_names).capitalize()} were the primary factors increasing predicted stress risk.")
    elif neg_names:
        parts.append(f"{' and '.join(neg_names).capitalize()} were the primary protective factors keeping predicted risk lower.")
    return " ".join(parts)


def build_recommendations(row: dict[str, Any], prob: float) -> list[str]:
    recs: list[str] = []
    if float(row.get("sleep_hours", 7)) < 6.0:
        recs.append("Sleep Recovery: Averaging under 6 hours/night elevates stress risk. Target 7–8 hours with a consistent evening wind-down.")
    if float(row.get("weekly_hours", 40)) >= 50 or float(row.get("overtime_days_per_month", 0)) >= 8:
        recs.append("Workload Balancing: Sustained overtime and 50+ weekly hours signal overload. Rebalance sprint commitments and defer non-critical tasks.")
    if int(row.get("deadline_pressure", 3)) >= 4 and int(row.get("manager_support", 3)) <= 2:
        recs.append("Pressure–Support Gap: High deadline pressure combined with low manager support drives burnout. Schedule a 1:1 alignment check-in.")
    if int(row.get("work_life_balance", 3)) <= 2:
        recs.append("Work-Life Boundaries: Enable after-hours quiet mode and protect personal recovery time outside shift hours.")
    if float(row.get("meetings_per_day", 3)) >= 6:
        recs.append("Meeting Fatigue: Excessive daily meetings fragment focus. Block 2-hour uninterrupted deep-work periods.")
    if str(row.get("on_call_duty", "No")) == "Yes":
        recs.append("On-Call Recovery: Pair high-alert on-call shifts with compensatory rest and clear escalation handoffs.")
    if int(row.get("physical_activity_days", 3)) <= 1 or int(row.get("breaks_per_day", 2)) <= 1:
        recs.append("Micro-Breaks & Activity: Schedule 5–10 minute screen breaks every 90 minutes and aim for 3+ days/week of physical activity.")
    if not recs:
        if prob >= 0.35:
            recs.append("Preventive Check-In: Multiple moderate indicators combine to raise stress risk. Monitor workload pacing across the next sprint.")
        else:
            recs.append("Maintain Healthy Rhythm: Workload, recovery, and support factors appear well balanced. Keep sleep and break habits steady.")
    return recs


def humanize_feature_name(raw: str) -> str:
    if raw in FEATURE_LABELS:
        return FEATURE_LABELS[raw]
    if "_" in raw:
        parts = raw.split("_", 1)
        return f"{parts[0].replace('_', ' ').title()}: {parts[1]}"
    return raw.replace("_", " ").title()


def _save_bar_chart(contributions: list[dict[str, Any]], output_dir: Path, image_tag: str, method: str) -> str | None:
    if not HAS_MPL:
        return None
    try:
        top_plot = sorted(contributions, key=lambda d: abs(d["impact"]), reverse=True)[:10][::-1]
        chart_file = output_dir / f"explain_{image_tag}.png"
        fig, ax = plt.subplots(figsize=(7.6, 4.1))
        colors = ["#dc2626" if d["impact"] > 0 else "#0f766e" for d in top_plot]
        ax.barh([d["feature"] for d in top_plot], [d["impact"] for d in top_plot], color=colors)
        ax.axvline(0, color="#64748b", lw=1)
        ax.set_xlabel("Contribution Toward High Stress Risk")
        ax.set_title(f"Individual Explanation ({method})")
        plt.tight_layout()
        plt.savefig(chart_file, dpi=150)
        plt.close(fig)
        return chart_file.name
    except Exception:
        return None


def _pure_python_predict_and_explain(raw_row: dict[str, Any], output_dir: Path, image_tag: str | None) -> dict[str, Any]:
    """Zero-DLL pure-Python Logistic Risk Estimator (used when sklearn OpenMP DLL is blocked by OS policy)."""
    eng = compute_engineered_dict(raw_row)
    terms = [
        ("weekly_hours", 0.10 * (float(raw_row.get("weekly_hours", 42)) - 42.0)),
        ("overtime_days_per_month", 0.14 * (float(raw_row.get("overtime_days_per_month", 4)) - 4.0)),
        ("sleep_hours", -0.65 * (float(raw_row.get("sleep_hours", 6.5)) - 6.5)),
        ("daily_screen_hours", 0.18 * (float(raw_row.get("daily_screen_hours", 9.0)) - 9.0)),
        ("meetings_per_day", 0.16 * (float(raw_row.get("meetings_per_day", 3.5)) - 3.5)),
        ("deadline_pressure", 0.55 * (float(raw_row.get("deadline_pressure", 3)) - 3.0)),
        ("manager_support", -0.50 * (float(raw_row.get("manager_support", 3)) - 3.0)),
        ("work_life_balance", -0.58 * (float(raw_row.get("work_life_balance", 3)) - 3.0)),
        ("job_satisfaction", -0.35 * (float(raw_row.get("job_satisfaction", 3)) - 3.0)),
        ("physical_activity_days", -0.22 * (float(raw_row.get("physical_activity_days", 2.5)) - 2.5)),
        ("breaks_per_day", -0.15 * (float(raw_row.get("breaks_per_day", 2)) - 2.0)),
        ("on_call_duty", 0.75 if str(raw_row.get("on_call_duty", "No")) == "Yes" else -0.10),
        ("job_role", ROLE_WEIGHTS.get(str(raw_row.get("job_role", "Software Engineer")), 0.15)),
    ]
    logit = max(-20.0, min(20.0, sum(v for _, v in terms)))
    prob = 1.0 / (1.0 + math.exp(-logit))
    pred_bin = 1 if prob >= 0.5 else 0
    category, risk_level = classify_stress_tier(prob)

    contributions = [
        {"feature": humanize_feature_name(k), "raw_feature": k, "impact": round(float(v), 4)}
        for k, v in terms
    ]
    contributions.sort(key=lambda d: abs(d["impact"]), reverse=True)
    risk_factors = [d for d in contributions if d["impact"] > 0][:5]
    protective_factors = [d for d in contributions if d["impact"] < 0][:5]
    method = "Logistic Log-Odds Impact (Pure-Python Fallback)"
    chart_name = _save_bar_chart(contributions, output_dir, image_tag, method) if image_tag else None

    return {
        "predicted_binary": pred_bin,
        "predicted_category": category,
        "risk_level": risk_level,
        "risk_probability": round(prob, 4),
        "model_name": "LogisticRiskEngine (Pure-Python)",
        "explanation_method": method,
        "explanation_error": SKLEARN_BLOCK_REASON or None,
        "plain_explanation": generate_plain_explanation(category, prob, risk_factors, protective_factors),
        "top_risk_factors": risk_factors,
        "protective_factors": protective_factors,
        "all_contributions": contributions[:12],
        "recommendations": build_recommendations(raw_row, prob),
        "explanation_image": chart_name,
        "hours_to_sleep_ratio": eng["hours_to_sleep_ratio"],
        "pressure_support_gap": eng["pressure_support_gap"],
        "overload_index": eng["overload_index"],
    }


def train_and_save_models(output_dir: Path, data_path: Path | None = None) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    if not (HAS_SKLEARN and HAS_NUMPY_PANDAS and HAS_JOBLIB):
        return {
            "model_name": "LogisticRiskEngine (Pure-Python)",
            "pipeline": None,
            "feature_columns": REQUIRED_INPUT_FEATURES + ["hours_to_sleep_ratio", "pressure_support_gap", "overload_index"],
            "target_column": "stress_level",
            "data_mode": "synthetic_demo",
        }

    if data_path and data_path.exists():
        df = pd.read_csv(data_path)
    else:
        rng = np.random.default_rng(42)
        n = 1200
        age = rng.integers(22, 56, size=n)
        years_exp = np.clip(age - rng.integers(20, 25, size=n), 0, 32)
        weekly_hours = np.clip(rng.normal(46, 8, size=n), 32, 75).round(1)
        overtime_days_month = np.clip(rng.poisson(5.5, size=n), 0, 22)
        sleep_hours = np.clip(rng.normal(6.5, 1.1, size=n), 3.5, 9.5).round(1)
        screen_time_hrs = np.clip(rng.normal(9.5, 1.8, size=n), 5.0, 15.0).round(1)
        meetings_per_day = np.clip(rng.poisson(4.2, size=n), 0, 12)
        deadline_pressure = rng.integers(1, 6, size=n)
        manager_support = rng.integers(1, 6, size=n)
        work_life_balance = rng.integers(1, 6, size=n)
        job_satisfaction = rng.integers(1, 6, size=n)
        physical_activity_days = rng.integers(0, 7, size=n)
        breaks_per_day = rng.integers(0, 6, size=n)
        roles = rng.choice(list(ROLE_WEIGHTS.keys()), size=n)
        work_mode = rng.choice(["Remote", "Hybrid", "Onsite"], size=n, p=[0.32, 0.44, 0.24])
        on_call = rng.choice(["Yes", "No"], size=n, p=[0.30, 0.70])
        gender = rng.choice(["Male", "Female", "Non-binary/Other"], size=n, p=[0.60, 0.36, 0.04])
        role_eff = pd.Series(roles).map(ROLE_WEIGHTS).to_numpy()
        latent = (
            0.10 * (weekly_hours - 42) + 0.14 * (overtime_days_month - 4) - 0.65 * (sleep_hours - 6.5)
            + 0.18 * (screen_time_hrs - 9.0) + 0.16 * (meetings_per_day - 3.5) + 0.55 * (deadline_pressure - 3)
            - 0.50 * (manager_support - 3) - 0.58 * (work_life_balance - 3) - 0.35 * (job_satisfaction - 3)
            - 0.22 * (physical_activity_days - 2.5) - 0.15 * (breaks_per_day - 2)
            + 0.75 * (on_call == "Yes").astype(float) + role_eff + rng.normal(0, 1.15, size=n)
        )
        stress_level = ((1.0 / (1.0 + np.exp(-latent))) >= 0.50).astype(int)
        df = pd.DataFrame({
            "age": age, "years_experience": years_exp, "gender": gender, "job_role": roles,
            "work_mode": work_mode, "on_call_duty": on_call, "weekly_hours": weekly_hours,
            "overtime_days_per_month": overtime_days_month, "sleep_hours": sleep_hours,
            "daily_screen_hours": screen_time_hrs, "meetings_per_day": meetings_per_day,
            "deadline_pressure": deadline_pressure, "manager_support": manager_support,
            "work_life_balance": work_life_balance, "job_satisfaction": job_satisfaction,
            "physical_activity_days": physical_activity_days, "breaks_per_day": breaks_per_day,
            "stress_level": stress_level,
        })
        df.to_csv(output_dir / "synthetic_it_stress.csv", index=False)

    df["hours_to_sleep_ratio"] = (df["weekly_hours"] / (np.maximum(df["sleep_hours"], 1.0) * 7.0)).round(3)
    df["pressure_support_gap"] = (df["deadline_pressure"] - df["manager_support"]).round(2)
    df["overload_index"] = (df["overtime_days_per_month"] * 0.6 + df["meetings_per_day"] * 0.4).round(2)

    X = df.drop(columns=["stress_level"])
    y = df["stress_level"].astype(int)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    num_cols = X_train.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = X_train.select_dtypes(exclude=[np.number]).columns.tolist()
    prep = ColumnTransformer([
        ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), num_cols),
        ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat_cols),
    ])
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    candidates = {
        "LogisticRegression": LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42),
        "DecisionTree": DecisionTreeClassifier(max_depth=6, min_samples_leaf=5, class_weight="balanced", random_state=42),
        "RandomForest": RandomForestClassifier(n_estimators=200, max_depth=10, min_samples_leaf=3, class_weight="balanced", random_state=42, n_jobs=-1),
        "GradientBoosting": GradientBoostingClassifier(n_estimators=200, learning_rate=0.05, max_depth=4, random_state=42),
        "SVM_RBF": SVC(kernel="rbf", C=1.5, probability=True, class_weight="balanced", random_state=42),
    }
    if HAS_XGB:
        candidates["XGBoost"] = XGBClassifier(n_estimators=220, learning_rate=0.05, max_depth=4, subsample=0.85, colsample_bytree=0.85, eval_metric="logloss", random_state=42, n_jobs=-1)

    rows, fitted = [], {}
    for name, clf in candidates.items():
        pipe = Pipeline([("preprocessor", prep), ("classifier", clf)])
        t0 = time.time()
        cv_scores = cross_validate(pipe, X_train, y_train, cv=cv, scoring=["accuracy", "f1_macro", "roc_auc"], n_jobs=-1)
        pipe.fit(X_train, y_train)
        train_sec = round(time.time() - t0, 2)
        preds = pipe.predict(X_test)
        probs = pipe.predict_proba(X_test)[:, 1]
        rows.append({
            "Model": name,
            "CV_Accuracy": round(float(cv_scores["test_accuracy"].mean()), 4),
            "CV_F1_Macro": round(float(cv_scores["test_f1_macro"].mean()), 4),
            "CV_ROC_AUC": round(float(cv_scores["test_roc_auc"].mean()), 4),
            "Test_Accuracy": round(float(accuracy_score(y_test, preds)), 4),
            "Test_Precision": round(float(precision_score(y_test, preds, average="macro", zero_division=0)), 4),
            "Test_Recall": round(float(recall_score(y_test, preds, average="macro", zero_division=0)), 4),
            "Test_F1_Macro": round(float(f1_score(y_test, preds, average="macro", zero_division=0)), 4),
            "Test_F1_Weighted": round(float(f1_score(y_test, preds, average="weighted", zero_division=0)), 4),
            "Test_ROC_AUC": round(float(roc_auc_score(y_test, probs)), 4),
            "Test_PR_AUC": round(float(average_precision_score(y_test, probs)), 4),
            "Train_Time_Sec": train_sec,
        })
        fitted[name] = pipe

    comp_df = pd.DataFrame(rows).sort_values(by=["Test_ROC_AUC", "Test_F1_Macro"], ascending=False).reset_index(drop=True)
    comp_df.to_csv(output_dir / "model_comparison.csv", index=False)
    best_name = comp_df.iloc[0]["Model"]
    best_pipe = fitted[best_name]

    if HAS_MPL and HAS_SNS:
        plt.figure(figsize=(8.8, 4.4))
        melted = comp_df.melt(id_vars="Model", value_vars=["Test_Accuracy", "Test_F1_Macro", "Test_ROC_AUC"], var_name="Metric", value_name="Score")
        sns.barplot(data=melted, x="Model", y="Score", hue="Metric", palette="Blues_d")
        plt.ylim(0.5, 1.02)
        plt.title("Model Evaluation Comparison (Holdout Test Set)")
        plt.xticks(rotation=12, ha="right")
        plt.tight_layout()
        plt.savefig(output_dir / "model_comparison.png", dpi=160)
        plt.close()

        fig, ax = plt.subplots(figsize=(5.0, 4.2))
        ConfusionMatrixDisplay.from_estimator(best_pipe, X_test, y_test, cmap="Blues", ax=ax)
        ax.set_title(f"Confusion Matrix — {best_name}")
        plt.tight_layout()
        plt.savefig(output_dir / f"confusion_matrix_{best_name}.png", dpi=160)
        plt.close()

        fpr, tpr, _ = roc_curve(y_test, best_pipe.predict_proba(X_test)[:, 1])
        auc_val = roc_auc_score(y_test, best_pipe.predict_proba(X_test)[:, 1])
        plt.figure(figsize=(5.2, 4.2))
        plt.plot(fpr, tpr, color="#1d4ed8", lw=2.2, label=f"{best_name} (AUC = {auc_val:.3f})")
        plt.plot([0, 1], [0, 1], color="#94a3b8", lw=1, linestyle="--")
        plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
        plt.title(f"ROC Curve — {best_name}"); plt.legend(loc="lower right")
        plt.tight_layout(); plt.savefig(output_dir / f"roc_curve_{best_name}.png", dpi=160); plt.close()

        pr_prec, pr_rec, _ = precision_recall_curve(y_test, best_pipe.predict_proba(X_test)[:, 1])
        pr_auc = average_precision_score(y_test, best_pipe.predict_proba(X_test)[:, 1])
        plt.figure(figsize=(5.2, 4.2))
        plt.plot(pr_rec, pr_prec, color="#0f766e", lw=2.2, label=f"{best_name} (PR-AUC = {pr_auc:.3f})")
        plt.xlabel("Recall"); plt.ylabel("Precision")
        plt.title(f"Precision-Recall Curve — {best_name}"); plt.legend(loc="lower left")
        plt.tight_layout(); plt.savefig(output_dir / f"pr_curve_{best_name}.png", dpi=160); plt.close()

    bundle = {
        "model_name": best_name,
        "pipeline": best_pipe,
        "feature_columns": list(X_train.columns),
        "target_column": "stress_level",
        "data_mode": "research_dataset" if (data_path and data_path.exists()) else "synthetic_demo",
    }
    joblib.dump(bundle, output_dir / "best_model_pipeline.joblib")
    return bundle


class StressPredictorService:
    """Loads full scikit-learn/SHAP pipeline when available, or seamlessly uses Pure-Python fallback."""

    def __init__(self, model_path: Path, output_dir: Path):
        self.model_path = model_path
        self.output_dir = output_dir
        self.bundle: dict[str, Any] = {}
        self.load_or_train()

    def load_or_train(self) -> None:
        if HAS_SKLEARN and HAS_NUMPY_PANDAS and HAS_JOBLIB:
            try:
                if self.model_path.exists():
                    self.bundle = joblib.load(self.model_path)
                else:
                    self.bundle = train_and_save_models(self.output_dir)
                return
            except Exception as exc:
                print(f"[WARN] Could not load sklearn pipeline ({exc}); using Pure-Python fallback.")
        print(f"[INFO] Running MindPulse AI with Pure-Python Logistic Engine (sklearn unavailable: {SKLEARN_BLOCK_REASON or 'not installed'})")
        self.bundle = train_and_save_models(self.output_dir)

    @property
    def model_name(self) -> str:
        return self.bundle.get("model_name", "LogisticRiskEngine (Pure-Python)")

    @property
    def feature_columns(self) -> list[str]:
        return self.bundle.get("feature_columns", REQUIRED_INPUT_FEATURES)

    def predict_and_explain(self, raw_row: dict[str, Any], image_tag: str | None = None) -> dict[str, Any]:
        pipe = self.bundle.get("pipeline")
        if pipe is None or not (HAS_SKLEARN and HAS_NUMPY_PANDAS):
            return _pure_python_predict_and_explain(raw_row, self.output_dir, image_tag)

        eng = compute_engineered_dict(raw_row)
        row_full = {**raw_row, **eng}
        X_in = pd.DataFrame([row_full])[self.feature_columns]
        pred_bin = int(pipe.predict(X_in)[0])
        prob = float(pipe.predict_proba(X_in)[0, 1]) if hasattr(pipe, "predict_proba") else float(pred_bin)
        category, risk_level = classify_stress_tier(prob)

        prep = pipe.named_steps["preprocessor"]
        clf = pipe.named_steps["classifier"]
        num_cols = X_in.select_dtypes(include=[np.number]).columns.tolist()
        cat_cols = X_in.select_dtypes(exclude=[np.number]).columns.tolist()
        fnames = list(num_cols)
        if cat_cols:
            ohe = prep.named_transformers_["cat"].named_steps["encoder"]
            fnames.extend(ohe.get_feature_names_out(cat_cols).tolist())

        X_t = prep.transform(X_in)
        contributions: list[dict[str, Any]] = []
        shap_error: str | None = None
        method = "Standardized Contribution"
        chart_name: str | None = None

        if HAS_SHAP and self.model_name in {"DecisionTree", "RandomForest", "GradientBoosting", "XGBoost"}:
            try:
                explainer = shap.TreeExplainer(clf)
                sv = explainer(pd.DataFrame(X_t, columns=fnames))
                if len(sv.shape) == 3:
                    sv = sv[:, :, 1]
                vals = np.asarray(sv.values[0], dtype=float)
                method = "SHAP TreeExplainer"
                contributions = [{"feature": humanize_feature_name(fn), "raw_feature": fn, "impact": round(float(v), 4)} for fn, v in zip(fnames, vals)]
                if image_tag and HAS_MPL:
                    chart_file = self.output_dir / f"explain_{image_tag}.png"
                    fig = plt.figure(figsize=(7.6, 4.2))
                    shap.plots.waterfall(sv[0], max_display=10, show=False)
                    plt.tight_layout(); plt.savefig(chart_file, dpi=150, bbox_inches="tight"); plt.close(fig)
                    chart_name = chart_file.name
            except Exception as exc:
                shap_error = f"{type(exc).__name__}: {exc}"
                contributions = []

        if not contributions:
            if hasattr(clf, "coef_"):
                vals = np.asarray(clf.coef_[0], dtype=float) * X_t[0]
                method = "Logistic Coefficient Impact"
            elif hasattr(clf, "feature_importances_"):
                vals = np.asarray(clf.feature_importances_, dtype=float) * np.sign(X_t[0])
                method = "Feature Importance Impact"
            else:
                vals = np.zeros(len(fnames))
            contributions = [{"feature": humanize_feature_name(fn), "raw_feature": fn, "impact": round(float(v), 4)} for fn, v in zip(fnames, vals)]
            if image_tag:
                chart_name = _save_bar_chart(contributions, self.output_dir, image_tag, method)

        contributions.sort(key=lambda d: abs(d["impact"]), reverse=True)
        risk_factors = [d for d in contributions if d["impact"] > 0][:5]
        protective_factors = [d for d in contributions if d["impact"] < 0][:5]

        return {
            "predicted_binary": pred_bin,
            "predicted_category": category,
            "risk_level": risk_level,
            "risk_probability": round(prob, 4),
            "model_name": self.model_name,
            "explanation_method": method,
            "explanation_error": shap_error,
            "plain_explanation": generate_plain_explanation(category, prob, risk_factors, protective_factors),
            "top_risk_factors": risk_factors,
            "protective_factors": protective_factors,
            "all_contributions": contributions[:12],
            "recommendations": build_recommendations(raw_row, prob),
            "explanation_image": chart_name,
            "hours_to_sleep_ratio": eng["hours_to_sleep_ratio"],
            "pressure_support_gap": eng["pressure_support_gap"],
            "overload_index": eng["overload_index"],
        }
