# MindPulse IT — Explainable ML Workplace Stress Analysis Platform

Full-stack Flask, SQLAlchemy (SQLite / PostgreSQL-ready), Werkzeug Security, Bootstrap 5, Chart.js, ReportLab, scikit-learn, XGBoost, and SHAP platform for IT workplace stress detection, tracking, and workforce analytics.

## Key Modules
1. **Secure Admin Authentication** (`/login`, `/logout`, `/forgot-password`, `/reset-password/<token>`, `/change-password`):
   - Werkzeug password hashing (never plaintext), CSRF token validation, brute-force account lockout, session expiration (`HttpOnly` + `SameSite=Lax`), show/hide password toggle, Remember Me, and forced first-login password change.
   - Default bootstrap credentials (configurable via `.env` / environment variables; never exposed in frontend HTML): `admin` / `Admin@123`.
2. **Overview Dashboard** (`/`):
   - 8 live KPI cards queried from SQLite (`Admins`, `Employees`, `Assessments`, `PredictionResults`, `AssessmentHistory`, `ActivityLogs`), stress distribution donut chart, high-risk notification bell, and recent activity table.
3. **Employee Management** (`/employees`, `/employees/<id>`):
   - Full CRUD, search, department/role filtering, pagination, delete confirmation, and per-employee assessment history.
4. **Individual Stress Assessment & SHAP Explainability** (`/assess`, `/assessments/<id>`):
   - 6-section assessment form, automatic engineered features (`hours_to_sleep_ratio`, `pressure_support_gap`, `overload_index`), 3-tier classification (`Low` / `Moderate` / `High`), SHAP waterfall (or standardized fallback), risk vs. protective contributors, personalized recommendations, and ReportLab PDF export.
5. **Assessment Tracking** (`/assessments`, `/assessments/export-csv`):
   - Filterable by date range, department, job role, stress category, and risk level with CSV download.
6. **Workforce Analytics** (`/analytics`, `/api/analytics`):
   - 10 live Chart.js visualizations computed directly from database records (distribution donut, dept comparison, monthly trend, role comparison, experience scatter, work mode bar, weekly hours scatter, sleep scatter, high-risk dept bar, activity over time).
7. **Batch Analysis** (`/batch`, `/batch/export/csv`, `/batch/export/pdf`):
   - Supports `.csv`, `.xlsx`, `.xls` uploads with validation, department-level breakdown, and downloadable CSV + PDF reports without overwriting existing employee records.
8. **ML Models & Global SHAP** (`/models-xai`, `/models-xai/retrain`):
   - Compares Logistic Regression, Decision Tree, Random Forest, Gradient Boosting, and XGBoost (when installed) using 5-fold Stratified CV and holdout Accuracy, Precision, Recall, Macro-F1, and ROC-AUC.
9. **Audit Trail & Admin Profile** (`/activity-logs`, `/profile`).

## Windows Quick Start (Command Prompt)
```cmd
cd C:\Users\rravi\Downloads\mindpulse_it_enterprise
pip install -r requirements.txt
python init_db.py --seed
python app.py
```
Then open **`http://127.0.0.1:5000`** in your browser.
- Sign in with `admin` / `Admin@123` (or your `ADMIN_USERNAME` / `ADMIN_PASSWORD` env vars).
- On first login, you will be prompted to set a new strong password (8+ characters).

## Switching to PostgreSQL
Set the environment variable before launching:
```cmd
set DATABASE_URL=postgresql+psycopg2://user:password@localhost:5432/mindpulse
```

## Running Automated Tests
```cmd
python -m pytest tests/test_app.py -v
```

## Responsible AI & Privacy Notice
This application is a voluntary workplace wellness analytics and research platform. It is **not** a clinical diagnostic system and must not be used for employee surveillance or punitive HR decisions.
