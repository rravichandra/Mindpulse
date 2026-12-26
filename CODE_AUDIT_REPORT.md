# MindPulse AI — Code Audit & Remediation Report

## Verified Findings & Implemented Fixes

| ID | File | Location | Issue | Severity | Status | Verification |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| AUD-01 | `app.py`, `templates/forgot_password.html` | `forgot_password()` | Reset token URL was rendered in HTML and logged in plaintext, enabling account takeover if an attacker knows the admin email. | **Critical** | **Fixed** | Reset URL removed from template & redacted from logs; placeholder note explains SMTP delivery requirement. |
| AUD-02 | `config.py` | `Config.SECRET_KEY` | Static fallback `"dev-change-this-secret-key-before-deploy"` risked session cookie forgery when env var unset. | **Critical** | **Fixed** | Replaced with `os.environ.get("SECRET_KEY") or secrets.token_hex(32)`. |
| AUD-03 | `app.py` | `public_assess()` | No server-side range checks on numeric fields (e.g., negative sleep hours or out-of-range Likert values). | **High** | **Fixed** | Added `_validated_assessment_input()` enforcing strict bounds and allow-lists; rejects invalid ranges with clear error flash. |
| AUD-04 | `ml_service.py` | `train_and_save_models()` | Missing SVM candidate, PR-AUC, weighted F1, training time, PR curve, and explicit `data_mode` (`synthetic_demo` vs `research_dataset`) tag. | **High** | **Fixed** | Added `SVM_RBF`, `average_precision_score`, `Test_F1_Weighted`, `Train_Time_Sec`, `pr_curve_*.png`, and `data_mode` bundle flag. |
| AUD-05 | `ml_service.py` | `predict_and_explain()` | SHAP exceptions were silently swallowed (`except Exception: contributions = []`). | **Medium** | **Fixed** | Records `explanation_error` with exception type/message alongside fallback method label. |
| AUD-06 | `app.py` | After-request middleware | Missing security headers (`X-Content-Type-Options`, `X-Frame-Options`, `Referrer-Policy`). | **Medium** | **Fixed** | Added `add_security_headers()` `@app.after_request` hook. |
| AUD-07 | `templates/assessments.html` | Pagination links | Page links dropped active filter query parameters (`department`, `job_role`, `category`, `date_from`, `date_to`). | **Medium** | **Fixed** | Preserved active query parameters in pagination links. |
| AUD-08 | `app.py` | `log_activity()` | Silent rollback without diagnostic warning on DB logging error. | **Low** | **Fixed** | Prints `[WARN] log_activity failed: ...` on exception. |

## Known Remaining Limitations (Transparent)
- **Research Dataset:** Default pipeline ships with clearly tagged `synthetic_demo` data (1,200 rows) so the platform runs out-of-the-box. Replace with a licensed real-world dataset (e.g., OSMI Mental Health in Tech Survey) for real-world empirical findings; never cite synthetic accuracy as clinical or real-world performance.
- **SMTP Email Delivery:** Forgot-password token generation works securely via `itsdangerous`, and sending reset links requires configuring an external SMTP provider.
- **Sandbox Execution Scope:** `py_compile` passed on all Python modules in this sandbox; `flask`, `flask-login`, `flask-sqlalchemy`, `reportlab`, `scikit-learn`, `xgboost`, and `shap` are not pre-installed here, so run `python -m pytest tests/test_app.py -v` locally after `pip install -r requirements.txt`.
