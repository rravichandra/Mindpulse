"""
MindPulse IT — Enterprise Explainable ML Workplace Stress Analytics Platform.
Flask backend with SQLite/PostgreSQL SQLAlchemy ORM, Flask-Login authentication,
CSRF protection, RBAC, SHAP explainability, Chart.js analytics APIs, and ReportLab PDF export.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import re
import secrets
import time
import uuid
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from functools import wraps
from pathlib import Path
from typing import Any

import pandas as pd
from flask import (
    current_app,
    Flask,
    Response,
    abort,
    flash,
    jsonify,
    redirect,
    render_template,
    request,
    send_file,
    send_from_directory,
    session,
    url_for,
)
from flask_login import (
    LoginManager,
    current_user,
    login_required,
    login_user,
    logout_user,
)
from itsdangerous import BadSignature, SignatureExpired, URLSafeTimedSerializer
from sqlalchemy import func, text
from werkzeug.utils import secure_filename

from config import Config
from init_db import create_tables_and_admin, seed_sample_records
from ml_service import REQUIRED_INPUT_FEATURES, StressPredictorService, train_and_save_models
from models import (
    ActivityLog,
    Admin,
    ApplicationEvent,
    Assessment,
    AssessmentHistory,
    Employee,
    ModelVersion,
    PredictionResult,
    RecoveryGoal,
    DatabaseBackup,
    SystemSetting,
    SystemError,
    User,
    db,
)
from report_service import generate_batch_summary_pdf, generate_executive_pdf, generate_individual_pdf, generate_public_pdf

DEPARTMENTS = ["Engineering", "Cloud & SRE", "Data & AI", "Quality Assurance", "Delivery", "IT Operations"]
JOB_ROLES = ["Software Engineer", "QA Engineer", "DevOps/SRE", "Data Scientist", "Project Manager", "IT Support"]
WORK_MODES = ["Hybrid", "Remote", "Onsite"]
GENDERS = ["Male", "Female", "Non-binary/Other"]


def utcnow() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


def log_activity(action: str, entity_type: str | None = None, entity_id: str | None = None, details: str = "") -> None:
    try:
        entry = ActivityLog(
            admin_id=current_user.id if getattr(current_user, "is_authenticated", False) else None,
            action=action,
            entity_type=entity_type,
            entity_id=str(entity_id) if entity_id is not None else None,
            details=details,
            ip_address=request.remote_addr if request else None,
        )
        db.session.add(entry)
        db.session.commit()
    except Exception as exc:
        db.session.rollback()
        print(f"[WARN] log_activity failed: {exc}")


def _is_strong_password(pw: str) -> tuple[bool, str]:
    if len(pw) < 10:
        return False, "Password must be at least 10 characters long."
    if not re.search(r"[A-Z]", pw):
        return False, "Password must contain at least one uppercase letter."
    if not re.search(r"[a-z]", pw):
        return False, "Password must contain at least one lowercase letter."
    if not re.search(r"[0-9]", pw):
        return False, "Password must contain at least one digit."
    if not re.search(r"[^A-Za-z0-9]", pw):
        return False, "Password must contain at least one special character."
    return True, ""


def _client_ua_hash() -> str:
    ua = request.headers.get("User-Agent", "")
    return hashlib.sha256(ua.encode("utf-8")).hexdigest()[:24]


def admin_required(fn):
    @wraps(fn)
    def wrapper(*args, **kwargs):
        if not current_user.is_authenticated:
            flash("Please sign in with authorized administrator credentials.", "warning")
            return redirect(url_for("login"))
        if getattr(current_user, "role", None) != "admin":
            log_activity("UNAUTHORIZED_ACCESS_ATTEMPT", "Route", request.path, f"Non-admin role blocked from {request.path}")
            abort(403)
        # Enforce admin session User-Agent binding & idle timeout
        expected_ua = session.get("_admin_ua_hash")
        if expected_ua and not secrets.compare_digest(expected_ua, _client_ua_hash()):
            logout_user()
            session.clear()
            log_activity("SESSION_MISMATCH", "Admin", request.path, "Admin session terminated due to client fingerprint change")
            flash("Your admin session ended due to a security check. Please sign in again.", "warning")
            return redirect(url_for("login"))
        now_ts = int(utcnow().timestamp())
        last_seen = session.get("_admin_last_seen")
        max_idle = int(current_app.config.get("ADMIN_SESSION_TIMEOUT_MINUTES", 30)) * 60
        if last_seen and (now_ts - int(last_seen)) > max_idle:
            logout_user()
            session.clear()
            flash("Admin session expired after inactivity. Please sign in again.", "info")
            return redirect(url_for("login"))
        session["_admin_last_seen"] = now_ts
        if getattr(current_user, "must_change_password", False) and request.endpoint not in {"change_password", "logout", "static"}:
            flash("For security, please change the default password before continuing.", "warning")
            return redirect(url_for("change_password"))
        return fn(*args, **kwargs)
    return wrapper


def user_required(fn):
    @wraps(fn)
    def wrapper(*args, **kwargs):
        if not current_user.is_authenticated:
            flash("Please sign in or create an account before taking the stress assessment.", "info")
            return redirect(url_for("user_login"))
        return fn(*args, **kwargs)
    return wrapper


def create_app(test_config: dict[str, Any] | None = None) -> Flask:
    app = Flask(__name__)
    app.config.from_object(Config)
    app.config['START_TIME'] = time.time()
    if test_config:
        app.config.update(test_config)

    db.init_app(app)

    login_manager = LoginManager()
    login_manager.login_view = "login"
    login_manager.login_message = "Please sign in as an administrator to access this page."
    login_manager.login_message_category = "warning"
    login_manager.init_app(app)

    @login_manager.user_loader
    def load_user(user_id: str):
        if ":" in user_id:
            kind, raw_id = user_id.split(":", 1)
            if kind == "admin":
                return db.session.get(Admin, int(raw_id))
            if kind == "user":
                return db.session.get(User, int(raw_id))
        return db.session.get(Admin, int(user_id))

    # Load or initialize ML predictor
    if not app.config.get("TESTING", False):
        predictor = StressPredictorService(app.config["MODEL_PATH"], app.config["OUTPUT_DIR"])
        app.extensions["predictor"] = predictor
    else:
        app.extensions["predictor"] = StressPredictorService(app.config["MODEL_PATH"], app.config["OUTPUT_DIR"])

    serializer = URLSafeTimedSerializer(app.config["SECRET_KEY"])

    # Lightweight built-in CSRF protection (no external Flask-WTF failure points)

    @app.after_request
    def add_security_headers(response):
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
        response.headers["X-XSS-Protection"] = "1; mode=block"
        response.headers["Permissions-Policy"] = "geolocation=(), microphone=(), camera=()"
        admin_prefix = (app.config.get("ADMIN_LOGIN_PATH") or "/admin/login").rstrip("/")
        if request.path.startswith("/admin") or request.path == admin_prefix:
            response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
            response.headers["Pragma"] = "no-cache"
            response.headers["X-Robots-Tag"] = "noindex, nofollow"
        return response

    def _validated_assessment_input(form, fallback=None) -> dict:
        fb = fallback or {}
        def bounded_int(key, lo, hi, default):
            raw = form.get(key, default)
            val = int(raw)
            if not (lo <= val <= hi):
                raise ValueError(f"{key.replace('_', ' ').title()} must be between {lo} and {hi}.")
            return val
        def bounded_float(key, lo, hi, default):
            raw = form.get(key, default)
            val = float(raw)
            if not (lo <= val <= hi):
                raise ValueError(f"{key.replace('_', ' ').title()} must be between {lo} and {hi}.")
            return round(val, 2)
        return {
            "age": bounded_int("age", 18, 70, fb.get("age", 28)),
            "years_experience": bounded_float("years_experience", 0, 45, fb.get("years_experience", 4)),
            "gender": form.get("gender", fb.get("gender", "Male")) if form.get("gender", fb.get("gender", "Male")) in GENDERS else "Male",
            "job_role": form.get("job_role", fb.get("job_role", "Software Engineer")) if form.get("job_role", fb.get("job_role", "Software Engineer")) in JOB_ROLES else "Software Engineer",
            "work_mode": form.get("work_mode", fb.get("work_mode", "Hybrid")) if form.get("work_mode", fb.get("work_mode", "Hybrid")) in WORK_MODES else "Hybrid",
            "on_call_duty": "Yes" if form.get("on_call_duty", fb.get("on_call_duty", "No")) == "Yes" else "No",
            "weekly_hours": bounded_float("weekly_hours", 10, 100, 46),
            "overtime_days_per_month": bounded_float("overtime_days_per_month", 0, 31, 4),
            "sleep_hours": bounded_float("sleep_hours", 1, 16, 6.5),
            "daily_screen_hours": bounded_float("daily_screen_hours", 0, 20, 9.5),
            "meetings_per_day": bounded_float("meetings_per_day", 0, 20, 4),
            "deadline_pressure": bounded_int("deadline_pressure", 1, 5, 3),
            "manager_support": bounded_int("manager_support", 1, 5, 3),
            "work_life_balance": bounded_int("work_life_balance", 1, 5, 3),
            "job_satisfaction": bounded_int("job_satisfaction", 1, 5, 3),
            "physical_activity_days": bounded_int("physical_activity_days", 0, 7, 2),
            "breaks_per_day": bounded_int("breaks_per_day", 0, 20, 2),
        }

    @app.before_request
    def ensure_csrf_token():
        if "csrf_token" not in session:
            session["csrf_token"] = secrets.token_hex(24)
        if request.method == "POST" and not app.config.get("WTF_CSRF_DISABLED", False):
            submitted = request.form.get("csrf_token") or request.headers.get("X-CSRFToken")
            if not submitted or not secrets.compare_digest(submitted, session["csrf_token"]):
                flash("Security token mismatch or expired session. Please try again.", "danger")
                return redirect(request.referrer or url_for("login"))

    @app.context_processor
    def inject_globals():
        high_risk_alerts = []
        if getattr(current_user, "is_authenticated", False) and getattr(current_user, "role", None) == "admin":
            high_risk_alerts = (
                db.session.query(Assessment, Employee, PredictionResult)
                .outerjoin(Employee, Assessment.employee_id == Employee.id)
                .join(PredictionResult, PredictionResult.assessment_id == Assessment.id)
                .filter(PredictionResult.predicted_category == "High")
                .order_by(Assessment.assessment_date.desc())
                .limit(5)
                .all()
            )
        return {
            "csrf_token": session.get("csrf_token", ""),
            "high_risk_alerts": high_risk_alerts,
            "departments": DEPARTMENTS,
            "job_roles": JOB_ROLES,
            "work_modes": WORK_MODES,
            "genders": GENDERS,
            "active_model_name": app.extensions["predictor"].model_name,
            "admin_passkey_required": bool(app.config.get("ADMIN_ACCESS_KEY")),
        }

    # Bootstrap database & default admin
    create_tables_and_admin(app)
    db_label = app.config.get("DB_BACKEND_LABEL", "SQLite")
    if "fallback" in db_label.lower():
        print("[WARN] DATABASE_URL is not set — using local SQLite fallback (data resets on Render redeploy).")
    else:
        print(f"[OK] Persistent database active: {db_label}")

    # -----------------------------------------------------------------------
    # Authentication Routes
    # -----------------------------------------------------------------------
    admin_login_path = app.config.get("ADMIN_LOGIN_PATH") or "/admin/login"
    if not admin_login_path.startswith("/"):
        admin_login_path = "/" + admin_login_path

    @app.route(admin_login_path, methods=["GET", "POST"])
    def login():
        if current_user.is_authenticated and getattr(current_user, "role", None) == "admin":
            return redirect(url_for("dashboard"))

        if request.method == "POST":
            identifier = request.form.get("username", "").strip()
            password = request.form.get("password", "")
            access_key = request.form.get("access_key", "")
            client_ip = request.headers.get("X-Forwarded-For", request.remote_addr or "unknown").split(",")[0].strip()

            if not identifier or not password:
                flash("Please enter both username/email and password.", "danger")
                return render_template("login.html")

            admin = Admin.query.filter(
                (Admin.username == identifier) | (Admin.email == identifier)
            ).first()

            now = utcnow()
            if admin and admin.locked_until and admin.locked_until > now:
                mins_left = max(1, int((admin.locked_until - now).total_seconds() // 60) + 1)
                flash(f"Account temporarily locked due to repeated failed attempts. Try again in {mins_left} min.", "danger")
                return render_template("login.html")

            expected_key = app.config.get("ADMIN_ACCESS_KEY", "")
            passkey_ok = (not expected_key) or secrets.compare_digest(access_key, expected_key)

            if not admin or not admin.check_password(password) or not passkey_ok:
                if admin:
                    admin.failed_attempts += 1
                    if admin.failed_attempts >= app.config["MAX_LOGIN_ATTEMPTS"]:
                        admin.locked_until = now + timedelta(minutes=app.config["LOCKOUT_MINUTES"])
                    db.session.commit()
                log_activity("LOGIN_FAILED", "Admin", identifier, f"Invalid admin credentials from IP {client_ip}")
                flash("Invalid administrator credentials.", "danger")
                return render_template("login.html")

            admin.failed_attempts = 0
            admin.locked_until = None
            admin.last_login = now
            db.session.commit()

            session.clear()
            session["csrf_token"] = secrets.token_hex(24)
            session["_admin_ua_hash"] = _client_ua_hash()
            session["_admin_last_seen"] = int(now.timestamp())
            session.permanent = True
            login_user(admin, remember=False)
            log_activity("LOGIN_SUCCESS", "Admin", admin.id, f"Admin '{admin.username}' signed in from IP {client_ip}")

            if admin.must_change_password:
                flash("First login detected. Please set a new strong password.", "warning")
                return redirect(url_for("change_password"))
            return redirect(url_for("dashboard"))

        return render_template("login.html")

    @app.route("/admin/logout", methods=["POST"])
    @login_required
    def logout():
        log_activity("LOGOUT", "Admin", current_user.id, f"Admin '{current_user.username}' signed out")
        logout_user()
        session.clear()
        flash("You have been securely signed out.", "info")
        return redirect(url_for("login"))

    @app.route("/admin/forgot-password", methods=["GET", "POST"])
    def forgot_password():
        generated_link = None
        if request.method == "POST":
            email = request.form.get("email", "").strip()
            admin = Admin.query.filter_by(email=email).first()
            if admin:
                token = serializer.dumps({"admin_id": admin.id}, salt="pwd-reset")
                reset_url = url_for("reset_password", token=token, _external=True)
                # In production, send via SMTP/email provider rather than printing
                app.logger.info("Password reset token generated for requested account (token redacted from logs).")
                # Production: send reset_url via configured SMTP/email provider; never render in HTTP response
            flash("If that email matches an administrator account, a password reset link has been generated.", "info")
        return render_template("forgot_password.html")

    @app.route("/admin/reset-password/<token>", methods=["GET", "POST"])
    def reset_password(token: str):
        try:
            data = serializer.loads(token, salt="pwd-reset", max_age=1800)
        except (SignatureExpired, BadSignature):
            flash("The password reset link is invalid or has expired.", "danger")
            return redirect(url_for("forgot_password"))

        admin = db.session.get(Admin, data.get("admin_id"))
        if not admin:
            flash("Administrator account not found.", "danger")
            return redirect(url_for("login"))

        if request.method == "POST":
            new_pw = request.form.get("new_password", "")
            confirm_pw = request.form.get("confirm_password", "")
            if len(new_pw) < 8:
                flash("Password must be at least 8 characters long.", "danger")
            elif new_pw != confirm_pw:
                flash("Passwords do not match.", "danger")
            else:
                admin.set_password(new_pw)
                admin.must_change_password = False
                admin.failed_attempts = 0
                admin.locked_until = None
                db.session.commit()
                log_activity("PASSWORD_RESET", "Admin", admin.id, "Password reset via signed token")
                flash("Password updated successfully. Please sign in.", "success")
                return redirect(url_for("login"))
        return render_template("change_password.html", is_reset=True)

    @app.route("/admin/change-password", methods=["GET", "POST"])
    @login_required
    def change_password():
        if request.method == "POST":
            current_pw = request.form.get("current_password", "")
            new_pw = request.form.get("new_password", "")
            confirm_pw = request.form.get("confirm_password", "")

            if not current_user.check_password(current_pw):
                flash("Current password is incorrect.", "danger")
            elif len(new_pw) < 8:
                flash("New password must be at least 8 characters long.", "danger")
            elif new_pw == current_pw:
                flash("New password must differ from your current password.", "danger")
            elif new_pw != confirm_pw:
                flash("New password and confirmation do not match.", "danger")
            else:
                current_user.set_password(new_pw)
                current_user.must_change_password = False
                db.session.commit()
                log_activity("PASSWORD_CHANGED", "Admin", current_user.id, "Admin updated password")
                flash("Password changed successfully.", "success")
                return redirect(url_for("dashboard"))
        return render_template("change_password.html", is_reset=False)

    # -----------------------------------------------------------------------
    # Overview Dashboard
    # -----------------------------------------------------------------------
    @app.route("/admin/")
    @admin_required
    def dashboard():
        today_start = utcnow().replace(hour=0, minute=0, second=0, microsecond=0)
        total_employees = Employee.query.count()
        total_assessments = Assessment.query.count()
        completed_today = Assessment.query.filter(Assessment.assessment_date >= today_start).count()

        low_count = PredictionResult.query.filter_by(predicted_category="Low").count()
        mod_count = PredictionResult.query.filter_by(predicted_category="Moderate").count()
        high_count = PredictionResult.query.filter_by(predicted_category="High").count()
        avg_prob = db.session.query(func.avg(PredictionResult.risk_probability)).scalar() or 0.0

        recent_records = (
            db.session.query(Assessment, Employee, PredictionResult)
            .outerjoin(Employee, Assessment.employee_id == Employee.id)
            .join(PredictionResult, PredictionResult.assessment_id == Assessment.id)
            .order_by(Assessment.assessment_date.desc())
            .limit(8)
            .all()
        )

        kpis = {
            "total_employees": total_employees,
            "total_assessments": total_assessments,
            "low_count": low_count,
            "mod_count": mod_count,
            "high_count": high_count,
            "avg_prob_pct": round(float(avg_prob) * 100, 1),
            "needs_attention": high_count,
            "completed_today": completed_today,
        }
        return render_template("dashboard.html", kpis=kpis, recent_records=recent_records)

    @app.route("/admin/seed-demo-data", methods=["POST"])
    @admin_required
    def seed_demo_route():
        seed_sample_records(app, app.extensions["predictor"])
        log_activity("SEED_SAMPLE_DATA", "Database", None, "Populated sample employee records into SQLite")
        flash("Sample employees and real SQLite assessments loaded.", "success")
        return redirect(url_for("dashboard"))

    # -----------------------------------------------------------------------
    # Employee Management (Full CRUD)
    # -----------------------------------------------------------------------
    @app.route("/admin/employees", methods=["GET", "POST"])
    @admin_required
    def employees():
        if request.method == "POST":
            code = request.form.get("employee_code", "").strip().upper()
            name = request.form.get("name", "").strip()
            email = request.form.get("email", "").strip().lower()
            dept = request.form.get("department", "").strip()
            role = request.form.get("job_role", "").strip()
            exp = float(request.form.get("experience_years", 0) or 0)
            work_mode = request.form.get("work_mode", "Hybrid")
            gender = request.form.get("gender", "Male")
            age = int(request.form.get("age", 28) or 28)
            on_call = request.form.get("on_call_duty", "No")

            if not all([code, name, email, dept, role]):
                flash("All required employee fields must be filled.", "danger")
            elif Employee.query.filter((Employee.employee_code == code) | (Employee.email == email)).first():
                flash("An employee with that ID or email already exists.", "danger")
            else:
                emp = Employee(
                    employee_code=code, name=name, email=email, department=dept,
                    job_role=role, experience_years=exp, work_mode=work_mode,
                    gender=gender, age=age, on_call_duty=on_call,
                )
                db.session.add(emp)
                db.session.commit()
                log_activity("EMPLOYEE_CREATED", "Employee", emp.employee_code, f"Added {emp.name} ({emp.department})")
                flash(f"Employee {emp.name} added successfully.", "success")
            return redirect(url_for("employees"))

        q = request.args.get("q", "").strip()
        dept_filter = request.args.get("department", "").strip()
        role_filter = request.args.get("job_role", "").strip()
        page = max(int(request.args.get("page", 1) or 1), 1)

        query = Employee.query
        if q:
            like = f"%{q}%"
            query = query.filter((Employee.name.ilike(like)) | (Employee.employee_code.ilike(like)) | (Employee.email.ilike(like)))
        if dept_filter:
            query = query.filter(Employee.department == dept_filter)
        if role_filter:
            query = query.filter(Employee.job_role == role_filter)

        pagination = query.order_by(Employee.created_at.desc()).paginate(page=page, per_page=10, error_out=False)
        return render_template("employees.html", pagination=pagination, q=q, dept_filter=dept_filter, role_filter=role_filter)

    @app.route("/admin/employees/<int:emp_id>", methods=["GET", "POST"])
    @admin_required
    def employee_detail(emp_id: int):
        emp = db.get_or_404(Employee, emp_id)
        if request.method == "POST":
            emp.name = request.form.get("name", emp.name).strip()
            emp.email = request.form.get("email", emp.email).strip().lower()
            emp.department = request.form.get("department", emp.department)
            emp.job_role = request.form.get("job_role", emp.job_role)
            emp.experience_years = float(request.form.get("experience_years", emp.experience_years))
            emp.work_mode = request.form.get("work_mode", emp.work_mode)
            emp.gender = request.form.get("gender", emp.gender)
            emp.age = int(request.form.get("age", emp.age))
            emp.on_call_duty = request.form.get("on_call_duty", emp.on_call_duty)
            db.session.commit()
            log_activity("EMPLOYEE_UPDATED", "Employee", emp.employee_code, f"Updated profile for {emp.name}")
            flash("Employee profile updated.", "success")
            return redirect(url_for("employee_detail", emp_id=emp.id))

        history = (
            db.session.query(Assessment, PredictionResult)
            .join(PredictionResult, PredictionResult.assessment_id == Assessment.id)
            .filter(Assessment.employee_id == emp.id)
            .order_by(Assessment.assessment_date.desc())
            .all()
        )
        return render_template("employee_detail.html", employee=emp, history=history)

    @app.route("/admin/employees/<int:emp_id>/delete", methods=["POST"])
    @admin_required
    def delete_employee(emp_id: int):
        emp = db.get_or_404(Employee, emp_id)
        code, name = emp.employee_code, emp.name
        db.session.delete(emp)
        db.session.commit()
        log_activity("EMPLOYEE_DELETED", "Employee", code, f"Deleted {name} and associated records")
        flash(f"Employee {name} ({code}) deleted.", "info")
        return redirect(url_for("employees"))

    # -----------------------------------------------------------------------
    # Individual Stress Assessment & SHAP Explainability
    # -----------------------------------------------------------------------
    @app.route("/admin/assess", methods=["GET", "POST"])
    @admin_required
    def assess():
        all_employees = Employee.query.order_by(Employee.name.asc()).all()
        selected_id = request.args.get("employee_id", type=int)

        if request.method == "POST":
            emp_id = request.form.get("employee_id", type=int)
            emp = db.get_or_404(Employee, emp_id)

            raw_row = {
                "age": int(request.form.get("age", emp.age)),
                "years_experience": float(request.form.get("years_experience", emp.experience_years)),
                "gender": request.form.get("gender", emp.gender),
                "job_role": request.form.get("job_role", emp.job_role),
                "work_mode": request.form.get("work_mode", emp.work_mode),
                "on_call_duty": request.form.get("on_call_duty", emp.on_call_duty),
                "weekly_hours": float(request.form.get("weekly_hours", 45)),
                "overtime_days_per_month": float(request.form.get("overtime_days_per_month", 4)),
                "sleep_hours": float(request.form.get("sleep_hours", 6.5)),
                "daily_screen_hours": float(request.form.get("daily_screen_hours", 9)),
                "meetings_per_day": float(request.form.get("meetings_per_day", 4)),
                "deadline_pressure": int(request.form.get("deadline_pressure", 3)),
                "manager_support": int(request.form.get("manager_support", 3)),
                "work_life_balance": int(request.form.get("work_life_balance", 3)),
                "job_satisfaction": int(request.form.get("job_satisfaction", 3)),
                "physical_activity_days": int(request.form.get("physical_activity_days", 2)),
                "breaks_per_day": int(request.form.get("breaks_per_day", 2)),
            }

            predictor: StressPredictorService = app.extensions["predictor"]
            tag = f"{emp.id}_{int(utcnow().timestamp())}"
            res = predictor.predict_and_explain(raw_row, image_tag=tag)

            assessment = Assessment(
                employee_id=emp.id,
                conducted_by_id=current_user.id,
                status="Completed",
                notes=request.form.get("notes", "").strip(),
                hours_to_sleep_ratio=res["hours_to_sleep_ratio"],
                pressure_support_gap=res["pressure_support_gap"],
                overload_index=res["overload_index"],
                **raw_row,
            )
            db.session.add(assessment)
            db.session.flush()

            pred = PredictionResult(
                assessment_id=assessment.id,
                predicted_category=res["predicted_category"],
                predicted_binary=res["predicted_binary"],
                risk_probability=res["risk_probability"],
                risk_level=res["risk_level"],
                model_name=res["model_name"],
                explanation_method=res["explanation_method"],
                plain_explanation=res.get("plain_explanation", ""),
                top_risk_factors=json.dumps(res["top_risk_factors"]),
                protective_factors=json.dumps(res["protective_factors"]),
                recommendations=json.dumps(res["recommendations"]),
                shap_values_json=json.dumps(res["all_contributions"]),
                explanation_image=res["explanation_image"],
            )
            db.session.add(pred)
            db.session.add(AssessmentHistory(
                employee_id=emp.id,
                assessment_id=assessment.id,
                predicted_category=res["predicted_category"],
                risk_probability=res["risk_probability"],
                summary=f"{res['predicted_category']} stress ({res['risk_probability']*100:.1f}%) via {res['model_name']}",
            ))
            db.session.commit()

            log_activity("ASSESSMENT_COMPLETED", "Assessment", assessment.id, f"{emp.name}: {res['predicted_category']} ({res['risk_probability']*100:.1f}%)")
            return redirect(url_for("assessment_result", assessment_id=assessment.id))

        return render_template("assess.html", employees=all_employees, selected_id=selected_id)

    @app.route("/admin/assessments/<int:assessment_id>")
    @admin_required
    def assessment_result(assessment_id: int):
        assessment = db.get_or_404(Assessment, assessment_id)
        employee = assessment.employee
        prediction = assessment.prediction
        return render_template(
            "assessment_result.html",
            assessment=assessment,
            employee=employee,
            prediction=prediction,
            risk_factors=json.loads(prediction.top_risk_factors or "[]"),
            protective_factors=json.loads(prediction.protective_factors or "[]"),
            recommendations=json.loads(prediction.recommendations or "[]"),
            all_contributions=json.loads(prediction.shap_values_json or "[]"),
        )

    @app.route("/admin/assessments/<int:assessment_id>/pdf")
    @admin_required
    def assessment_pdf(assessment_id: int):
        assessment = db.get_or_404(Assessment, assessment_id)
        buf = generate_individual_pdf(assessment.employee, assessment, assessment.prediction, app.config["OUTPUT_DIR"])
        log_activity("REPORT_PDF_DOWNLOAD", "Assessment", assessment_id, f"PDF exported for {assessment.employee.employee_code}")
        return send_file(
            buf,
            as_attachment=True,
            download_name=f"stress_report_{assessment.employee.employee_code}_{assessment.id}.pdf",
            mimetype="application/pdf",
        )

    # -----------------------------------------------------------------------
    # Assessment Tracking Table & CSV Export
    # -----------------------------------------------------------------------
    def _filtered_assessments_query():
        q = (
            db.session.query(Assessment, Employee, PredictionResult)
            .outerjoin(Employee, Assessment.employee_id == Employee.id)
            .join(PredictionResult, PredictionResult.assessment_id == Assessment.id)
        )
        dept = request.args.get("department", "").strip()
        role = request.args.get("job_role", "").strip()
        cat = request.args.get("category", "").strip()
        risk = request.args.get("risk_level", "").strip()
        start = request.args.get("date_from", "").strip()
        end = request.args.get("date_to", "").strip()

        if dept:
            q = q.filter(Employee.department == dept)
        if role:
            q = q.filter(Assessment.job_role == role)
        if cat:
            q = q.filter(PredictionResult.predicted_category == cat)
        if risk:
            q = q.filter(PredictionResult.risk_level == risk)
        if start:
            q = q.filter(Assessment.assessment_date >= datetime.strptime(start, "%Y-%m-%d"))
        if end:
            q = q.filter(Assessment.assessment_date <= datetime.strptime(end, "%Y-%m-%d") + timedelta(days=1))
        return q

    @app.route("/admin/assessments")
    @admin_required
    def assessments():
        page = max(int(request.args.get("page", 1) or 1), 1)
        rows = _filtered_assessments_query().order_by(Assessment.assessment_date.desc()).all()
        per_page = 12
        total = len(rows)
        page_rows = rows[(page - 1) * per_page : page * per_page]
        pages = max((total + per_page - 1) // per_page, 1)
        return render_template("assessments.html", rows=page_rows, page=page, pages=pages, total=total)

    @app.route("/admin/assessments/export-csv")
    @admin_required
    def export_assessments_csv():
        rows = _filtered_assessments_query().order_by(Assessment.assessment_date.desc()).all()
        output = io.StringIO()
        writer = csv.writer(output)
        writer.writerow(["Assessment ID", "Employee ID", "Name", "Department", "Job Role", "Date", "Category", "Probability %", "Risk Level", "Model"])
        for a, e, p in rows:
            writer.writerow([
                a.id, (e.employee_code if e else (a.anonymous_code or "PUBLIC")), (e.name if e else "Anonymous Visitor"), (e.department if e else (a.department_tag or "Public")), a.job_role,
                a.assessment_date.strftime("%Y-%m-%d %H:%M"),
                p.predicted_category, f"{p.risk_probability * 100:.1f}", p.risk_level, p.model_name,
            ])
        log_activity("EXPORT_ASSESSMENTS_CSV", "Assessment", None, f"Exported {len(rows)} assessment rows")
        return Response(
            output.getvalue(),
            mimetype="text/csv",
            headers={"Content-Disposition": "attachment; filename=stress_assessments.csv"},
        )

    # -----------------------------------------------------------------------
    # Analytics Dashboard & Live JSON API (10 Real DB Charts)
    # -----------------------------------------------------------------------
    @app.route("/admin/analytics")
    @admin_required
    def analytics():
        return render_template("analytics.html")

    @app.route("/admin/api/analytics")
    @admin_required
    def api_analytics():
        rows = (
            db.session.query(Assessment, Employee, PredictionResult)
            .outerjoin(Employee, Assessment.employee_id == Employee.id)
            .join(PredictionResult, PredictionResult.assessment_id == Assessment.id)
            .order_by(Assessment.assessment_date.asc())
            .all()
        )

        cat_counts = {"Low": 0, "Moderate": 0, "High": 0}
        dept_probs = defaultdict(list)
        monthly_probs = defaultdict(list)
        monthly_counts = defaultdict(int)
        role_probs = defaultdict(list)
        workmode_probs = defaultdict(list)
        high_risk_dept = defaultdict(int)
        exp_points, hours_points, sleep_points = [], [], []

        for a, e, p in rows:
            prob_pct = round(p.risk_probability * 100, 1)
            cat_counts[p.predicted_category] = cat_counts.get(p.predicted_category, 0) + 1
            dept_probs[e.department if e else (a.department_tag or "Public")].append(prob_pct)
            mk = a.assessment_date.strftime("%Y-%m")
            monthly_probs[mk].append(prob_pct)
            monthly_counts[mk] += 1
            role_probs[a.job_role].append(prob_pct)
            workmode_probs[a.work_mode].append(prob_pct)
            if p.predicted_category == "High":
                high_risk_dept[e.department if e else (a.department_tag or "Public")] += 1
            exp_points.append({"x": a.years_experience, "y": prob_pct})
            hours_points.append({"x": a.weekly_hours, "y": prob_pct})
            sleep_points.append({"x": a.sleep_hours, "y": prob_pct})

        def avg_map(m):
            labels = sorted(m.keys())
            return {"labels": labels, "values": [round(sum(m[k]) / len(m[k]), 1) for k in labels]}

        return jsonify({
            "total_records": len(rows),
            "distribution": cat_counts,
            "department_avg": avg_map(dept_probs),
            "monthly_trend": avg_map(monthly_probs),
            "monthly_activity": {"labels": sorted(monthly_counts.keys()), "values": [monthly_counts[k] for k in sorted(monthly_counts.keys())]},
            "role_avg": avg_map(role_probs),
            "workmode_avg": avg_map(workmode_probs),
            "high_risk_by_dept": {"labels": sorted(high_risk_dept.keys()), "values": [high_risk_dept[k] for k in sorted(high_risk_dept.keys())]},
            "experience_scatter": exp_points,
            "hours_scatter": hours_points,
            "sleep_scatter": sleep_points,
        })

    # -----------------------------------------------------------------------
    # Batch CSV / Excel Upload & Reports
    # -----------------------------------------------------------------------
    @app.route("/admin/batch", methods=["GET", "POST"])
    @admin_required
    def batch():
        results = None
        dept_summary = None
        error_msg = None

        if request.method == "POST":
            file = request.files.get("batch_file")
            if not file or not file.filename:
                flash("Please choose a CSV or Excel file to upload.", "danger")
                return redirect(url_for("batch"))

            ext = Path(file.filename).suffix.lower().lstrip(".")
            if ext not in app.config["ALLOWED_EXTENSIONS"]:
                flash("Unsupported file format. Upload .csv, .xlsx, or .xls.", "danger")
                return redirect(url_for("batch"))

            try:
                if ext == "csv":
                    df = pd.read_csv(file)
                else:
                    df = pd.read_excel(file)

                if df.empty:
                    raise ValueError("Uploaded file contains no rows.")

                missing = [c for c in REQUIRED_INPUT_FEATURES if c not in df.columns]
                if missing:
                    raise ValueError(f"Missing required feature columns: {missing}")

                predictor: StressPredictorService = app.extensions["predictor"]
                results = []
                dept_buckets = defaultdict(list)
                for idx, row in df.iterrows():
                    raw_row = {col: row[col] for col in REQUIRED_INPUT_FEATURES}
                    res = predictor.predict_and_explain(raw_row, image_tag=None)
                    dept = str(row.get("department", "General"))
                    rec = {
                        "employee_code": str(row.get("employee_code", f"ROW-{idx+1}")),
                        "name": str(row.get("name", f"Employee {idx+1}")),
                        "department": dept,
                        "job_role": str(row["job_role"]),
                        "predicted_category": res["predicted_category"],
                        "risk_level": res["risk_level"],
                        "risk_probability_pct": round(res["risk_probability"] * 100, 1),
                    }
                    results.append(rec)
                    dept_buckets[dept].append(rec["risk_probability_pct"])

                dept_summary = [
                    {"department": d, "count": len(vals), "avg_risk": round(sum(vals) / len(vals), 1)}
                    for d, vals in sorted(dept_buckets.items())
                ]
                session["last_batch_results"] = results[:200]
                log_activity("BATCH_ANALYSIS", "Batch", None, f"Analyzed {len(results)} uploaded records from {secure_filename(file.filename)}")
                flash(f"Successfully analyzed {len(results)} records.", "success")
            except Exception as exc:
                error_msg = str(exc)
                flash(f"Batch processing failed: {exc}", "danger")

        return render_template("batch.html", results=results, dept_summary=dept_summary, error_msg=error_msg)

    @app.route("/admin/batch/export/<fmt>")
    @admin_required
    def batch_export(fmt: str):
        rows = session.get("last_batch_results")
        if not rows:
            flash("Run a batch analysis first before exporting.", "warning")
            return redirect(url_for("batch"))

        if fmt == "pdf":
            buf = generate_batch_summary_pdf(rows)
            return send_file(buf, as_attachment=True, download_name="batch_stress_report.pdf", mimetype="application/pdf")

        output = io.StringIO()
        writer = csv.DictWriter(output, fieldnames=["employee_code", "name", "department", "job_role", "predicted_category", "risk_level", "risk_probability_pct"])
        writer.writeheader()
        writer.writerows(rows)
        return Response(output.getvalue(), mimetype="text/csv", headers={"Content-Disposition": "attachment; filename=batch_stress_predictions.csv"})

    # -----------------------------------------------------------------------
    # ML Models & Global XAI
    # -----------------------------------------------------------------------
    def _record_model_version(model_name: str, feature_count: int, metrics: dict) -> ModelVersion:
        ModelVersion.query.update({ModelVersion.is_active: False})
        count = ModelVersion.query.count()
        mv = ModelVersion(
            version_tag=f"v1.{count}",
            model_name=model_name,
            is_active=True,
            dataset_info="IT Workplace Stress Dataset (80/20 stratified holdout)",
            feature_count=feature_count,
            metrics_json=json.dumps(metrics),
        )
        db.session.add(mv)
        db.session.commit()
        return mv

    @app.route("/admin/models-xai")
    @admin_required
    def models_xai():
        comp_rows = []
        if app.config["COMP_CSV_PATH"].exists():
            comp_rows = pd.read_csv(app.config["COMP_CSV_PATH"]).to_dict(orient="records")
        best_model = app.extensions["predictor"].model_name
        if ModelVersion.query.count() == 0 and comp_rows:
            _record_model_version(best_model, len(app.extensions["predictor"].feature_columns), comp_rows[0])
        versions = ModelVersion.query.order_by(ModelVersion.trained_at.desc()).all()
        charts = {
            "comparison": (app.config["OUTPUT_DIR"] / "model_comparison.png").exists(),
            "confusion": (app.config["OUTPUT_DIR"] / f"confusion_matrix_{best_model}.png").exists(),
            "roc": (app.config["OUTPUT_DIR"] / f"roc_curve_{best_model}.png").exists(),
            "shap_bar": (app.config["OUTPUT_DIR"] / "shap_summary_bar.png").exists(),
            "shap_beeswarm": (app.config["OUTPUT_DIR"] / "shap_beeswarm.png").exists(),
        }
        return render_template(
            "models_xai.html",
            comp_rows=comp_rows,
            best_model=best_model,
            charts=charts,
            versions=versions,
            live_prediction_count=PredictionResult.query.count(),
        )

    @app.route("/admin/models-xai/retrain", methods=["POST"])
    @admin_required
    def retrain_models():
        bundle = train_and_save_models(app.config["OUTPUT_DIR"])
        app.extensions["predictor"].load_or_train()
        top_metrics = {}
        if app.config["COMP_CSV_PATH"].exists():
            top_metrics = pd.read_csv(app.config["COMP_CSV_PATH"]).iloc[0].to_dict()
        mv = _record_model_version(bundle["model_name"], len(bundle.get("feature_columns", [])), top_metrics)
        log_activity("MODEL_RETRAINED", "ModelVersion", mv.version_tag, f"Retrained; active model: {bundle['model_name']}")
        flash(f"Models retrained ({mv.version_tag}). Active best model: {bundle['model_name']}.", "success")
        return redirect(url_for("models_xai"))

    @app.route("/admin/outputs/<path:filename>")
    @admin_required
    def serve_output(filename: str):
        return send_from_directory(app.config["OUTPUT_DIR"], filename)

    # -----------------------------------------------------------------------
    # Activity Logs & Admin Profile
    # -----------------------------------------------------------------------
    @app.route("/admin/activity-logs")
    @admin_required
    def activity_logs():
        page = max(int(request.args.get("page", 1) or 1), 1)
        pagination = ActivityLog.query.order_by(ActivityLog.created_at.desc()).paginate(page=page, per_page=20, error_out=False)
        return render_template("activity_logs.html", pagination=pagination)

    @app.route("/admin/profile", methods=["GET", "POST"])
    @admin_required
    def profile():
        if request.method == "POST":
            current_user.full_name = request.form.get("full_name", current_user.full_name).strip()
            current_user.email = request.form.get("email", current_user.email).strip().lower()
            db.session.commit()
            log_activity("PROFILE_UPDATED", "Admin", current_user.id, "Updated administrator profile")
            flash("Profile details saved.", "success")
            return redirect(url_for("profile"))
        return render_template("profile.html")


    # -----------------------------------------------------------------------
    # Privacy-Conscious Anonymous Event Helper (No PII)
    # -----------------------------------------------------------------------
    def _anon_session_hash() -> str:
        if "anon_sid" not in session:
            session["anon_sid"] = uuid.uuid4().hex
        return hashlib.sha256((session["anon_sid"] + app.config["SECRET_KEY"]).encode("utf-8")).hexdigest()[:32]

    def _track_event(event_type: str, module: str) -> None:
        try:
            db.session.add(ApplicationEvent(session_hash=_anon_session_hash(), event_type=event_type, module=module))
            db.session.commit()
        except Exception:
            db.session.rollback()

    # -----------------------------------------------------------------------
    # Public Website Routes (NO LOGIN REQUIRED)
    # -----------------------------------------------------------------------
    @app.route("/")
    def public_home():
        _track_event("page_view", "home")
        return render_template("public_home.html")

    @app.route("/assess", methods=["GET", "POST"])
    @user_required
    def public_assess():
        if request.method == "GET":
            _track_event("assessment_start", "public_assess")
            return render_template("public_assess.html")

        t0 = time.time()
        try:
            raw_row = _validated_assessment_input(request.form)
            anon_code = f"MPA-{secrets.token_hex(3).upper()}"
            predictor: StressPredictorService = app.extensions["predictor"]
            res = predictor.predict_and_explain(raw_row, image_tag=anon_code)
            elapsed_ms = round((time.time() - t0) * 1000, 1)

            started_at = request.form.get("started_at", type=float)
            duration_sec = round(max(1.0, time.time() - started_at), 1) if started_at else None

            assessment = Assessment(
                employee_id=None,
                user_id=(current_user.id if getattr(current_user, "role", None) == "user" else None),
                anonymous_code=anon_code,
                source="public",
                department_tag=request.form.get("department_tag", "Engineering"),
                duration_seconds=duration_sec,
                status="Completed",
                hours_to_sleep_ratio=res["hours_to_sleep_ratio"],
                pressure_support_gap=res["pressure_support_gap"],
                overload_index=res["overload_index"],
                **raw_row,
            )
            db.session.add(assessment)
            db.session.flush()

            pred = PredictionResult(
                assessment_id=assessment.id,
                predicted_category=res["predicted_category"],
                predicted_binary=res["predicted_binary"],
                risk_probability=res["risk_probability"],
                risk_level=res["risk_level"],
                model_name=res["model_name"],
                explanation_method=res["explanation_method"],
                plain_explanation=res.get("plain_explanation", ""),
                top_risk_factors=json.dumps(res["top_risk_factors"]),
                protective_factors=json.dumps(res["protective_factors"]),
                recommendations=json.dumps(res["recommendations"]),
                shap_values_json=json.dumps(res["all_contributions"]),
                explanation_image=res["explanation_image"],
                processing_ms=elapsed_ms,
            )
            db.session.add(pred)
            db.session.commit()

            # Allow only this visitor session to view/download this anonymous report
            allowed = session.get("owned_anon_codes", [])
            allowed.append(anon_code)
            session["owned_anon_codes"] = allowed[-20:]
            _track_event("assessment_complete", "public_assess")
            return redirect(url_for("public_result", anonymous_code=anon_code))
        except Exception as exc:
            db.session.rollback()
            db.session.add(SystemError(endpoint="/assess", error_type=type(exc).__name__, message=str(exc)))
            db.session.commit()
            flash("We could not complete your assessment right now. Please verify your inputs and try again.", "danger")
            return redirect(url_for("public_assess"))

    def _get_owned_public_assessment(anonymous_code: str):
        if not current_user.is_authenticated:
            abort(401)
        assessment = Assessment.query.filter_by(anonymous_code=anonymous_code, source="public").first_or_404()
        if getattr(current_user, "role", None) == "admin":
            return assessment
        if assessment.user_id != current_user.id:
            log_activity("UNAUTHORIZED_ACCESS_ATTEMPT", "Assessment", anonymous_code, "Cross-user result access blocked")
            abort(403)
        return assessment

    @app.route("/result/<anonymous_code>")
    def public_result(anonymous_code: str):
        assessment = _get_owned_public_assessment(anonymous_code)
        prediction = assessment.prediction
        return render_template(
            "public_result.html",
            assessment=assessment,
            prediction=prediction,
            risk_factors=json.loads(prediction.top_risk_factors or "[]"),
            protective_factors=json.loads(prediction.protective_factors or "[]"),
            recommendations=json.loads(prediction.recommendations or "[]"),
        )

    @app.route("/result/<anonymous_code>/chart")
    def public_explain_image(anonymous_code: str):
        assessment = _get_owned_public_assessment(anonymous_code)
        if not assessment.prediction or not assessment.prediction.explanation_image:
            abort(404)
        return send_from_directory(app.config["OUTPUT_DIR"], assessment.prediction.explanation_image)

    @app.route("/result/<anonymous_code>/pdf")
    def public_pdf(anonymous_code: str):
        assessment = _get_owned_public_assessment(anonymous_code)
        _track_event("pdf_download", "public_result")
        buf = generate_public_pdf(assessment, assessment.prediction, app.config["OUTPUT_DIR"])
        return send_file(buf, as_attachment=True, download_name=f"mindpulse_{anonymous_code}.pdf", mimetype="application/pdf")

    @app.route("/health")
    def health_check():
        db_ok = True
        try:
            db.session.execute(text("SELECT 1"))
        except Exception:
            db_ok = False
        counts = {}
        if db_ok:
            try:
                counts = {
                    "admins": Admin.query.count(),
                    "users": User.query.count(),
                    "employees": Employee.query.count(),
                    "assessments": Assessment.query.count(),
                    "activity_logs": ActivityLog.query.count(),
                    "backups": DatabaseBackup.query.count(),
                }
            except Exception:
                counts = {}
        return jsonify({
            "status": "healthy" if db_ok else "degraded",
            "database_ok": db_ok,
            "database_backend": app.config.get("DB_BACKEND_LABEL", "Unknown"),
            "row_counts": counts,
            "active_model": app.extensions["predictor"].model_name,
            "uptime_minutes": round((time.time() - app.config["START_TIME"]) / 60.0, 1),
        }), (200 if db_ok else 503)

    @app.route("/admin/system-health")
    @admin_required
    def system_health():
        db_ok = True
        try:
            db.session.execute(text("SELECT 1"))
        except Exception:
            db_ok = False
        health = {
            "status": "healthy" if db_ok else "degraded",
            "database_ok": db_ok,
            "active_model": app.extensions["predictor"].model_name,
            "uptime_minutes": round((time.time() - app.config["START_TIME"]) / 60.0, 1),
            "total_predictions": PredictionResult.query.count(),
            "total_events": ApplicationEvent.query.count(),
            "error_count": SystemError.query.count(),
        }
        errors = SystemError.query.order_by(SystemError.created_at.desc()).limit(20).all()
        backups = DatabaseBackup.query.order_by(DatabaseBackup.created_at.desc()).limit(15).all()
        return render_template("system_health.html", health=health, errors=errors, db_label=app.config.get("DB_BACKEND_LABEL", "SQLite"), backups=backups)


    # -----------------------------------------------------------------------
    # Admin Application Usage Analytics (Anonymous Telemetry)
    # -----------------------------------------------------------------------
    @app.route("/admin/usage")
    @admin_required
    def usage_analytics():
        page_views = ApplicationEvent.query.filter_by(event_type="page_view").count()
        starts = ApplicationEvent.query.filter_by(event_type="assessment_start").count()
        completes = ApplicationEvent.query.filter_by(event_type="assessment_complete").count()
        pdf_downloads = ApplicationEvent.query.filter_by(event_type="pdf_download").count()
        unique_visitors = db.session.query(func.count(func.distinct(ApplicationEvent.session_hash))).scalar() or 0
        avg_dur = db.session.query(func.avg(Assessment.duration_seconds)).filter(Assessment.source == "public").scalar() or 0.0
        stats = {
            "page_views": page_views,
            "unique_visitors": unique_visitors,
            "starts": starts,
            "completes": completes,
            "completion_rate": round((completes / starts * 100), 1) if starts > 0 else 0.0,
            "pdf_downloads": pdf_downloads,
            "avg_duration": round(float(avg_dur), 1),
            "public_assessments": Assessment.query.filter_by(source="public").count(),
            "error_count": SystemError.query.count(),
        }
        return render_template("usage_analytics.html", stats=stats)

    @app.route("/admin/api/usage")
    @admin_required
    def api_usage():
        events = ApplicationEvent.query.order_by(ApplicationEvent.created_at.asc()).all()
        daily = defaultdict(int)
        modules = defaultdict(int)
        etypes = defaultdict(int)
        for ev in events:
            daily[ev.created_at.strftime("%Y-%m-%d")] += 1
            modules[ev.module] += 1
            etypes[ev.event_type] += 1
        return jsonify({
            "daily": {"labels": sorted(daily.keys()), "values": [daily[k] for k in sorted(daily.keys())]},
            "modules": {"labels": sorted(modules.keys()), "values": [modules[k] for k in sorted(modules.keys())]},
            "event_types": {"labels": sorted(etypes.keys()), "values": [etypes[k] for k in sorted(etypes.keys())]},
            "funnel": {
                "starts": etypes.get("assessment_start", 0),
                "completes": etypes.get("assessment_complete", 0),
                "pdfs": etypes.get("pdf_download", 0),
            },
        })


    # -----------------------------------------------------------------------
    # Counterfactual What-If Stress Simulator API
    # -----------------------------------------------------------------------
    @app.route("/api/simulate", methods=["POST"])
    def api_simulate():
        payload = request.get_json(silent=True) or {}
        anon_code = str(payload.get("anonymous_code", "")).strip()
        assessment = _get_owned_public_assessment(anon_code) if anon_code else None
        if not assessment:
            return jsonify({"error": "Invalid assessment reference"}), 400
        try:
            sim_row = {
                "age": assessment.age,
                "years_experience": assessment.years_experience,
                "gender": assessment.gender,
                "job_role": assessment.job_role,
                "work_mode": assessment.work_mode,
                "on_call_duty": assessment.on_call_duty,
                "weekly_hours": float(payload.get("weekly_hours", assessment.weekly_hours)),
                "overtime_days_per_month": float(payload.get("overtime_days_per_month", assessment.overtime_days_per_month)),
                "sleep_hours": float(payload.get("sleep_hours", assessment.sleep_hours)),
                "daily_screen_hours": assessment.daily_screen_hours,
                "meetings_per_day": assessment.meetings_per_day,
                "deadline_pressure": int(payload.get("deadline_pressure", assessment.deadline_pressure)),
                "manager_support": int(payload.get("manager_support", assessment.manager_support)),
                "work_life_balance": int(payload.get("work_life_balance", assessment.work_life_balance)),
                "job_satisfaction": assessment.job_satisfaction,
                "physical_activity_days": assessment.physical_activity_days,
                "breaks_per_day": assessment.breaks_per_day,
            }
            predictor: StressPredictorService = app.extensions["predictor"]
            res = predictor.predict_and_explain(sim_row, image_tag=None)
            return jsonify({
                "predicted_category": res["predicted_category"],
                "risk_probability_pct": round(res["risk_probability"] * 100, 1),
                "delta_pct": round((res["risk_probability"] - assessment.prediction.risk_probability) * 100, 1),
            })
        except Exception as exc:
            return jsonify({"error": str(exc)}), 400

    # -----------------------------------------------------------------------
    # Admin Extras: DB Backup, Executive PDF Report, Sample Batch CSV
    # -----------------------------------------------------------------------
    @app.route("/admin/backup-db")
    @admin_required
    def backup_db():
        uri = app.config["SQLALCHEMY_DATABASE_URI"]
        if not uri.startswith("sqlite:///"):
            flash("Direct file backup is available for SQLite deployments. Use pg_dump for PostgreSQL.", "warning")
            return redirect(url_for("system_health"))
        db_file = Path(uri.replace("sqlite:///", "", 1))
        if not db_file.exists():
            flash("Database file not found on disk.", "danger")
            return redirect(url_for("system_health"))
        log_activity("DB_BACKUP_DOWNLOAD", "Database", db_file.name, "Downloaded SQLite backup snapshot")
        return send_file(
            db_file,
            as_attachment=True,
            download_name=f"mindpulse_backup_{utcnow().strftime('%Y%m%d_%H%M')}.db",
            mimetype="application/octet-stream",
        )

    @app.route("/admin/reports/executive-pdf")
    @admin_required
    def executive_pdf():
        rows = (
            db.session.query(Assessment, Employee, PredictionResult)
            .outerjoin(Employee, Assessment.employee_id == Employee.id)
            .join(PredictionResult, PredictionResult.assessment_id == Assessment.id)
            .all()
        )
        low_n = sum(1 for _, _, p in rows if p.predicted_category == "Low")
        mod_n = sum(1 for _, _, p in rows if p.predicted_category == "Moderate")
        high_n = sum(1 for _, _, p in rows if p.predicted_category == "High")
        avg_p = (sum(p.risk_probability for _, _, p in rows) / len(rows) * 100) if rows else 0.0
        dept_map = defaultdict(lambda: {"probs": [], "high": 0})
        for a, e, p in rows:
            d = e.department if e else (a.department_tag or "Public")
            dept_map[d]["probs"].append(p.risk_probability * 100)
            if p.predicted_category == "High":
                dept_map[d]["high"] += 1
        dept_rows = [
            {"department": d, "count": len(v["probs"]), "avg_risk": sum(v["probs"]) / len(v["probs"]), "high_count": v["high"]}
            for d, v in sorted(dept_map.items())
        ]
        kpis = {
            "total_employees": Employee.query.count(),
            "total_assessments": len(rows),
            "low_count": low_n,
            "mod_count": mod_n,
            "high_count": high_n,
            "avg_prob_pct": avg_p,
        }
        data_mode = app.extensions["predictor"].bundle.get("data_mode", "synthetic_demo")
        buf = generate_executive_pdf(kpis, dept_rows, app.extensions["predictor"].model_name, data_mode)
        log_activity("EXPORT_EXECUTIVE_PDF", "Report", None, "Generated executive summary PDF")
        return send_file(buf, as_attachment=True, download_name="mindpulse_executive_summary.pdf", mimetype="application/pdf")

    @app.route("/admin/batch/sample-csv")
    @admin_required
    def batch_sample_csv():
        sample = io.StringIO()
        writer = csv.writer(sample)
        writer.writerow(["employee_code", "name", "department"] + REQUIRED_INPUT_FEATURES)
        writer.writerow(["EMP-2001", "Aarav Mehta", "Engineering", 29, 5, "Male", "Software Engineer", "Hybrid", "Yes", 54, 9, 5.5, 11, 5, 5, 2, 2, 3, 1, 1])
        writer.writerow(["EMP-2002", "Isha Verma", "Data & AI", 27, 3.5, "Female", "Data Scientist", "Remote", "No", 40, 2, 7.5, 8.5, 3, 2, 4, 4, 4, 4, 3])
        return Response(
            sample.getvalue(),
            mimetype="text/csv",
            headers={"Content-Disposition": "attachment; filename=mindpulse_batch_template.csv"},
        )


    # -----------------------------------------------------------------------
    # User Registration, Login, Logout & Personal Dashboard (RBAC: role='user')
    # -----------------------------------------------------------------------
    @app.route("/register", methods=["GET", "POST"])
    def user_register():
        if current_user.is_authenticated and getattr(current_user, "role", None) == "user":
            return redirect(url_for("my_assessments"))
        if request.method == "POST":
            full_name = request.form.get("full_name", "").strip()
            email = request.form.get("email", "").strip().lower()
            dept = request.form.get("department", "").strip() or None
            pw = request.form.get("password", "")
            confirm_pw = request.form.get("confirm_password", "")
            consent = bool(request.form.get("consent"))

            if not full_name or not email:
                flash("Full name and email address are required.", "danger")
                return render_template("user_register.html")
            if not consent:
                flash("Please accept the privacy notice to register.", "danger")
                return render_template("user_register.html")
            if User.query.filter_by(email=email).first():
                flash("An account with that email already exists.", "danger")
                return render_template("user_register.html")
            strong, msg = _is_strong_password(pw)
            if not strong:
                flash(msg, "danger")
                return render_template("user_register.html")
            if pw != confirm_pw:
                flash("Passwords do not match.", "danger")
                return render_template("user_register.html")

            # Strictly force role='user' — ignore any injected form role field
            user = User(full_name=full_name, email=email, department=dept, role="user")
            user.set_password(pw)
            db.session.add(user)
            db.session.commit()
            log_activity("REGISTER_USER", "User", user.id, f"Registered account {user.email}")
            session.clear()
            session["csrf_token"] = secrets.token_hex(24)
            session.permanent = True
            login_user(user)
            flash("Account created successfully! You can now start your stress assessment.", "success")
            return redirect(url_for("public_assess"))
        return render_template("user_register.html")

    @app.route("/login", methods=["GET", "POST"])
    def user_login():
        if current_user.is_authenticated and getattr(current_user, "role", None) == "user":
            return redirect(url_for("my_assessments"))
        if request.method == "POST":
            email = request.form.get("email", "").strip().lower()
            pw = request.form.get("password", "")
            remember = bool(request.form.get("remember"))
            user = User.query.filter_by(email=email).first()
            now = utcnow()
            if user and user.locked_until and user.locked_until > now:
                mins_left = max(1, int((user.locked_until - now).total_seconds() // 60) + 1)
                flash(f"Account temporarily locked. Try again in {mins_left} min.", "danger")
                return render_template("user_login.html")
            if not user or not user.check_password(pw):
                if user:
                    user.failed_attempts += 1
                    if user.failed_attempts >= app.config["MAX_LOGIN_ATTEMPTS"]:
                        user.locked_until = now + timedelta(minutes=app.config["LOCKOUT_MINUTES"])
                        log_activity("ACCOUNT_LOCKED", "User", user.id, f"Locked after {user.failed_attempts} failed attempts")
                    db.session.commit()
                log_activity("LOGIN_FAILED", "User", email, "Invalid user credentials")
                flash("Invalid email or password.", "danger")
                return render_template("user_login.html")
            user.failed_attempts = 0
            user.locked_until = None
            user.last_login = now
            db.session.commit()
            session.clear()
            session["csrf_token"] = secrets.token_hex(24)
            session.permanent = True
            login_user(user, remember=remember)
            log_activity("LOGIN_SUCCESS", "User", user.id, f"User {user.email} signed in")
            return redirect(url_for("public_assess"))
        return render_template("user_login.html")

    @app.route("/logout", methods=["POST"])
    @login_required
    def user_logout():
        log_activity("LOGOUT", "User", current_user.id, "User signed out")
        logout_user()
        session.clear()
        flash("You have been signed out.", "info")
        return redirect(url_for("public_home"))

    @app.route("/my-assessments")
    @user_required
    def my_assessments():
        if getattr(current_user, "role", None) == "admin":
            return redirect(url_for("dashboard"))
        rows = (
            db.session.query(Assessment, PredictionResult)
            .join(PredictionResult, PredictionResult.assessment_id == Assessment.id)
            .filter(Assessment.user_id == current_user.id)
            .order_by(Assessment.assessment_date.desc())
            .all()
        )
        avg_risk = round(sum(p.risk_probability * 100 for _, p in rows) / len(rows), 1) if rows else 0.0
        latest_cat = rows[0][1].predicted_category if rows else "—"
        return render_template("my_assessments.html", records=rows, avg_risk=avg_risk, latest_cat=latest_cat)

    @app.route("/admin/users")
    @admin_required
    def admin_users():
        users = (
            db.session.query(User, func.count(Assessment.id))
            .outerjoin(Assessment, Assessment.user_id == User.id)
            .group_by(User.id)
            .order_by(User.created_at.desc())
            .all()
        )
        return render_template("admin_users.html", users=users, now=utcnow())


    # -----------------------------------------------------------------------
    # Enterprise Upgrade v7: Personal Progress, Recovery Goals, Dept Heatmap & Settings
    # -----------------------------------------------------------------------
    @app.route("/my-progress")
    @user_required
    def my_progress():
        if getattr(current_user, "role", None) == "admin":
            return redirect(url_for("dashboard"))
        rows = (
            db.session.query(Assessment, PredictionResult)
            .join(PredictionResult, PredictionResult.assessment_id == Assessment.id)
            .filter(Assessment.user_id == current_user.id)
            .order_by(Assessment.assessment_date.asc())
            .all()
        )
        total_count = len(rows)
        avg_risk = round(sum(p.risk_probability * 100 for _, p in rows) / total_count, 1) if total_count else 0.0
        delta = round((rows[-1][1].risk_probability - rows[-2][1].risk_probability) * 100, 1) if total_count >= 2 else None
        chart_labels = [a.assessment_date.strftime("%d %b") for a, _ in rows]
        chart_values = [round(p.risk_probability * 100, 1) for _, p in rows]
        goals = (
            RecoveryGoal.query.filter_by(user_id=current_user.id)
            .order_by(RecoveryGoal.is_completed.asc(), RecoveryGoal.created_at.desc())
            .all()
        )
        goals_done = sum(1 for g in goals if g.is_completed)
        return render_template(
            "my_progress.html",
            records=rows,
            total_count=total_count,
            avg_risk=avg_risk,
            delta=delta,
            chart_labels=chart_labels,
            chart_values=chart_values,
            goals=goals,
            goals_done=goals_done,
            goals_total=len(goals),
            comp_prev=rows[-2] if total_count >= 2 else None,
            comp_curr=rows[-1] if total_count >= 2 else None,
        )

    @app.route("/my-progress/goals", methods=["POST"])
    @user_required
    def add_recovery_goal():
        if getattr(current_user, "role", None) == "admin":
            abort(403)
        title = request.form.get("title", "").strip()[:160]
        if title:
            db.session.add(RecoveryGoal(user_id=current_user.id, title=title))
            db.session.commit()
            flash("Recovery goal added.", "success")
        return redirect(url_for("my_progress"))

    @app.route("/my-progress/goals/<int:goal_id>/toggle", methods=["POST"])
    @user_required
    def toggle_recovery_goal(goal_id: int):
        goal = RecoveryGoal.query.get_or_404(goal_id)
        if goal.user_id != current_user.id:
            abort(403)
        goal.is_completed = not goal.is_completed
        db.session.commit()
        return redirect(url_for("my_progress"))

    @app.route("/my-progress/goals/<int:goal_id>/delete", methods=["POST"])
    @user_required
    def delete_recovery_goal(goal_id: int):
        goal = RecoveryGoal.query.get_or_404(goal_id)
        if goal.user_id != current_user.id:
            abort(403)
        db.session.delete(goal)
        db.session.commit()
        flash("Recovery goal removed.", "info")
        return redirect(url_for("my_progress"))

    @app.route("/admin/heatmap")
    @admin_required
    def admin_heatmap():
        low_cut = int(SystemSetting.get_value("risk_low_max", "35"))
        high_cut = int(SystemSetting.get_value("risk_high_min", "65"))
        rows = (
            db.session.query(Assessment, Employee, PredictionResult)
            .outerjoin(Employee, Assessment.employee_id == Employee.id)
            .join(PredictionResult, PredictionResult.assessment_id == Assessment.id)
            .all()
        )
        buckets: dict[str, dict] = {}
        for a, e, p in rows:
            dept = e.department if e else (a.department_tag or "General")
            b = buckets.setdefault(dept, {"count": 0, "risk_sum": 0.0, "high": 0, "hrs_sum": 0.0, "sleep_sum": 0.0})
            b["count"] += 1
            prob_pct = p.risk_probability * 100.0
            b["risk_sum"] += prob_pct
            if prob_pct >= high_cut:
                b["high"] += 1
            b["hrs_sum"] += float(a.weekly_hours or 0)
            b["sleep_sum"] += float(a.sleep_hours or 0)
        dept_rows = []
        for dept, b in sorted(buckets.items(), key=lambda kv: kv[1]["risk_sum"] / max(1, kv[1]["count"]), reverse=True):
            n = max(1, b["count"])
            avg_r = round(b["risk_sum"] / n, 1)
            high_pct = round((b["high"] / n) * 100, 1)
            status = "Critical" if avg_r >= high_cut or high_pct >= 50 else ("Elevated" if avg_r >= low_cut else "Healthy")
            dept_rows.append({
                "department": dept,
                "count": b["count"],
                "avg_risk": avg_r,
                "high_pct": high_pct,
                "avg_hours": round(b["hrs_sum"] / n, 1),
                "avg_sleep": round(b["sleep_sum"] / n, 1),
                "status": status,
            })
        return render_template("admin_heatmap.html", dept_rows=dept_rows, low_cut=low_cut, high_cut=high_cut)

    @app.route("/admin/settings", methods=["GET", "POST"])
    @admin_required
    def admin_settings():
        if request.method == "POST":
            action = request.form.get("action", "save_thresholds")
            if action == "save_thresholds":
                try:
                    low_val = int(request.form.get("risk_low_max", "35"))
                    high_val = int(request.form.get("risk_high_min", "65"))
                    ret_val = int(request.form.get("log_retention_days", "90"))
                    if not (10 <= low_val <= 60 and 40 <= high_val <= 95 and low_val < high_val):
                        raise ValueError("Cutoffs must satisfy 10 <= Low < High <= 95.")
                    if not (7 <= ret_val <= 3650):
                        raise ValueError("Retention days must be between 7 and 3650.")
                    SystemSetting.set_value("risk_low_max", str(low_val))
                    SystemSetting.set_value("risk_high_min", str(high_val))
                    SystemSetting.set_value("log_retention_days", str(ret_val))
                    db.session.commit()
                    log_activity("UPDATE_SETTINGS", "SystemSetting", "thresholds", f"low={low_val}, high={high_val}, retention={ret_val}d")
                    flash("System thresholds and retention settings saved.", "success")
                except ValueError as exc:
                    flash(str(exc), "danger")
            elif action == "cleanup_logs":
                ret_days = int(SystemSetting.get_value("log_retention_days", "90"))
                cutoff = utcnow() - timedelta(days=ret_days)
                deleted = ActivityLog.query.filter(ActivityLog.created_at < cutoff).delete()
                db.session.commit()
                log_activity("CLEANUP_LOGS", "ActivityLog", str(ret_days), f"Purged {deleted} old activity log rows")
                flash(f"Purged {deleted} activity logs older than {ret_days} days.", "info")
            return redirect(url_for("admin_settings"))

        low_val = int(SystemSetting.get_value("risk_low_max", "35"))
        high_val = int(SystemSetting.get_value("risk_high_min", "65"))
        ret_val = int(SystemSetting.get_value("log_retention_days", "90"))
        cutoff = utcnow() - timedelta(days=ret_val)
        total_logs = ActivityLog.query.count()
        old_logs = ActivityLog.query.filter(ActivityLog.created_at < cutoff).count()
        return render_template(
            "admin_settings.html",
            risk_low_max=low_val,
            risk_high_min=high_val,
            log_retention_days=ret_val,
            total_logs=total_logs,
            old_logs=old_logs,
        )


    @app.route("/admin/backup-json")
    @admin_required
    def backup_json():
        users_data = [
            {
                "full_name": u.full_name,
                "email": u.email,
                "password_hash": u.password_hash,
                "department": u.department,
                "role": "user",
                "created_at": u.created_at.isoformat() if u.created_at else None,
            }
            for u in User.query.order_by(User.id.asc()).all()
        ]
        settings_data = [
            {"key": s.key, "value": s.value}
            for s in SystemSetting.query.order_by(SystemSetting.key.asc()).all()
        ]
        goals_data = [
            {
                "user_email": (User.query.get(g.user_id).email if User.query.get(g.user_id) else None),
                "title": g.title,
                "is_completed": bool(g.is_completed),
            }
            for g in RecoveryGoal.query.order_by(RecoveryGoal.id.asc()).all()
        ]
        counts = {
            "users": len(users_data),
            "settings": len(settings_data),
            "recovery_goals": len(goals_data),
            "assessments": Assessment.query.count(),
            "activity_logs": ActivityLog.query.count(),
        }
        payload = {
            "exported_at": utcnow().isoformat(),
            "app": "MindPulse AI",
            "version": "v8",
            "record_counts": counts,
            "users": users_data,
            "system_settings": settings_data,
            "recovery_goals": goals_data,
        }
        raw_json = json.dumps(payload, indent=2)
        snap_name = f"mindpulse_backup_{utcnow().strftime('%Y%m%d_%H%M%S')}.json"
        db.session.add(DatabaseBackup(
            backup_name=snap_name,
            created_by=getattr(current_user, "username", "admin"),
            record_counts_json=json.dumps(counts),
            backup_json=raw_json,
        ))
        db.session.commit()
        log_activity("BACKUP_EXPORTED", "DatabaseBackup", snap_name, f"Exported backup {counts}")
        return send_file(
            io.BytesIO(raw_json.encode("utf-8")),
            as_attachment=True,
            download_name=snap_name,
            mimetype="application/json",
        )

    @app.route("/admin/restore-json", methods=["POST"])
    @admin_required
    def restore_json():
        file_obj = request.files.get("backup_file")
        if not file_obj or not file_obj.filename.lower().endswith(".json"):
            flash("Please upload a valid .json backup file.", "danger")
            return redirect(url_for("system_health"))
        try:
            payload = json.loads(file_obj.read().decode("utf-8"))
            if not isinstance(payload, dict) or payload.get("app") != "MindPulse AI":
                raise ValueError("Invalid MindPulse AI backup schema.")
        except Exception as exc:
            flash(f"Restore failed: {exc}", "danger")
            return redirect(url_for("system_health"))

        added_users = 0
        added_settings = 0
        added_goals = 0

        for s in payload.get("system_settings", []):
            k, v = str(s.get("key", "")).strip(), str(s.get("value", "")).strip()
            if k and not SystemSetting.query.filter_by(key=k).first():
                db.session.add(SystemSetting(key=k, value=v))
                added_settings += 1

        for u in payload.get("users", []):
            email = str(u.get("email", "")).strip().lower()
            pw_hash = str(u.get("password_hash", "")).strip()
            if email and pw_hash and not User.query.filter_by(email=email).first():
                new_u = User(
                    full_name=str(u.get("full_name", "Restored User"))[:120],
                    email=email,
                    department=u.get("department"),
                    role="user",
                    password_hash=pw_hash,
                )
                db.session.add(new_u)
                added_users += 1
        db.session.flush()

        for g in payload.get("recovery_goals", []):
            email = str(g.get("user_email") or "").strip().lower()
            title = str(g.get("title", "")).strip()[:160]
            user = User.query.filter_by(email=email).first() if email else None
            if user and title and not RecoveryGoal.query.filter_by(user_id=user.id, title=title).first():
                db.session.add(RecoveryGoal(user_id=user.id, title=title, is_completed=bool(g.get("is_completed"))))
                added_goals += 1

        db.session.commit()
        summary = f"users={added_users}, settings={added_settings}, goals={added_goals}"
        log_activity("BACKUP_RESTORED", "DatabaseBackup", file_obj.filename, summary)
        flash(f"Backup restored safely (no existing data wiped): {summary}.", "success")
        return redirect(url_for("system_health"))

    return app


if __name__ == "__main__":
    app = create_app()
    app.run(host="127.0.0.1", port=5000, debug=False)
