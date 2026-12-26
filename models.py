"""
SQLAlchemy ORM schema for MindPulse AI (9 tables).
SQLite by default; PostgreSQL-ready via DATABASE_URL environment variable.
"""

from __future__ import annotations

from datetime import datetime, timezone

from flask_login import UserMixin
from flask_sqlalchemy import SQLAlchemy
from werkzeug.security import check_password_hash, generate_password_hash

db = SQLAlchemy()


def utcnow() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


class Admin(UserMixin, db.Model):
    __tablename__ = "admins"

    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(64), unique=True, nullable=False, index=True)
    email = db.Column(db.String(120), unique=True, nullable=False, index=True)
    full_name = db.Column(db.String(120), nullable=False, default="System Administrator")
    password_hash = db.Column(db.String(256), nullable=False)
    role = db.Column(db.String(32), nullable=False, default="admin")
    must_change_password = db.Column(db.Boolean, nullable=False, default=True)
    is_active_account = db.Column(db.Boolean, nullable=False, default=True)
    failed_attempts = db.Column(db.Integer, nullable=False, default=0)
    locked_until = db.Column(db.DateTime, nullable=True)
    created_at = db.Column(db.DateTime, nullable=False, default=utcnow)
    last_login = db.Column(db.DateTime, nullable=True)

    activity_logs = db.relationship("ActivityLog", backref="admin", lazy=True)

    def set_password(self, raw_password: str) -> None:
        self.password_hash = generate_password_hash(raw_password)

    def check_password(self, raw_password: str) -> bool:
        return check_password_hash(self.password_hash, raw_password)

    def get_id(self) -> str:
        return f"admin:{self.id}"

    @property
    def is_active(self) -> bool:
        return self.is_active_account




class User(UserMixin, db.Model):
    """Registered end-user account (strictly role='user'; cannot access /admin/*)."""
    __tablename__ = "users"

    id = db.Column(db.Integer, primary_key=True)
    full_name = db.Column(db.String(120), nullable=False)
    email = db.Column(db.String(140), unique=True, nullable=False, index=True)
    password_hash = db.Column(db.String(256), nullable=False)
    role = db.Column(db.String(16), nullable=False, default="user")
    department = db.Column(db.String(80), nullable=True)
    consent_accepted_at = db.Column(db.DateTime, nullable=False, default=utcnow)
    is_active_account = db.Column(db.Boolean, nullable=False, default=True)
    failed_attempts = db.Column(db.Integer, nullable=False, default=0)
    locked_until = db.Column(db.DateTime, nullable=True)
    created_at = db.Column(db.DateTime, nullable=False, default=utcnow)
    last_login = db.Column(db.DateTime, nullable=True)

    assessments = db.relationship("Assessment", backref="user", lazy=True)

    def get_id(self) -> str:
        return f"user:{self.id}"

    def set_password(self, raw_password: str) -> None:
        self.password_hash = generate_password_hash(raw_password)

    def check_password(self, raw_password: str) -> bool:
        return check_password_hash(self.password_hash, raw_password)

    @property
    def is_active(self) -> bool:
        return self.is_active_account


class Employee(db.Model):
    __tablename__ = "employees"

    id = db.Column(db.Integer, primary_key=True)
    employee_code = db.Column(db.String(32), unique=True, nullable=False, index=True)
    name = db.Column(db.String(120), nullable=False, index=True)
    email = db.Column(db.String(140), unique=True, nullable=False, index=True)
    department = db.Column(db.String(80), nullable=False, index=True)
    job_role = db.Column(db.String(80), nullable=False, index=True)
    experience_years = db.Column(db.Float, nullable=False, default=0.0)
    work_mode = db.Column(db.String(32), nullable=False, default="Hybrid")
    gender = db.Column(db.String(32), nullable=False, default="Male")
    age = db.Column(db.Integer, nullable=False, default=28)
    on_call_duty = db.Column(db.String(8), nullable=False, default="No")
    created_at = db.Column(db.DateTime, nullable=False, default=utcnow)
    updated_at = db.Column(db.DateTime, nullable=False, default=utcnow, onupdate=utcnow)

    assessments = db.relationship(
        "Assessment", backref="employee", lazy=True, cascade="all, delete-orphan"
    )
    history_entries = db.relationship(
        "AssessmentHistory", backref="employee", lazy=True, cascade="all, delete-orphan"
    )


class Assessment(db.Model):
    __tablename__ = "assessments"

    id = db.Column(db.Integer, primary_key=True)
    # Nullable for anonymous public self-assessments
    employee_id = db.Column(db.Integer, db.ForeignKey("employees.id"), nullable=True, index=True)
    user_id = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=True, index=True)
    anonymous_code = db.Column(db.String(24), unique=True, nullable=True, index=True)
    source = db.Column(db.String(16), nullable=False, default="admin", index=True)  # 'public' or 'admin'
    department_tag = db.Column(db.String(80), nullable=True, index=True)
    duration_seconds = db.Column(db.Float, nullable=True)

    conducted_by_id = db.Column(db.Integer, db.ForeignKey("admins.id"), nullable=True)
    assessment_date = db.Column(db.DateTime, nullable=False, default=utcnow, index=True)
    status = db.Column(db.String(32), nullable=False, default="Completed")
    notes = db.Column(db.Text, nullable=True)

    # 17 dataset-supported input features
    age = db.Column(db.Integer, nullable=False)
    years_experience = db.Column(db.Float, nullable=False)
    gender = db.Column(db.String(32), nullable=False)
    job_role = db.Column(db.String(80), nullable=False)
    work_mode = db.Column(db.String(32), nullable=False)
    on_call_duty = db.Column(db.String(8), nullable=False)
    weekly_hours = db.Column(db.Float, nullable=False)
    overtime_days_per_month = db.Column(db.Float, nullable=False)
    sleep_hours = db.Column(db.Float, nullable=False)
    daily_screen_hours = db.Column(db.Float, nullable=False)
    meetings_per_day = db.Column(db.Float, nullable=False)
    deadline_pressure = db.Column(db.Integer, nullable=False)
    manager_support = db.Column(db.Integer, nullable=False)
    work_life_balance = db.Column(db.Integer, nullable=False)
    job_satisfaction = db.Column(db.Integer, nullable=False)
    physical_activity_days = db.Column(db.Integer, nullable=False)
    breaks_per_day = db.Column(db.Integer, nullable=False)

    # 3 engineered ratios derived strictly from the modeled inputs
    hours_to_sleep_ratio = db.Column(db.Float, nullable=False)
    pressure_support_gap = db.Column(db.Float, nullable=False)
    overload_index = db.Column(db.Float, nullable=False)

    prediction = db.relationship(
        "PredictionResult",
        backref="assessment",
        uselist=False,
        cascade="all, delete-orphan",
    )
    history_entry = db.relationship(
        "AssessmentHistory",
        backref="assessment",
        uselist=False,
        cascade="all, delete-orphan",
    )


class PredictionResult(db.Model):
    __tablename__ = "prediction_results"

    id = db.Column(db.Integer, primary_key=True)
    assessment_id = db.Column(
        db.Integer, db.ForeignKey("assessments.id"), unique=True, nullable=False, index=True
    )
    predicted_category = db.Column(db.String(32), nullable=False, index=True)  # Low / Moderate / High
    predicted_binary = db.Column(db.Integer, nullable=False)
    risk_probability = db.Column(db.Float, nullable=False)
    risk_level = db.Column(db.String(32), nullable=False, index=True)  # Minimal / Elevated / Critical
    model_name = db.Column(db.String(64), nullable=False)
    explanation_method = db.Column(db.String(64), nullable=False, default="SHAP")
    plain_explanation = db.Column(db.Text, nullable=False, default="")
    top_risk_factors = db.Column(db.Text, nullable=False, default="[]")
    protective_factors = db.Column(db.Text, nullable=False, default="[]")
    recommendations = db.Column(db.Text, nullable=False, default="[]")
    shap_values_json = db.Column(db.Text, nullable=False, default="[]")
    explanation_image = db.Column(db.String(256), nullable=True)
    processing_ms = db.Column(db.Float, nullable=True)
    created_at = db.Column(db.DateTime, nullable=False, default=utcnow)


class AssessmentHistory(db.Model):
    __tablename__ = "assessment_history"

    id = db.Column(db.Integer, primary_key=True)
    employee_id = db.Column(db.Integer, db.ForeignKey("employees.id"), nullable=False, index=True)
    assessment_id = db.Column(db.Integer, db.ForeignKey("assessments.id"), nullable=False, index=True)
    predicted_category = db.Column(db.String(32), nullable=False)
    risk_probability = db.Column(db.Float, nullable=False)
    summary = db.Column(db.Text, nullable=False)
    recorded_at = db.Column(db.DateTime, nullable=False, default=utcnow, index=True)


class ApplicationEvent(db.Model):
    """Privacy-conscious anonymous usage telemetry (no PII stored)."""
    __tablename__ = "application_events"

    id = db.Column(db.Integer, primary_key=True)
    session_hash = db.Column(db.String(64), nullable=False, index=True)
    event_type = db.Column(db.String(48), nullable=False, index=True)  # page_view, assessment_start, assessment_complete, pdf_download
    module = db.Column(db.String(64), nullable=False, index=True)
    created_at = db.Column(db.DateTime, nullable=False, default=utcnow, index=True)


class ModelVersion(db.Model):
    """Tracks trained ML model versions and offline evaluation metrics."""
    __tablename__ = "model_versions"

    id = db.Column(db.Integer, primary_key=True)
    version_tag = db.Column(db.String(32), unique=True, nullable=False, index=True)
    model_name = db.Column(db.String(64), nullable=False)
    is_active = db.Column(db.Boolean, nullable=False, default=False, index=True)
    dataset_info = db.Column(db.String(200), nullable=False, default="Synthetic IT Workplace Survey (1,200 rows)")
    feature_count = db.Column(db.Integer, nullable=False, default=20)
    metrics_json = db.Column(db.Text, nullable=False, default="{}")
    trained_at = db.Column(db.DateTime, nullable=False, default=utcnow)


class SystemError(db.Model):
    """Tracks application/prediction errors and response latency for system health."""
    __tablename__ = "system_errors"

    id = db.Column(db.Integer, primary_key=True)
    endpoint = db.Column(db.String(120), nullable=False, index=True)
    error_type = db.Column(db.String(80), nullable=False)
    message = db.Column(db.Text, nullable=False)
    response_ms = db.Column(db.Float, nullable=True)
    created_at = db.Column(db.DateTime, nullable=False, default=utcnow, index=True)


class ActivityLog(db.Model):
    __tablename__ = "activity_logs"

    id = db.Column(db.Integer, primary_key=True)
    admin_id = db.Column(db.Integer, db.ForeignKey("admins.id"), nullable=True, index=True)
    action = db.Column(db.String(80), nullable=False, index=True)
    entity_type = db.Column(db.String(64), nullable=True)
    entity_id = db.Column(db.String(64), nullable=True)
    details = db.Column(db.Text, nullable=True)
    ip_address = db.Column(db.String(64), nullable=True)
    created_at = db.Column(db.DateTime, nullable=False, default=utcnow, index=True)


class RecoveryGoal(db.Model):
    __tablename__ = "recovery_goals"

    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=False, index=True)
    title = db.Column(db.String(160), nullable=False)
    is_completed = db.Column(db.Boolean, nullable=False, default=False)
    created_at = db.Column(db.DateTime, nullable=False, default=utcnow, index=True)


class SystemSetting(db.Model):
    __tablename__ = "system_settings"

    key = db.Column(db.String(64), primary_key=True)
    value = db.Column(db.String(255), nullable=False)
    updated_at = db.Column(db.DateTime, nullable=False, default=utcnow, onupdate=utcnow)

    @classmethod
    def get_value(cls, key: str, default: str) -> str:
        row = cls.query.filter_by(key=key).first()
        return row.value if row else default

    @classmethod
    def set_value(cls, key: str, value: str) -> None:
        row = cls.query.filter_by(key=key).first()
        if row:
            row.value = str(value)
        else:
            db.session.add(cls(key=key, value=str(value)))


class DatabaseBackup(db.Model):
    __tablename__ = "backups"

    id = db.Column(db.Integer, primary_key=True)
    backup_name = db.Column(db.String(120), nullable=False)
    created_by = db.Column(db.String(80), nullable=False, default="admin")
    record_counts_json = db.Column(db.Text, nullable=False, default="{}")
    backup_json = db.Column(db.Text, nullable=False, default="{}")
    created_at = db.Column(db.DateTime, nullable=False, default=utcnow, index=True)
