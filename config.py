"""
Environment-driven configuration for MindPulse AI Platform.
Set DATABASE_URL (PostgreSQL recommended on Render/Neon/Supabase), SECRET_KEY,
ADMIN_USERNAME, ADMIN_EMAIL, ADMIN_PASSWORD (or ADMIN_INITIAL_PASSWORD), and
optional ADMIN_ACCESS_KEY via environment variables.
"""

from __future__ import annotations

import os
import secrets
from datetime import timedelta
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "instance"
OUTPUT_DIR = BASE_DIR / "outputs"
UPLOAD_DIR = BASE_DIR / "uploads"

DATA_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


def _normalize_database_url(raw_url: str | None) -> tuple[str, str]:
    """Normalize DATABASE_URL for SQLAlchemy 2.x (Neon/Supabase/Render compatible)."""
    url = (raw_url or "").strip()
    if not url:
        return (
            f"sqlite:///{(DATA_DIR / 'mindpulse.db').as_posix()}",
            "Local SQLite fallback",
        )
    if url.startswith("postgres://"):
        url = "postgresql+psycopg2://" + url[len("postgres://") :]
        return url, "PostgreSQL connected"
    if url.startswith("postgresql://"):
        url = "postgresql+psycopg2://" + url[len("postgresql://") :]
        return url, "PostgreSQL connected"
    if url.startswith("postgresql+"):
        return url, "PostgreSQL connected"
    if url.startswith("mysql"):
        return url, "MySQL connected"
    return url, "SQLite connected"


_DB_URI, _DB_LABEL = _normalize_database_url(os.environ.get("DATABASE_URL"))


class Config:
    SECRET_KEY = os.environ.get("SECRET_KEY") or secrets.token_hex(32)
    SQLALCHEMY_DATABASE_URI = _DB_URI
    DB_BACKEND_LABEL = _DB_LABEL
    SQLALCHEMY_TRACK_MODIFICATIONS = False
    SQLALCHEMY_ENGINE_OPTIONS = (
        {"pool_pre_ping": True, "pool_recycle": 1800}
        if not _DB_URI.startswith("sqlite")
        else {}
    )

    # Secure session cookie defaults
    PERMANENT_SESSION_LIFETIME = timedelta(
        minutes=int(os.environ.get("SESSION_TIMEOUT_MINUTES", "45"))
    )
    ADMIN_SESSION_TIMEOUT_MINUTES = int(os.environ.get("ADMIN_SESSION_TIMEOUT_MINUTES", "30"))
    SESSION_COOKIE_HTTPONLY = True
    SESSION_COOKIE_SAMESITE = "Lax"
    SESSION_COOKIE_SECURE = os.environ.get("SESSION_COOKIE_SECURE", "0") == "1"

    # Login brute-force protection
    MAX_LOGIN_ATTEMPTS = int(os.environ.get("MAX_LOGIN_ATTEMPTS", "5"))
    LOCKOUT_MINUTES = int(os.environ.get("LOCKOUT_MINUTES", "10"))

    # File upload limits (10 MB)
    MAX_CONTENT_LENGTH = 10 * 1024 * 1024
    ALLOWED_EXTENSIONS = {"csv", "xlsx", "xls", "json"}

    # Confidential Admin / Owner Bootstrap Credentials (seeded ONCE only if zero admins exist)
    DEFAULT_ADMIN_USERNAME = os.environ.get("ADMIN_USERNAME", "admin")
    DEFAULT_ADMIN_EMAIL = os.environ.get("ADMIN_EMAIL", "admin@mindpulse-it.local")
    DEFAULT_ADMIN_PASSWORD = (
        os.environ.get("ADMIN_INITIAL_PASSWORD")
        or os.environ.get("ADMIN_PASSWORD")
        or "Admin@123"
    )
    ADMIN_ACCESS_KEY = os.environ.get("ADMIN_ACCESS_KEY", "")
    ADMIN_LOGIN_PATH = os.environ.get("ADMIN_LOGIN_PATH", "/admin/login")
    FORCE_PASSWORD_CHANGE = os.environ.get("FORCE_PASSWORD_CHANGE", "1") == "1"

    # Paths
    OUTPUT_DIR = OUTPUT_DIR
    UPLOAD_DIR = UPLOAD_DIR
    MODEL_PATH = OUTPUT_DIR / "best_model_pipeline.joblib"
    COMP_CSV_PATH = OUTPUT_DIR / "model_comparison.csv"
    DEMO_CSV_PATH = OUTPUT_DIR / "synthetic_it_stress.csv"
