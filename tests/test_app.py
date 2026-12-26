"""
Automated security, RBAC, IDOR, and ML tests for MindPulse AI.
Run: python -m pytest tests/test_app.py -v
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import create_app
from models import Admin, Assessment, User, db


def make_test_app():
    return create_app({
        "TESTING": True,
        "SQLALCHEMY_DATABASE_URI": "sqlite:///:memory:",
        "WTF_CSRF_DISABLED": True,
        "FORCE_PASSWORD_CHANGE": False,
    })


def test_public_home_and_health():
    app = make_test_app()
    client = app.test_client()
    r = client.get("/")
    assert r.status_code == 200
    assert r.headers.get("X-Content-Type-Options") == "nosniff"
    assert r.headers.get("X-Frame-Options") == "DENY"
    assert client.get("/health").status_code == 200


def test_assess_requires_user_login():
    app = make_test_app()
    client = app.test_client()
    r = client.get("/assess", follow_redirects=False)
    assert r.status_code == 302
    assert "/login" in r.headers["Location"]


def test_registration_validation_and_role_escalation_block():
    app = make_test_app()
    client = app.test_client()
    # Weak password rejected
    r_weak = client.post("/register", data={
        "full_name": "Alice", "email": "alice@example.com",
        "password": "short", "confirm_password": "short", "consent": "on",
    })
    assert b"10 characters" in r_weak.data
    # Valid signup attempting role=admin injection -> forced to role='user'
    r_ok = client.post("/register", data={
        "full_name": "Alice", "email": "alice@example.com",
        "password": "Strong@Password1", "confirm_password": "Strong@Password1",
        "consent": "on", "role": "admin",
    }, follow_redirects=True)
    assert r_ok.status_code == 200
    with app.app_context():
        u = User.query.filter_by(email="alice@example.com").first()
        assert u is not None and u.role == "user"
    # Regular user blocked from /admin/
    assert client.get("/admin/").status_code == 403


def test_cross_user_idor_blocked():
    app = make_test_app()
    c_a = app.test_client()
    c_a.post("/register", data={
        "full_name": "User A", "email": "a@example.com",
        "password": "Strong@Password1", "confirm_password": "Strong@Password1", "consent": "on",
    })
    c_a.post("/assess", data={
        "age": 29, "gender": "Male", "job_role": "Software Engineer",
        "department_tag": "Engineering", "years_experience": 4,
        "work_mode": "Hybrid", "on_call_duty": "No",
        "weekly_hours": 46, "overtime_days_per_month": 4,
        "daily_screen_hours": 9, "meetings_per_day": 4,
        "sleep_hours": 6.5, "physical_activity_days": 2,
        "breaks_per_day": 2, "deadline_pressure": 3,
        "manager_support": 3, "work_life_balance": 3, "job_satisfaction": 3,
    })
    with app.app_context():
        code = Assessment.query.filter_by(source="public").first().anonymous_code

    c_b = app.test_client()
    c_b.post("/register", data={
        "full_name": "User B", "email": "b@example.com",
        "password": "Strong@Password2", "confirm_password": "Strong@Password2", "consent": "on",
    })
    assert c_b.get(f"/result/{code}").status_code == 403
    assert c_b.get(f"/result/{code}/pdf").status_code == 403


def test_brute_force_lockout():
    app = make_test_app()
    client = app.test_client()
    client.post("/register", data={
        "full_name": "Bob", "email": "bob@example.com",
        "password": "Strong@Password3", "confirm_password": "Strong@Password3", "consent": "on",
    })
    client.post("/logout")
    for _ in range(5):
        client.post("/login", data={"email": "bob@example.com", "password": "WrongPassword!"})
    locked = client.post("/login", data={"email": "bob@example.com", "password": "Strong@Password3"})
    assert b"locked" in locked.data.lower()
