"""
Database initialization & optional sample data seeder.
Run:
    python init_db.py
    python init_db.py --seed    # optional: loads 18 realistic IT employees & assessments
"""

from __future__ import annotations

import argparse
import json
import random
from datetime import datetime, timedelta

from config import Config
from ml_service import StressPredictorService
from models import Admin, Assessment, AssessmentHistory, Employee, PredictionResult, db


def create_tables_and_admin(app) -> None:
    with app.app_context():
        db.create_all()
        existing = Admin.query.filter_by(username=Config.DEFAULT_ADMIN_USERNAME).first()
        if not existing:
            admin = Admin(
                username=Config.DEFAULT_ADMIN_USERNAME,
                email=Config.DEFAULT_ADMIN_EMAIL,
                full_name="Lead Administrator",
                role="admin",
                must_change_password=Config.FORCE_PASSWORD_CHANGE,
            )
            admin.set_password(Config.DEFAULT_ADMIN_PASSWORD)
            db.session.add(admin)
            db.session.commit()
            print(f"[OK] Created default admin user '{admin.username}' (password change required on first login: {admin.must_change_password}).")
        else:
            print(f"[INFO] Admin user '{existing.username}' already exists.")


def seed_sample_records(app, predictor: StressPredictorService) -> None:
    """Populate realistic starter employees & historical assessments in SQLite for live DB demos."""
    with app.app_context():
        if Employee.query.count() > 0:
            print("[INFO] Employees already exist in database; skipping seed.")
            return

        rng = random.Random(42)
        admin = Admin.query.first()
        sample_people = [
            ("EMP-1001", "Arjun Nair", "arjun.nair@mindpulse-it.local", "Engineering", "Software Engineer", 4.5, "Hybrid", "Male", 28, "No"),
            ("EMP-1002", "Priya Sharma", "priya.sharma@mindpulse-it.local", "Cloud & SRE", "DevOps/SRE", 6.0, "Remote", "Female", 31, "Yes"),
            ("EMP-1003", "Rohan Kulkarni", "rohan.k@mindpulse-it.local", "Data & AI", "Data Scientist", 3.5, "Hybrid", "Male", 27, "No"),
            ("EMP-1004", "Sneha Reddy", "sneha.reddy@mindpulse-it.local", "Quality Assurance", "QA Engineer", 5.0, "Onsite", "Female", 29, "No"),
            ("EMP-1005", "Vikram Menon", "vikram.menon@mindpulse-it.local", "Delivery", "Project Manager", 10.0, "Hybrid", "Male", 37, "Yes"),
            ("EMP-1006", "Ananya Iyer", "ananya.iyer@mindpulse-it.local", "IT Operations", "IT Support", 3.0, "Onsite", "Female", 26, "Yes"),
            ("EMP-1007", "Karthik Verma", "karthik.v@mindpulse-it.local", "Engineering", "Software Engineer", 7.0, "Remote", "Male", 32, "No"),
            ("EMP-1008", "Meera Joshi", "meera.joshi@mindpulse-it.local", "Cloud & SRE", "DevOps/SRE", 4.0, "Hybrid", "Female", 28, "Yes"),
            ("EMP-1009", "Siddharth Das", "siddharth.d@mindpulse-it.local", "Data & AI", "Data Scientist", 5.5, "Remote", "Male", 30, "No"),
            ("EMP-1010", "Divya Kapoor", "divya.k@mindpulse-it.local", "Engineering", "Software Engineer", 2.0, "Onsite", "Female", 24, "No"),
            ("EMP-1011", "Rahul Rao", "rahul.rao@mindpulse-it.local", "Delivery", "Project Manager", 9.0, "Hybrid", "Male", 35, "No"),
            ("EMP-1012", "Neha Gupta", "neha.gupta@mindpulse-it.local", "Quality Assurance", "QA Engineer", 3.5, "Remote", "Female", 27, "No"),
        ]

        now = datetime.utcnow()
        for code, name, email, dept, role, exp, mode, gender, age, on_call in sample_people:
            emp = Employee(
                employee_code=code,
                name=name,
                email=email,
                department=dept,
                job_role=role,
                experience_years=exp,
                work_mode=mode,
                gender=gender,
                age=age,
                on_call_duty=on_call,
            )
            db.session.add(emp)
            db.session.flush()

            # 2 assessments over recent months so trend charts are populated from real DB rows
            for months_ago in (2, 0):
                raw = {
                    "age": age,
                    "years_experience": exp,
                    "gender": gender,
                    "job_role": role,
                    "work_mode": mode,
                    "on_call_duty": on_call,
                    "weekly_hours": round(rng.uniform(38, 62), 1),
                    "overtime_days_per_month": rng.randint(1, 14),
                    "sleep_hours": round(rng.uniform(4.8, 8.2), 1),
                    "daily_screen_hours": round(rng.uniform(7.0, 13.0), 1),
                    "meetings_per_day": rng.randint(2, 8),
                    "deadline_pressure": rng.randint(1, 5),
                    "manager_support": rng.randint(1, 5),
                    "work_life_balance": rng.randint(1, 5),
                    "job_satisfaction": rng.randint(2, 5),
                    "physical_activity_days": rng.randint(0, 6),
                    "breaks_per_day": rng.randint(0, 5),
                }
                res = predictor.predict_and_explain(raw)
                dt = now - timedelta(days=months_ago * 30 + rng.randint(0, 10))
                a = Assessment(
                    employee_id=emp.id,
                    conducted_by_id=admin.id if admin else None,
                    assessment_date=dt,
                    status="Completed",
                    age=raw["age"],
                    years_experience=raw["years_experience"],
                    gender=raw["gender"],
                    job_role=raw["job_role"],
                    work_mode=raw["work_mode"],
                    on_call_duty=raw["on_call_duty"],
                    weekly_hours=raw["weekly_hours"],
                    overtime_days_per_month=raw["overtime_days_per_month"],
                    sleep_hours=raw["sleep_hours"],
                    daily_screen_hours=raw["daily_screen_hours"],
                    meetings_per_day=raw["meetings_per_day"],
                    deadline_pressure=raw["deadline_pressure"],
                    manager_support=raw["manager_support"],
                    work_life_balance=raw["work_life_balance"],
                    job_satisfaction=raw["job_satisfaction"],
                    physical_activity_days=raw["physical_activity_days"],
                    breaks_per_day=raw["breaks_per_day"],
                    hours_to_sleep_ratio=res["hours_to_sleep_ratio"],
                    pressure_support_gap=res["pressure_support_gap"],
                    overload_index=res["overload_index"],
                )
                db.session.add(a)
                db.session.flush()

                pred = PredictionResult(
                    assessment_id=a.id,
                    predicted_category=res["predicted_category"],
                    predicted_binary=res["predicted_binary"],
                    risk_probability=res["risk_probability"],
                    risk_level=res["risk_level"],
                    model_name=res["model_name"],
                    explanation_method=res["explanation_method"],
                    top_risk_factors=json.dumps(res["top_risk_factors"]),
                    protective_factors=json.dumps(res["protective_factors"]),
                    recommendations=json.dumps(res["recommendations"]),
                    shap_values_json=json.dumps(res["all_contributions"]),
                    explanation_image=res["explanation_image"],
                    created_at=dt,
                )
                db.session.add(pred)
                db.session.add(AssessmentHistory(
                    employee_id=emp.id,
                    assessment_id=a.id,
                    predicted_category=res["predicted_category"],
                    risk_probability=res["risk_probability"],
                    summary=f"{res['predicted_category']} stress ({res['risk_probability']*100:.1f}%) via {res['model_name']}",
                    recorded_at=dt,
                ))

        db.session.commit()
        print(f"[OK] Seeded {len(sample_people)} sample employees and {len(sample_people)*2} real DB assessments.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Initialize MindPulse IT database")
    parser.add_argument("--seed", action="store_true", help="Seed sample employees and assessments")
    args = parser.parse_args()

    from app import create_app
    application = create_app()
    create_tables_and_admin(application)
    if args.seed:
        seed_sample_records(application, application.extensions["predictor"])
