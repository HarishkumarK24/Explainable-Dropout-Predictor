import io
import os
import ssl
import json
from datetime import datetime
from contextlib import asynccontextmanager
from typing import Dict, List, Optional, Any

import numpy as np
import pandas as pd
import xgboost as xgb
import shap
from fastapi import FastAPI, HTTPException, UploadFile, File, Query, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from pydantic import BaseModel, Field, ConfigDict
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_recall_curve

# Database imports
from sqlalchemy import create_engine, Column, Integer, String, Float, DateTime
from sqlalchemy.orm import declarative_base, sessionmaker, Session

# PDF imports
from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors

ssl._create_default_https_context = ssl._create_unverified_context
np.random.seed(42)

# ==========================================
# DATABASE SETUP (SQLite)
# ==========================================
SQLALCHEMY_DATABASE_URL = "sqlite:///./student_retention.db"
engine = create_engine(SQLALCHEMY_DATABASE_URL, connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


class EvaluationRecord(Base):
    __tablename__ = "evaluations"

    id = Column(Integer, primary_key=True, index=True)
    student_id = Column(String, index=True)
    education_level = Column(String)
    dropout_probability = Column(Float)
    is_high_risk = Column(Integer)
    baseline_score = Column(Float)
    recent_score = Column(Float)
    attendance_pct = Column(Float)
    failures = Column(Integer)
    timestamp = Column(DateTime, default=datetime.utcnow)


Base.metadata.create_all(bind=engine)


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


# ==========================================
# GLOBAL MODEL CONTAINER
# ==========================================
class ModelContainer:
    model: Optional[xgb.XGBClassifier] = None
    explainer: Optional[shap.TreeExplainer] = None
    best_threshold: float = 0.5
    feature_names: List[str] = []
    max_absences: float = 93.0


ml_state = ModelContainer()

# ==========================================
# HELPER FUNCTIONS & PREPROCESSING
# ==========================================
def preprocess_raw_df(df_input: pd.DataFrame) -> pd.DataFrame:
    df = df_input.copy()

    features_to_remove = ['romantic', 'Dalc', 'Walc']
    df = df.drop(columns=[col for col in features_to_remove if col in df.columns], errors='ignore')

    if 'attendance_percentage' not in df.columns and 'absences' in df.columns:
        max_abs = max(ml_state.max_absences, 1)
        df['attendance_percentage'] = np.round(100 * (1 - (df['absences'] / max_abs)), 1)
    elif 'attendance_percentage' not in df.columns:
        df['attendance_percentage'] = 85.0

    if 'G1' in df.columns:
        df['midterm_marks'] = (df['G1'] / 20.0) * 100
    elif 'midterm_marks' not in df.columns:
        df['midterm_marks'] = 50.0

    if 'G2' in df.columns:
        df['term2_marks'] = (df['G2'] / 20.0) * 100
    elif 'term2_marks' not in df.columns:
        df['term2_marks'] = 50.0

    df['grade_momentum'] = df['term2_marks'] - df['midterm_marks']
    df['average_marks'] = (df['midterm_marks'] + df['term2_marks']) / 2.0
    df['academic_risk_index'] = (100 - df['average_marks']) * (100 - df['attendance_percentage']) / 100

    if 'failures' not in df.columns:
        df['failures'] = 0
    df['failure_risk_mult'] = df['failures'] * (df['academic_risk_index'] + 1)

    drop_cols = ['G3', 'G1', 'G2', 'absences', 'dropout_risk', 'education_level', 'current_semester', 'semester_marks', 'first_term_mark', 'mid_term_mark', 'last_term_mark', 'student_id', 'save_to_db']
    df_model = df.drop(columns=[c for c in drop_cols if c in df.columns], errors='ignore')

    categorical_cols = df_model.select_dtypes(include=['object', 'category']).columns
    if len(categorical_cols) > 0:
        df_encoded = pd.get_dummies(df_model, columns=categorical_cols, drop_first=True)
    else:
        df_encoded = df_model

    for col in ml_state.feature_names:
        if col not in df_encoded.columns:
            df_encoded[col] = 0

    return df_encoded[ml_state.feature_names]


def translate_feature_to_natural_text(feat_name: str, val: Any, student_raw: Dict[str, Any]) -> str:
    if feat_name == 'midterm_marks':
        return f"Baseline Academic Score: Averaged {float(student_raw.get('midterm_marks', 0)):.1f}% in baseline terms/semesters."
    elif feat_name == 'term2_marks':
        return f"Recent Assessment Score: Scored {float(student_raw.get('term2_marks', 0)):.1f}% in recent assessment."
    elif feat_name == 'average_marks':
        return f"Overall Academic Average: Cumulative average is {float(student_raw.get('average_marks', 0)):.1f}%."
    elif feat_name == 'grade_momentum':
        momentum = float(student_raw.get('grade_momentum', 0))
        if momentum < 0:
            return f"Declining Grade Momentum: Marks dropped by {abs(momentum):.1f}% over recent terms."
        return f"Positive Grade Momentum: Marks improved by {momentum:.1f}% across terms."
    elif feat_name == 'academic_risk_index':
        return "Compound Academic Risk Index: High joint risk from low grades and absences."
    elif feat_name == 'failure_risk_mult':
        return "Backlog Multiplier: Active course failures compounding academic risk."
    elif feat_name == 'attendance_percentage':
        return f"Class Attendance Rate: Attendance is currently at {float(student_raw.get('attendance_percentage', 0)):.1f}%."
    elif feat_name == 'failures':
        return f"Past Subject Backlogs: Student has {int(student_raw.get('failures', 0))} course failures."
    elif feat_name == 'studytime':
        levels = {1: "<2 hours/week", 2: "2-5 hours/week", 3: "5-10 hours/week", 4: ">10 hours/week"}
        return f"Weekly Study Time: Dedicated study time is {levels.get(int(student_raw.get('studytime', 1)), 'N/A')}."
    elif feat_name == 'age':
        return f"Student Age: Student is {int(val)} years old."

    clean_name = feat_name.replace('_', ' ').replace('Yes', '').strip().title()
    return f"{clean_name}: Value is {val}."


def generate_interventions(student_raw: Dict[str, Any], is_high_risk: bool) -> List[str]:
    if not is_high_risk:
        return ["Student is on a stable academic trajectory. Continue standard progress monitoring."]

    actions = []
    avg_marks = float(student_raw.get('average_marks', 100))
    failures = int(student_raw.get('failures', 0))
    att = float(student_raw.get('attendance_percentage', 100))
    momentum = float(student_raw.get('grade_momentum', 0))

    if failures > 0 or avg_marks < 50:
        actions.append("Academic Remediation: Assign peer tutor for high-difficulty subjects / backlog clearance.")
    if att < 75:
        actions.append("Attendance Intervention: Schedule counselor check-in regarding class absences.")
    if momentum < 0:
        actions.append("Trajectory Alert: Conduct academic check-in to halt downward grade momentum.")
    if not actions:
        actions.append("Holistic Advising: Schedule progress review session with department advisor.")

    return actions


# ==========================================
# MODEL INITIALIZATION WITH MONOTONIC CONSTRAINTS
# ==========================================
def train_and_initialize_backend():
    print("[+] Initializing Monotonic XGBoost + SHAP Engine...")
    csv_file = "student-mat.csv"

    if os.path.exists(csv_file):
        try:
            df = pd.read_csv(csv_file, sep=';')
            if 'G3' not in df.columns:
                df = pd.read_csv(csv_file, sep=',')
        except Exception:
            df = pd.read_csv(csv_file, sep=',')
    else:
        n = 500
        studytime = np.random.choice([1, 2, 3, 4], n, p=[0.3, 0.4, 0.2, 0.1])
        failures = np.random.choice([0, 1, 2, 3], n, p=[0.6, 0.25, 0.1, 0.05])
        absences = np.random.exponential(scale=8, size=n).astype(int)
        
        G1 = np.clip(np.random.normal(loc=12.0, scale=3.0, size=n) - failures * 2.0 + studytime * 0.8, 0, 20)
        G2 = np.clip(G1 + np.random.normal(loc=0, scale=1.2, size=n) - (absences > 12) * 2.5, 0, 20)
        G3 = np.clip(0.35 * G1 + 0.60 * G2 - 1.5 * failures - (absences / 5.0) + np.random.normal(loc=0, scale=0.5, size=n), 0, 20)

        df = pd.DataFrame({
            'school': np.random.choice(['GP', 'MS'], n),
            'sex': np.random.choice(['F', 'M'], n),
            'age': np.random.randint(15, 22, n),
            'studytime': studytime,
            'failures': failures,
            'absences': absences,
            'G1': np.round(G1, 1),
            'G2': np.round(G2, 1),
            'G3': np.round(G3, 1),
            'higher': np.random.choice(['yes', 'no'], n, p=[0.85, 0.15]),
            'paid': np.random.choice(['yes', 'no'], n, p=[0.45, 0.55]),
            'activities': np.random.choice(['yes', 'no'], n, p=[0.5, 0.5]),
            'Mjob': np.random.choice(['at_home', 'health', 'other', 'services', 'teacher'], n),
            'Fjob': np.random.choice(['teacher', 'other', 'services', 'health', 'at_home'], n)
        })

    df = df.drop(columns=[c for c in ['romantic', 'Dalc', 'Walc'] if c in df.columns], errors='ignore')
    ml_state.max_absences = float(max(df['absences'].max(), 1)) if 'absences' in df.columns else 93.0

    df['attendance_percentage'] = np.round(100 * (1 - (df['absences'] / ml_state.max_absences)), 1) if 'absences' in df.columns else 85.0
    df['midterm_marks'] = (df['G1'] / 20.0) * 100 if 'G1' in df.columns else 50.0
    df['term2_marks'] = (df['G2'] / 20.0) * 100 if 'G2' in df.columns else 50.0
    df['grade_momentum'] = df['term2_marks'] - df['midterm_marks']
    df['average_marks'] = (df['midterm_marks'] + df['term2_marks']) / 2.0
    df['academic_risk_index'] = (100 - df['average_marks']) * (100 - df['attendance_percentage']) / 100
    df['failures'] = df['failures'] if 'failures' in df.columns else 0
    df['failure_risk_mult'] = df['failures'] * (df['academic_risk_index'] + 1)
    
    df['dropout_risk'] = ((df['G3'] < 10) | (df['failures'] >= 2) | (df['attendance_percentage'] < 60)).astype(int) if 'G3' in df.columns else np.random.choice([0, 1], len(df))

    df_model = df.drop(columns=['G3', 'G1', 'G2', 'absences'], errors='ignore')
    categorical_cols = df_model.select_dtypes(include=['object']).columns
    df_encoded = pd.get_dummies(df_model, columns=categorical_cols, drop_first=True) if len(categorical_cols) > 0 else df_model

    X = df_encoded.drop(columns=['dropout_risk'])
    y = df_encoded['dropout_risk']

    ml_state.feature_names = X.columns.tolist()

    # Enforce strict Monotonic Constraints
    monotone_dict = {}
    for col in ml_state.feature_names:
        if col in ['failures', 'academic_risk_index', 'failure_risk_mult', 'age']:
            monotone_dict[col] = 1
        elif col in ['attendance_percentage', 'midterm_marks', 'term2_marks', 'average_marks', 'grade_momentum', 'studytime']:
            monotone_dict[col] = -1
        else:
            monotone_dict[col] = 0

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    pos_count = sum(y_train)
    neg_count = len(y_train) - pos_count
    scale_pos_weight = (neg_count / pos_count) if pos_count > 0 else 1.0

    model = xgb.XGBClassifier(
        n_estimators=180,
        max_depth=4,
        learning_rate=0.04,
        subsample=0.85,
        colsample_bytree=0.85,
        scale_pos_weight=scale_pos_weight,
        monotone_constraints=monotone_dict,
        eval_metric='logloss',
        random_state=42
    )
    model.fit(X_train, y_train)

    y_proba_train = model.predict_proba(X_train)[:, 1]
    precisions, recalls, thresholds = precision_recall_curve(y_train, y_proba_train)
    f1_scores = 2 * (precisions * recalls) / (precisions + recalls + 1e-10)

    ml_state.model = model
    ml_state.explainer = shap.TreeExplainer(model)
    ml_state.best_threshold = float(thresholds[np.argmax(f1_scores)]) if len(thresholds) > 0 else 0.5

    print(f"[+] Engine Ready! Monotonic Constraints Applied. Features: {len(ml_state.feature_names)} | Threshold: {ml_state.best_threshold:.4f}")


@asynccontextmanager
async def lifespan(app: FastAPI):
    train_and_initialize_backend()
    yield


app = FastAPI(
    title="Student Dropout Intelligence Platform API",
    description="Production Monotonic XGBoost + SHAP Retention Diagnostics API",
    version="3.3.0",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ==========================================
# PYDANTIC SCHEMAS
# ==========================================
class LoginRequest(BaseModel):
    username: str
    password: str


class StudentInput(BaseModel):
    student_id: Optional[str] = "STU-1001"
    education_level: str = Field(default="school", description="'school' or 'college'")
    
    first_term_mark: Optional[float] = 80.0
    mid_term_mark: Optional[float] = 75.0
    last_term_mark: Optional[float] = 45.0
    
    current_semester: Optional[int] = 4
    semester_marks: Optional[List[float]] = Field(default=[80.0, 75.0, 70.0, 45.0])
    
    absences: Optional[int] = 20
    failures: Optional[int] = 1
    studytime: Optional[int] = 1
    age: Optional[int] = 17
    higher: Optional[str] = "no"
    activities: Optional[str] = "no"
    reason: Optional[str] = "other"
    paid: Optional[str] = "no"
    Mjob: Optional[str] = "at_home"
    Fjob: Optional[str] = "services"
    save_to_db: Optional[bool] = True

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "student_id": "STU-2026",
                "education_level": "college",
                "current_semester": 4,
                "semester_marks": [80.0, 75.0, 70.0, 45.0],
                "absences": 15,
                "failures": 1,
                "studytime": 2,
                "age": 20,
                "save_to_db": True
            }
        }
    )


class ChatRequest(BaseModel):
    student_id: str
    education_level: Optional[str] = "college"
    current_semester: Optional[int] = 4
    semester_marks: Optional[List[float]] = []
    first_term_mark: Optional[float] = 0.0
    mid_term_mark: Optional[float] = 0.0
    last_term_mark: Optional[float] = 0.0
    attendance_pct: Optional[float] = 80.0
    absences: Optional[int] = 20
    failures: Optional[int] = 1
    study_hours: Optional[float] = 2.0
    mjob: Optional[str] = "Homemaker"
    fjob: Optional[str] = "Service"
    risk_probability: float
    is_high_risk: bool
    top_drivers: List[str]
    user_query: str


# ==========================================
# ENDPOINTS
# ==========================================
@app.post("/login", tags=["Auth"])
def login(auth: LoginRequest):
    if auth.username == "admin" and auth.password == "admin123":
        return {"status": "success", "token": "session-token-2026", "user": "Admin User"}
    raise HTTPException(status_code=401, detail="Invalid Username or Password.")

@app.get("/", tags=["System"])
def root():
    return {
        "status": "online",
        "message": "Student Retention Intelligence Platform API is Running!",
        "docs": "/docs"
    }

@app.get("/health", tags=["System"])
def health_check():
    return {
        "status": "healthy",
        "model_loaded": ml_state.model is not None,
        "feature_count": len(ml_state.feature_names),
        "optimal_threshold": ml_state.best_threshold
    }


@app.post("/predict", tags=["Inference"])
def predict_dropout_risk(student: StudentInput, db: Session = Depends(get_db)):
    if ml_state.model is None:
        raise HTTPException(status_code=500, detail="Model backend is not initialized.")

    raw_dict = student.model_dump()
    
    if student.education_level == "college" and student.semester_marks and len(student.semester_marks) > 0:
        sems = student.semester_marks
        g1_mark = float(np.mean(sems[:-1])) if len(sems) > 1 else float(sems[0])
        g2_mark = float(sems[-1])
    else:
        g1_mark = (student.first_term_mark + student.mid_term_mark) / 2.0 if student.first_term_mark and student.mid_term_mark else 60.0
        g2_mark = student.last_term_mark if student.last_term_mark is not None else 50.0

    raw_dict['G1'] = (g1_mark / 100.0) * 20.0
    raw_dict['G2'] = (g2_mark / 100.0) * 20.0

    df_raw = pd.DataFrame([raw_dict])
    X_processed = preprocess_raw_df(df_raw)
    prob = float(ml_state.model.predict_proba(X_processed)[0, 1])
    is_high_risk = prob >= ml_state.best_threshold

    processed_raw = df_raw.copy()
    max_abs = max(ml_state.max_absences, 1)
    att_pct = float(np.round(100 * (1 - (processed_raw['absences'].values[0] / max_abs)), 1))
    processed_raw['attendance_percentage'] = att_pct
    processed_raw['midterm_marks'] = g1_mark
    processed_raw['term2_marks'] = g2_mark
    processed_raw['average_marks'] = (g1_mark + g2_mark) / 2.0
    processed_raw['grade_momentum'] = g2_mark - g1_mark

    raw_summary = processed_raw.iloc[0].to_dict()
    interventions = generate_interventions(raw_summary, is_high_risk)

    if student.save_to_db:
        record = EvaluationRecord(
            student_id=student.student_id or "STU-ANON",
            education_level=student.education_level,
            dropout_probability=round(prob, 4),
            is_high_risk=1 if is_high_risk else 0,
            baseline_score=round(g1_mark, 1),
            recent_score=round(g2_mark, 1),
            attendance_pct=att_pct,
            failures=student.failures or 0
        )
        db.add(record)
        db.commit()

    return {
        "dropout_probability": round(prob, 4),
        "risk_threshold": round(ml_state.best_threshold, 4),
        "is_high_risk": is_high_risk,
        "status_label": "HIGH DROPOUT RISK ⚠️" if is_high_risk else "LOW RISK / RETAINED ✅",
        "key_metrics_summary": {
            "midterm_marks": round(g1_mark, 1),
            "term2_marks": round(g2_mark, 1),
            "attendance_percentage": att_pct,
            "failures": int(raw_summary['failures']),
            "studytime_level": int(raw_summary['studytime'])
        },
        "recommended_interventions": interventions
    }


@app.post("/explain", tags=["Explainability"])
def explain_prediction(student: StudentInput, top_k: int = Query(default=5, ge=1, le=10)):
    if ml_state.model is None or ml_state.explainer is None:
        raise HTTPException(status_code=500, detail="Model backend not initialized.")

    raw_dict = student.model_dump()
    
    if student.education_level == "college" and student.semester_marks and len(student.semester_marks) > 0:
        sems = student.semester_marks
        g1_mark = float(np.mean(sems[:-1])) if len(sems) > 1 else float(sems[0])
        g2_mark = float(sems[-1])
    else:
        g1_mark = (student.first_term_mark + student.mid_term_mark) / 2.0 if student.first_term_mark and student.mid_term_mark else 60.0
        g2_mark = student.last_term_mark if student.last_term_mark is not None else 50.0

    raw_dict['G1'] = (g1_mark / 100.0) * 20.0
    raw_dict['G2'] = (g2_mark / 100.0) * 20.0

    df_raw = pd.DataFrame([raw_dict])
    X_processed = preprocess_raw_df(df_raw)
    prob = float(ml_state.model.predict_proba(X_processed)[0, 1])
    is_high_risk = prob >= ml_state.best_threshold

    shap_vals = ml_state.explainer(X_processed).values[0]

    max_abs = max(ml_state.max_absences, 1)
    df_raw['attendance_percentage'] = np.round(100 * (1 - (df_raw['absences'] / max_abs)), 1)
    df_raw['midterm_marks'] = g1_mark
    df_raw['term2_marks'] = g2_mark
    df_raw['average_marks'] = (g1_mark + g2_mark) / 2.0
    df_raw['grade_momentum'] = g2_mark - g1_mark

    student_raw = df_raw.iloc[0].to_dict()
    impacts = sorted(zip(ml_state.feature_names, shap_vals), key=lambda item: abs(item[1]), reverse=True)

    explanations = []
    for feat_name, shap_val in impacts[:top_k]:
        raw_val = X_processed[feat_name].values[0]
        direction = "INCREASED RISK" if shap_val > 0 else "DECREASED RISK"
        text = translate_feature_to_natural_text(feat_name, raw_val, student_raw)

        explanations.append({
            "feature_name": feat_name,
            "shap_impact": round(float(shap_val), 4),
            "risk_direction": direction,
            "explanation": text
        })

    return {
        "dropout_probability": round(prob, 4),
        "status_label": "HIGH DROPOUT RISK ⚠️" if is_high_risk else "LOW RISK / RETAINED ✅",
        "top_contributing_factors": explanations
    }


# ==========================================
# DATABASE HISTORY & DELETION ENDPOINTS
# ==========================================
@app.get("/history", tags=["Database History"])
def get_evaluation_history(search: Optional[str] = None, db: Session = Depends(get_db)):
    query = db.query(EvaluationRecord)
    if search:
        query = query.filter(EvaluationRecord.student_id.ilike(f"%{search}%"))
    records = query.order_by(EvaluationRecord.timestamp.desc()).limit(50).all()
    
    return [
        {
            "id": r.id,
            "student_id": r.student_id,
            "education_level": r.education_level,
            "dropout_probability": r.dropout_probability,
            "is_high_risk": bool(r.is_high_risk),
            "baseline_score": r.baseline_score,
            "recent_score": r.recent_score,
            "attendance_pct": r.attendance_pct,
            "failures": r.failures,
            "timestamp": r.timestamp.strftime("%Y-%m-%d %H:%M:%S")
        }
        for r in records
    ]


@app.delete("/history/{record_id}", tags=["Database History"])
def delete_single_record(record_id: int, db: Session = Depends(get_db)):
    """Deletes an individual evaluation record from SQLite by ID."""
    record = db.query(EvaluationRecord).filter(EvaluationRecord.id == record_id).first()
    if not record:
        raise HTTPException(status_code=404, detail="Evaluation record not found.")
    
    db.delete(record)
    db.commit()
    return {"status": "success", "message": f"Record {record_id} deleted successfully."}


@app.delete("/history-clear-all", tags=["Database History"])
def clear_all_history(db: Session = Depends(get_db)):
    """Clears all evaluation records from the SQLite database."""
    try:
        deleted_count = db.query(EvaluationRecord).delete()
        db.commit()
        return {"status": "success", "message": f"All {deleted_count} evaluation records cleared successfully."}
    except Exception as e:
        db.rollback()
        raise HTTPException(status_code=500, detail=f"Failed to clear database: {str(e)}")


@app.post("/download-pdf", tags=["Reports"])
def generate_pdf_report(student: StudentInput):
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=letter, rightMargin=36, leftMargin=36, topMargin=36, bottomMargin=36)
    
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle('TitleStyle', parent=styles['Heading1'], fontSize=18, textColor=colors.HexColor('#0F172A'), spaceAfter=12)
    heading_style = ParagraphStyle('HeadingStyle', parent=styles['Heading2'], fontSize=12, textColor=colors.HexColor('#0284C7'), spaceBefore=10, spaceAfter=6)
    body_style = ParagraphStyle('BodyStyle', parent=styles['Normal'], fontSize=9, textColor=colors.HexColor('#334155'), leading=12)

    elements = []
    elements.append(Paragraph("🎓 Student Dropout Diagnostic Official Report", title_style))
    elements.append(Paragraph(f"<b>Student ID:</b> {student.student_id} | <b>Date:</b> {datetime.now().strftime('%B %d, %Y')}", body_style))
    elements.append(Spacer(1, 10))

    res_pred = predict_dropout_risk(student, db=SessionLocal())
    prob = res_pred["dropout_probability"]
    is_risk = res_pred["is_high_risk"]

    status_str = f"HIGH DROPOUT RISK ({prob*100:.1f}%)" if is_risk else f"LOW RISK / RETAINED ({prob*100:.1f}%)"
    status_color = colors.HexColor('#EF4444') if is_risk else colors.HexColor('#10B981')

    data = [
        ["Metric", "Value"],
        ["Assessment Status", status_str],
        ["Classification Threshold", f"{res_pred['risk_threshold']*100:.1f}%"],
        ["Baseline Academic Score", f"{res_pred['key_metrics_summary']['midterm_marks']}%"],
        ["Recent Assessment Score", f"{res_pred['key_metrics_summary']['term2_marks']}%"],
        ["Class Attendance Percentage", f"{res_pred['key_metrics_summary']['attendance_percentage']}%"],
        ["Active Subject Backlogs", str(res_pred['key_metrics_summary']['failures'])]
    ]
    t = Table(data, colWidths=[200, 300])
    t.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#0284C7')),
        ('TEXTCOLOR', (0,0), (-1,0), colors.white),
        ('FONTNAME', (0,0), (-1,0), 'Helvetica-Bold'),
        ('BOTTOMPADDING', (0,0), (-1,-1), 6),
        ('BACKGROUND', (1,1), (1,1), status_color),
        ('TEXTCOLOR', (1,1), (1,1), colors.white),
        ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor('#CBD5E1'))
    ]))
    elements.append(t)
    elements.append(Spacer(1, 15))

    elements.append(Paragraph("Recommended Intervention Checklist:", heading_style))
    for act in res_pred["recommended_interventions"]:
        elements.append(Paragraph(f"• {act}", body_style))
        elements.append(Spacer(1, 4))

    doc.build(elements)
    buffer.seek(0)
    
    return Response(content=buffer.getvalue(), media_type="application/pdf", headers={"Content-Disposition": f"attachment; filename={student.student_id}_Diagnostic_Report.pdf"})


# ==========================================
# REALTIME CONVERSATIONAL AI COUNSELOR AGENT
# ==========================================
@app.post("/counselor-chat", tags=["AI Agent"])
def counselor_chat_assistant(req: ChatRequest):
    q = req.user_query.lower().strip()

    s_id = req.student_id or "STU-2026"
    att = req.attendance_pct or 80.0
    absences = req.absences or 0
    failures = req.failures or 0
    risk_pct = (req.risk_probability * 100.0) if req.risk_probability <= 1.0 else req.risk_probability
    study_hrs = req.study_hours or 2.0
    
    if req.education_level == "college" and req.semester_marks and len(req.semester_marks) > 0:
        latest_mark = req.semester_marks[-1]
        earlier_avg = float(np.mean(req.semester_marks[:-1])) if len(req.semester_marks) > 1 else latest_mark
        drop_val = earlier_avg - latest_mark
    else:
        latest_mark = req.last_term_mark or 0.0
        earlier_avg = (req.first_term_mark + req.mid_term_mark) / 2.0 if req.first_term_mark and req.mid_term_mark else 75.0
        drop_val = earlier_avg - latest_mark

    if any(k in q for k in ["improve", "better marks", "study strategy", "increase grade", "boost score", "how to study", "guidance"]):
        response = (
            f"To help Student #{s_id} improve their marks from the recent **{latest_mark:.1f}%**, here is a targeted, step-by-step recovery plan:\n\n"
            f"1. **Address the Academic Drop ({drop_val:.1f}% Dip):** Their scores dropped from an earlier baseline of {earlier_avg:.1f}% down to {latest_mark:.1f}%. "
            f"Focus first on identifying specific high-difficulty subjects from this recent assessment rather than re-studying everything.\n\n"
            f"2. **Increase Weekly Study Commitment:** They are currently studying only **{study_hrs:.1f} hours/week**. "
            f"For a student with a {risk_pct:.1f}% risk profile, gradually scaling this up to **5 to 8 hours per week** (using 25-minute Pomodoro focus blocks) will make a massive difference.\n\n"
            f"3. **Prioritize Backlog Clearance:** With **{failures} active backlog(s)**, set aside 2 hours every weekend specifically for clearing past arrear subjects so current term work doesn't get overwhelmed.\n\n"
            f"4. **Attendance Stabilizer:** Since attendance is currently at **{att:.1f}% ({absences} missed classes)**, ensure they don't miss any more lectures—active classroom listening reduces exam preparation effort by half."
        )

    elif any(k in q for k in ["weakest", "lowest", "worst", "drop", "dip", "fall"]):
        if req.education_level == "college" and req.semester_marks:
            lowest_sem_idx = int(np.argmin(req.semester_marks) + 1)
            lowest_val = req.semester_marks[lowest_sem_idx - 1]
            response = (
                f"Looking closely at Student #{s_id}'s history, their biggest academic dip occurred in **Semester {lowest_sem_idx}**, where their score dropped to **{lowest_val:.1f}%**.\n\n"
                f"Overall, their grades have shown a negative momentum trend ({earlier_avg:.1f}% baseline ➔ {latest_mark:.1f}% recent). Re-establishing stability in core subjects from Semester {lowest_sem_idx} is key to reversing their {risk_pct:.1f}% dropout risk."
            )
        else:
            response = (
                f"For Student #{s_id}, the lowest assessment was the **Last Term exam at {latest_mark:.1f}%**, falling sharp from their earlier average of **{earlier_avg:.1f}%**.\n\n"
                f"This {drop_val:.1f}% grade drop, combined with {absences} missed classes, is the primary driver behind their {risk_pct:.1f}% risk flag."
            )

    elif any(k in q for k in ["parent", "mother", "father", "family", "home"]):
        response = (
            f"When speaking with the parents of Student #{s_id} (Mother: {req.mjob}, Father: {req.fjob}), frame the conversation around **support rather than blame**:\n\n"
            f"• **Acknowledge Potential:** Point out that the student previously achieved **{earlier_avg:.1f}%**, proving they have the capability.\n"
            f"• **Highlight Key Friction:** Explain that the recent drop to {latest_mark:.1f}% and attendance of {att:.1f}% put them at risk, but it's completely reversible.\n"
            f"• **Actionable Home Support:** Ask the parents to help monitor a dedicated 1-hour quiet study window at home each evening and ensure regular class attendance."
        )

    elif any(k in q for k in ["attendance", "missed", "absent", "bunk"]):
        status_msg = "critical and below the mandatory 75% threshold." if att < 75 else "currently acceptable, but should not drop any further."
        response = (
            f"Student #{s_id} has missed **{absences} classes**, putting their attendance rate at **{att:.1f}%**, which is {status_msg}\n\n"
            f"Missing classes directly correlates with their recent score drop to {latest_mark:.1f}%. "
            f"I recommend setting a 2-week 'Zero Missed Classes' goal to get them back on track."
        )

    elif any(k in q for k in ["meeting", "script", "talk", "approach", "counsel"]):
        response = (
            f"Here is a recommended conversation script for your counseling session with Student #{s_id}:\n\n"
            f"🗣️ **Opening:** *'Hi! I called you in today because I know you're capable of scoring {earlier_avg:.1f}%, but I noticed your last assessment came in at {latest_mark:.1f}%. How are you feeling about your classes right now?'*\n\n"
            f"🔍 **Exploring Root Causes:** Ask if the drop is due to subject difficulty, health, or personal reasons. Mention their {absences} missed classes gently.\n\n"
            f"🎯 **Agreement:** Conclude by agreeing on two concrete commitments: (1) Attending peer tutoring for their {failures} backlog(s), and (2) Committing to {study_hrs + 2:.1f} study hours weekly."
        )

    else:
        response = (
            f"Hello! Here is my analysis for **Student #{s_id}**:\n\n"
            f"They are currently evaluated at **{risk_pct:.1f}% Dropout Risk** ({'HIGH RISK ⚠️' if req.is_high_risk else 'LOW RISK ✅'}). "
            f"Their recent assessment score stands at **{latest_mark:.1f}%** (down from {earlier_avg:.1f}%), with an attendance rate of **{att:.1f}%** ({absences} missed classes) and **{failures} active backlog(s)**.\n\n"
            f"Feel free to ask me anything specific, such as *'How to improve their marks?'*, *'How to talk to their parents?'*, or *'Which term was their lowest?'*!"
        )

    return {"reply": response}


@app.post("/batch-predict", tags=["Batch Analytics"])
async def batch_predict_csv(file: UploadFile = File(...)):
    if not file.filename.endswith('.csv'):
        raise HTTPException(status_code=400, detail="Invalid file format.")

    contents = await file.read()
    try:
        try:
            df = pd.read_csv(io.BytesIO(contents), sep=';')
            if 'G1' not in df.columns and 'midterm_marks' not in df.columns:
                df = pd.read_csv(io.BytesIO(contents), sep=',')
        except Exception:
            df = pd.read_csv(io.BytesIO(contents), sep=',')
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Error parsing CSV: {str(e)}")

    X_processed = preprocess_raw_df(df)
    probs = ml_state.model.predict_proba(X_processed)[:, 1]

    flagged = []
    high_risk_count = 0
    max_abs = max(ml_state.max_absences, 1)
    df_raw = df.copy()

    if 'absences' in df_raw.columns:
        df_raw['attendance_percentage'] = np.round(100 * (1 - (df_raw['absences'] / max_abs)), 1)
    if 'G1' in df_raw.columns and 'G2' in df_raw.columns:
        df_raw['midterm_marks'] = (df_raw['G1'] / 20.0) * 100
        df_raw['term2_marks'] = (df_raw['G2'] / 20.0) * 100
        df_raw['average_marks'] = (df_raw['midterm_marks'] + df_raw['term2_marks']) / 2.0
        df_raw['grade_momentum'] = df_raw['term2_marks'] - df_raw['midterm_marks']

    shap_matrix = ml_state.explainer(X_processed).values

    for i in range(len(df)):
        prob = float(probs[i])
        is_risk = prob >= ml_state.best_threshold
        if is_risk:
            high_risk_count += 1
            student_shap = shap_matrix[i]
            impacts = sorted(zip(ml_state.feature_names, student_shap), key=lambda item: abs(item[1]), reverse=True)
            student_raw = df_raw.iloc[i].to_dict()

            top_drivers = [
                translate_feature_to_natural_text(feat, X_processed.iloc[i][feat], student_raw)
                for feat, _ in impacts[:3]
            ]

            flagged.append({
                "student_index": i,
                "dropout_probability": round(prob, 4),
                "is_high_risk": is_risk,
                "status_label": "HIGH DROPOUT RISK ⚠️" if is_risk else "LOW RISK / RETAINED ✅",
                "key_drivers": top_drivers
            })

    return {
        "total_students_processed": len(df),
        "high_risk_count": high_risk_count,
        "high_risk_percentage": round((high_risk_count / len(df)) * 100, 2),
        "flagged_students": sorted(flagged, key=lambda x: x["dropout_probability"], reverse=True)
    }
