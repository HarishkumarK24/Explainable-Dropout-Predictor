import os
import numpy as np
import pandas as pd
import xgboost as xgb
import matplotlib.pyplot as plt
import shap

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report, 
    roc_auc_score, 
    f1_score, 
    accuracy_score,
    precision_recall_curve
)

# Set seed for reproducibility
np.random.seed(42)

# ==========================================
# STEP 1: Load Local Dataset
# ==========================================
csv_file = "student-mat.csv"

if not os.path.exists(csv_file):
    raise FileNotFoundError(
        f"'{csv_file}' was not found in your workspace! "
        "Please ensure student-mat.csv is present in this directory."
    )

try:
    df = pd.read_csv(csv_file, sep=';')
    if 'G3' not in df.columns:
        df = pd.read_csv(csv_file, sep=',')
except Exception:
    df = pd.read_csv(csv_file, sep=',')

print(f"[+] Loaded dataset: {df.shape[0]} student records across {df.shape[1]} original features.")

# ==========================================
# STEP 2: Drop Excluded Features (romantic, Dalc, Walc)
# ==========================================
features_to_remove = ['romantic', 'Dalc', 'Walc']
df = df.drop(columns=[col for col in features_to_remove if col in df.columns], errors='ignore')
print(f" -> Removed specified features: {features_to_remove}")

# ==========================================
# STEP 3: Feature Engineering
# ==========================================
# 1. Attendance percentage derived from absences
max_absences = max(df['absences'].max(), 1)
df['attendance_percentage'] = np.round(100 * (1 - (df['absences'] / max_absences)), 1)

# 2. Scaled Marks (0 - 100%) for G1 (Midterm) and G2 (Term 2)
df['midterm_marks'] = (df['G1'] / 20.0) * 100
df['term2_marks'] = (df['G2'] / 20.0) * 100

# 3. Domain Interaction Features
df['grade_momentum'] = df['term2_marks'] - df['midterm_marks']  # Grade trajectory
df['average_marks'] = (df['midterm_marks'] + df['term2_marks']) / 2.0
df['academic_risk_index'] = (100 - df['average_marks']) * (100 - df['attendance_percentage']) / 100
df['failure_risk_mult'] = df['failures'] * (df['academic_risk_index'] + 1)

# 4. Target Variable: Dropout Risk (G3 < 10 out of 20 indicates failing grade)
df['dropout_risk'] = (df['G3'] < 10).astype(int)

# Preserve raw unencoded dataframe for human-readable diagnostic report
df_raw_display = df.copy()

# Drop raw target (G3) & target-leakage component columns
df_model = df.drop(columns=['G3', 'G1', 'G2', 'absences'])

# One-Hot Encode categorical features
categorical_cols = df_model.select_dtypes(include=['object']).columns
if len(categorical_cols) > 0:
    df_encoded = pd.get_dummies(df_model, columns=categorical_cols, drop_first=True)
else:
    df_encoded = df_model

X = df_encoded.drop(columns=['dropout_risk'])
y = df_encoded['dropout_risk']

print(f"[+] Processed feature matrix: {X.shape[1]} features.")

# ==========================================
# STEP 4: Train / Test Split
# ==========================================
X_train, X_test, y_train, y_test, raw_train, raw_test = train_test_split(
    X, y, df_raw_display, test_size=0.2, random_state=42, stratify=y
)

# ==========================================
# STEP 5: Train XGBoost Model
# ==========================================
pos_count = sum(y_train)
neg_count = len(y_train) - pos_count
scale_pos_weight = (neg_count / pos_count) if pos_count > 0 else 1.0

model = xgb.XGBClassifier(
    n_estimators=150,
    max_depth=4,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    scale_pos_weight=scale_pos_weight,
    eval_metric='logloss',
    random_state=42
)

model.fit(X_train, y_train)

# ==========================================
# STEP 6: Threshold Optimization & Evaluation
# ==========================================
y_proba_train = model.predict_proba(X_train)[:, 1]
y_proba_test = model.predict_proba(X_test)[:, 1]

precisions, recalls, thresholds = precision_recall_curve(y_train, y_proba_train)
f1_scores = 2 * (precisions * recalls) / (precisions + recalls + 1e-10)
best_threshold = thresholds[np.argmax(f1_scores)] if len(thresholds) > 0 else 0.5

y_pred = (y_proba_test >= best_threshold).astype(int)

acc = accuracy_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred, zero_division=0)
auc = roc_auc_score(y_test, y_proba_test) if len(np.unique(y_test)) > 1 else 0.5

print("="*70)
print("             OPTIMIZED MODEL EVALUATION METRICS             ")
print("="*70)
print(f"Accuracy : {acc * 100:.2f}%")
print(f"F1-Score : {f1:.4f}")
print(f"ROC-AUC  : {auc:.4f}\n")
print("Classification Report:\n", classification_report(y_test, y_pred, zero_division=0))

# ==========================================
# STEP 7: SHAP Explainability Plots
# ==========================================
print("\n[+] Computing SHAP Values...")
explainer = shap.TreeExplainer(model)
shap_values = explainer(X_test)

# 1. Global Summary Plot
plt.figure(figsize=(10, 6))
shap.summary_plot(shap_values, X_test, show=False)
plt.title("Global Feature Importance (XGBoost)", fontsize=13)
plt.tight_layout()
plt.savefig("shap_global_summary.png", dpi=300)
plt.close()
print(" -> Saved 'shap_global_summary.png'")

# 2. Local Waterfall Plot
high_risk_indices = np.where(y_proba_test >= best_threshold)[0]
student_idx = high_risk_indices[0] if len(high_risk_indices) > 0 else 0

plt.figure(figsize=(10, 6))
shap.plots.waterfall(shap_values[student_idx], show=False)
plt.title(f"Individual Student Factor Breakdown (Student #{student_idx})", fontsize=12)
plt.tight_layout()
plt.savefig("shap_student_waterfall.png", dpi=300)
plt.close()
print(" -> Saved 'shap_student_waterfall.png'")

# ==========================================
# STEP 8: Natural Language Diagnostic Explainer Engine
# ==========================================
def translate_feature(feat_name, val, student_raw):
    """Translates technical feature names & one-hot values into natural English."""
    
    # Marks & Academic Metrics
    if feat_name == 'midterm_marks':
        return f"Midterm Exam Score: Scored {student_raw['midterm_marks']:.1f}% on the first term exam."
    elif feat_name == 'term2_marks':
        return f"Second Term Score: Scored {student_raw['term2_marks']:.1f}% on the second term exam."
    elif feat_name == 'average_marks':
        return f"Overall Academic Average: Combined exam average across terms is {student_raw['average_marks']:.1f}%."
    elif feat_name == 'grade_momentum':
        momentum = student_raw['grade_momentum']
        if momentum < 0:
            return f"Declining Grade Trend: Marks dropped by {abs(momentum):.1f}% between terms."
        return f"Positive Grade Trend: Marks improved by {momentum:.1f}% between terms."
    elif feat_name == 'academic_risk_index':
        return f"Compound Risk Score: High joint risk from low exam scores combined with low attendance."
    elif feat_name == 'failure_risk_mult':
        return f"Backlog Multiplier: Existing subject failures worsening the effect of low current scores."
        
    # Attendance, Backlogs, Study Time
    elif feat_name == 'attendance_percentage':
        return f"Class Attendance: Attendance rate is {student_raw['attendance_percentage']:.1f}%."
    elif feat_name == 'failures':
        return f"Past Subject Failures: Student has {int(student_raw['failures'])} recorded past subject failures/backlogs."
    elif feat_name == 'studytime':
        levels = {1: "<2 hours/week", 2: "2-5 hours/week", 3: "5-10 hours/week", 4: ">10 hours/week"}
        return f"Weekly Study Commitment: Dedicated study time is {levels.get(int(student_raw['studytime']), 'N/A')}."
        
    # School Selection Drivers
    elif 'reason_' in feat_name:
        reason_type = feat_name.split('reason_')[-1].lower()
        if val == 1 or val is True:
            reasons = {
                'home': "Chose school primarily because it is close to home.",
                'reputation': "Chose school due to its academic reputation.",
                'course': "Chose school specifically for its course curriculum.",
                'other': "Chose school for uncategorized personal reasons (not proximity, reputation, or course preference)."
            }
            return f"School Choice Driver: {reasons.get(reason_type, f'Chose school due to {reason_type}.')}"
        return f"School Choice Driver: Did not select school based on {reason_type}."

    # Engagement & Support Factors
    elif 'activities_' in feat_name:
        is_active = (val == 1 or val is True)
        status = "Participates in extracurricular activities/clubs." if is_active else "Does NOT participate in extracurricular activities or clubs."
        return f"Extracurricular Engagement: {status}"
        
    elif 'higher_' in feat_name:
        wants_higher = (val == 1 or val is True)
        status = "Plans to pursue higher education." if wants_higher else "Does NOT plan to pursue higher education."
        return f"Academic Aspiration: {status}"

    elif 'schoolsup_' in feat_name:
        has_sup = (val == 1 or val is True)
        status = "Receives extra educational support from school." if has_sup else "Does NOT receive extra school support."
        return f"Institutional Support: {status}"

    elif 'famsup_' in feat_name:
        has_sup = (val == 1 or val is True)
        status = "Receives educational support from family." if has_sup else "Lacks family educational support."
        return f"Family Support: {status}"

    elif 'paid_' in feat_name:
        takes_paid = (val == 1 or val is True)
        status = "Enrolled in extra paid tutoring classes." if takes_paid else "No extra paid tutoring classes."
        return f"Tutoring Status: {status}"

    elif 'internet_' in feat_name:
        has_net = (val == 1 or val is True)
        status = "Has home internet access." if has_net else "Lacks home internet access."
        return f"Tech Access: {status}"

    elif feat_name == 'age':
        return f"Student Age: Student is {int(val)} years old."
        
    # Default Fallback
    clean_name = feat_name.replace('_', ' ').replace('Yes', '').strip().title()
    return f"{clean_name}: Value is {val}."


def generate_natural_explanation(student_test_idx):
    student_x = X_test.iloc[[student_test_idx]]
    student_raw = raw_test.iloc[student_test_idx]
    
    prob = y_proba_test[student_test_idx]
    is_high_risk = prob >= best_threshold
    status_label = "HIGH DROPOUT RISK ⚠️" if is_high_risk else "LOW RISK / RETAINED ✅"
    
    sv = shap_values.values[student_test_idx]
    feat_names = X_test.columns
    
    impacts = sorted(zip(feat_names, sv), key=lambda item: abs(item[1]), reverse=True)
    
    print("\n" + "="*70)
    print(f"  INDIVIDUAL STUDENT DROPOUT DIAGNOSTIC REPORT (ID: #{student_test_idx})  ")
    print("="*70)
    print(f" • Predicted Status   : {status_label}")
    print(f" • Dropout Probability: {prob * 100:.1f}% (Risk Threshold: {best_threshold * 100:.1f}%)")
    print(f" • Key Student Metrics:")
    print(f"   - Midterm Exam Score : {student_raw['midterm_marks']:.1f}%")
    print(f"   - Term 2 Exam Score  : {student_raw['term2_marks']:.1f}%")
    print(f"   - Class Attendance   : {student_raw['attendance_percentage']:.1f}%")
    print(f"   - Active Failures    : {int(student_raw['failures'])}")
    print("-" * 70)
    print(" 🔍 KEY DRIVERS INFLUENCING THIS PREDICTION:\n")
    
    count = 1
    for feat_name, shap_val in impacts[:5]:
        direction = "INCREASED RISK" if shap_val > 0 else "DECREASED RISK"
        raw_val = student_x[feat_name].values[0]
        
        explanation_text = translate_feature(feat_name, raw_val, student_raw)
        
        print(f" {count}. [{direction}] (SHAP Impact: {shap_val:+.3f})")
        print(f"    ↳ {explanation_text}\n")
        count += 1
        
    print("-" * 70)
    print(" 💡 RECOMMENDED EARLY INTERVENTION PLAN:")
    if is_high_risk:
        if student_raw['failures'] > 0 or student_raw['average_marks'] < 50:
            print("  • Academic Remediation: Assign peer tutor for subject retakes.")
        if student_raw['attendance_percentage'] < 75:
            print("  • Attendance Support: Schedule meeting with academic counselor regarding absences.")
        if student_raw['grade_momentum'] < 0:
            print("  • Trajectory Alert: Conduct mid-term check-in to reverse downward grade trend.")
    else:
        print("  • Student is currently on a stable trajectory. Regular academic monitoring advised.")
    print("="*70 + "\n")


# Generate diagnostic report for the top high-risk student in the test set
high_risk_indices = np.where(y_proba_test >= best_threshold)[0]
student_to_explain = high_risk_indices[0] if len(high_risk_indices) > 0 else 0
generate_natural_explanation(student_to_explain)