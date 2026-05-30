import os
import pickle
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score

# Define model file paths
DIABETES_MODEL_PATH = "diabetes_model.pkl"
HEART_MODEL_PATH = "heart_model.pkl"

def generate_synthetic_data(num_samples=2000):
    """
    Generates realistic clinical datasets for Diabetes and Heart Disease prediction
    to train models.
    """
    np.random.seed(42)
    
    # 1. Generate features common to both models
    age = np.random.randint(18, 85, size=num_samples)
    gender_raw = np.random.choice(['Male', 'Female', 'Other'], size=num_samples, p=[0.48, 0.48, 0.04])
    gender_val = np.array([1.0 if g == 'Male' else (0.0 if g == 'Female' else 0.5) for g in gender_raw])
    
    # BMI: Normal distribution centered around 27 with standard dev of 6, bounded
    bmi = np.random.normal(27, 6, size=num_samples)
    bmi = np.clip(bmi, 15.0, 48.0)
    
    # Glucose: centered around 100 for healthy, but some high values for diabetics
    glucose = np.random.normal(105, 30, size=num_samples)
    # inject some diabetic glucose levels correlated with high BMI and age
    diabetic_boost = (bmi > 30).astype(int) * np.random.normal(30, 15, size=num_samples) + \
                     (age > 50).astype(int) * np.random.normal(15, 10, size=num_samples)
    glucose += np.clip(diabetic_boost, 0, 150)
    glucose = np.clip(glucose, 65, 280)
    
    # Blood Pressure (Systolic & Diastolic)
    systolic_bp = np.random.normal(122, 15, size=num_samples)
    # Boost BP for older or higher BMI patients
    bp_boost = (age > 45).astype(int) * np.random.normal(8, 5, size=num_samples) + \
               (bmi > 28).astype(int) * np.random.normal(10, 6, size=num_samples)
    systolic_bp += np.clip(bp_boost, 0, 40)
    systolic_bp = np.clip(systolic_bp, 85, 190).astype(int)
    
    # Diastolic BP correlated with systolic
    diastolic_bp = (systolic_bp * 0.65) + np.random.normal(0, 5, size=num_samples)
    diastolic_bp = np.clip(diastolic_bp, 55, 115).astype(int)
    
    # Activity Level: Sedentary (1), Light (2), Moderate (3), Active (4), Very Active (5)
    activity_map = {'Sedentary': 1, 'Light': 2, 'Moderate': 3, 'Active': 4, 'Very Active': 5}
    activity_level_raw = np.random.choice(list(activity_map.keys()), size=num_samples, p=[0.25, 0.35, 0.25, 0.10, 0.05])
    activity_val = np.array([activity_map[a] for a in activity_level_raw])
    
    # --- DIABETES RISK GENERATION ---
    # Log odds of diabetes determined by glucose (main factor), BMI, age, and blood pressure
    diabetes_log_odds = -8.5 + (0.045 * glucose) + (0.09 * bmi) + (0.02 * age) + (0.005 * systolic_bp)
    diabetes_prob = 1 / (1 + np.exp(-diabetes_log_odds))
    # Add random noise
    diabetes_outcome = (np.random.rand(num_samples) < diabetes_prob).astype(int)
    
    # --- HEART DISEASE/HYPERTENSION RISK GENERATION ---
    # Log odds of heart disease determined by blood pressure (main factor), age, BMI, glucose, activity (inverse)
    heart_log_odds = -10.0 + (0.05 * systolic_bp) + (0.03 * diastolic_bp) + (0.04 * age) + \
                     (0.08 * bmi) + (0.008 * glucose) - (0.35 * activity_val) + (0.4 * gender_val)
    heart_prob = 1 / (1 + np.exp(-heart_log_odds))
    heart_outcome = (np.random.rand(num_samples) < heart_prob).astype(int)
    
    # Create DataFrames
    df_diabetes = pd.DataFrame({
        'Glucose': glucose,
        'BMI': bmi,
        'Age': age,
        'SystolicBP': systolic_bp,
        'Outcome': diabetes_outcome
    })
    
    df_heart = pd.DataFrame({
        'Age': age,
        'Gender': gender_val,
        'BMI': bmi,
        'SystolicBP': systolic_bp,
        'DiastolicBP': diastolic_bp,
        'Glucose': glucose,
        'ActivityLevel': activity_val,
        'Outcome': heart_outcome
    })
    
    return df_diabetes, df_heart

def train_and_save_models():
    """Trains the Random Forest classifiers and saves them to disk."""
    print("Generating synthetic clinical datasets...")
    df_diabetes, df_heart = generate_synthetic_data()
    
    # --- Train Diabetes Model ---
    X_d = df_diabetes[['Glucose', 'BMI', 'Age', 'SystolicBP']]
    y_d = df_diabetes['Outcome']
    X_train_d, X_test_d, y_train_d, y_test_d = train_test_split(X_d, y_d, test_size=0.2, random_state=42)
    
    diabetes_model = RandomForestClassifier(n_estimators=100, max_depth=6, random_state=42)
    diabetes_model.fit(X_train_d, y_train_d)
    
    y_pred_d = diabetes_model.predict(X_test_d)
    y_prob_d = diabetes_model.predict_proba(X_test_d)[:, 1]
    d_acc = accuracy_score(y_test_d, y_pred_d)
    d_auc = roc_auc_score(y_test_d, y_prob_d)
    print(f"Diabetes Model Trained. Accuracy: {d_acc:.4f}, AUC: {d_auc:.4f}")
    
    # Save model
    with open(DIABETES_MODEL_PATH, 'wb') as f:
        pickle.dump(diabetes_model, f)
    print(f"Saved Diabetes model to {DIABETES_MODEL_PATH}")
    
    # --- Train Heart Disease Model ---
    X_h = df_heart[['Age', 'Gender', 'BMI', 'SystolicBP', 'DiastolicBP', 'Glucose', 'ActivityLevel']]
    y_h = df_heart['Outcome']
    X_train_h, X_test_h, y_train_h, y_test_h = train_test_split(X_h, y_h, test_size=0.2, random_state=42)
    
    heart_model = RandomForestClassifier(n_estimators=100, max_depth=6, random_state=42)
    heart_model.fit(X_train_h, y_train_h)
    
    y_pred_h = heart_model.predict(X_test_h)
    y_prob_h = heart_model.predict_proba(X_test_h)[:, 1]
    h_acc = accuracy_score(y_test_h, y_pred_h)
    h_auc = roc_auc_score(y_test_h, y_prob_h)
    print(f"Heart Disease Model Trained. Accuracy: {h_acc:.4f}, AUC: {h_auc:.4f}")
    
    # Save model
    with open(HEART_MODEL_PATH, 'wb') as f:
        pickle.dump(heart_model, f)
    print(f"Saved Heart Disease model to {HEART_MODEL_PATH}")
    
    return {
        'diabetes': {'accuracy': d_acc, 'auc': d_auc},
        'heart': {'accuracy': h_acc, 'auc': h_auc}
    }

def load_models():
    """Loads models from disk. Trains them if they do not exist."""
    if not os.path.exists(DIABETES_MODEL_PATH) or not os.path.exists(HEART_MODEL_PATH):
        train_and_save_models()
        
    with open(DIABETES_MODEL_PATH, 'rb') as f:
        diabetes_model = pickle.load(f)
        
    with open(HEART_MODEL_PATH, 'rb') as f:
        heart_model = pickle.load(f)
        
    return diabetes_model, heart_model

def predict_risks(age, gender, height_cm, weight_kg, systolic_bp, diastolic_bp, glucose, activity_level):
    """
    Computes predicted risk percentage of Diabetes and Heart Disease.
    activity_level is one of: 'Sedentary', 'Light', 'Moderate', 'Active', 'Very Active'
    """
    # 1. Compute BMI
    height_m = height_cm / 100.0
    bmi = weight_kg / (height_m ** 2)
    
    # 2. Encode gender: Male=1, Female=0, Other=0.5
    gender_map = {'Male': 1.0, 'Female': 0.0, 'Other': 0.5}
    gender_val = gender_map.get(gender, 0.5)
    
    # 3. Encode Activity Level
    activity_map = {'Sedentary': 1, 'Light': 2, 'Moderate': 3, 'Active': 4, 'Very Active': 5}
    activity_val = activity_map.get(activity_level, 3)
    
    # 4. Load Models
    diabetes_model, heart_model = load_models()
    
    # 5. Diabetes inference
    # Features: Glucose, BMI, Age, SystolicBP
    diabetes_features = np.array([[glucose, bmi, age, systolic_bp]])
    diabetes_prob = diabetes_model.predict_proba(diabetes_features)[0][1]
    
    # 6. Heart Disease inference
    # Features: Age, Gender, BMI, SystolicBP, DiastolicBP, Glucose, ActivityLevel
    heart_features = np.array([[age, gender_val, bmi, systolic_bp, diastolic_bp, glucose, activity_val]])
    heart_prob = heart_model.predict_proba(heart_features)[0][1]
    
    return float(diabetes_prob), float(heart_prob)

if __name__ == "__main__":
    # If run directly, train and test models
    metrics = train_and_save_models()
    print("Training finished successfully with metrics:", metrics)
