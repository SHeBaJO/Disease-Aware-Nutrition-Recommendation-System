import sqlite3
import os

DB_NAME = "patient_nutrition.db"

def get_connection():
    """Returns a connection to the SQLite database."""
    return sqlite3.connect(DB_NAME)

def init_db():
    """Initializes the database schema if tables do not exist."""
    conn = get_connection()
    cursor = conn.cursor()
    
    # Create patients table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS patients (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            age INTEGER NOT NULL,
            gender TEXT NOT NULL,
            height REAL NOT NULL, -- in cm
            weight REAL NOT NULL, -- in kg
            systolic_bp INTEGER NOT NULL,
            diastolic_bp INTEGER NOT NULL,
            glucose INTEGER NOT NULL,
            allergies TEXT,
            dietary_preference TEXT NOT NULL,
            activity_level TEXT NOT NULL,
            bmi REAL NOT NULL,
            bmi_category TEXT NOT NULL,
            tdee REAL NOT NULL,
            diabetes_risk REAL,
            heart_disease_risk REAL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)
    
    # Create meal_plans table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS meal_plans (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            patient_id INTEGER NOT NULL,
            meal_plan_text TEXT NOT NULL,
            calories REAL,
            carbs_g REAL,
            protein_g REAL,
            fat_g REAL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (patient_id) REFERENCES patients(id) ON DELETE CASCADE
        )
    """)
    
    conn.commit()
    conn.close()

def save_patient(patient_data):
    """
    Saves a patient record and returns the patient ID.
    patient_data is a dict containing all patient fields.
    """
    conn = get_connection()
    cursor = conn.cursor()
    
    query = """
        INSERT INTO patients (
            name, age, gender, height, weight, systolic_bp, diastolic_bp, 
            glucose, allergies, dietary_preference, activity_level, 
            bmi, bmi_category, tdee, diabetes_risk, heart_disease_risk
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """
    
    cursor.execute(query, (
        patient_data['name'],
        patient_data['age'],
        patient_data['gender'],
        patient_data['height'],
        patient_data['weight'],
        patient_data['systolic_bp'],
        patient_data['diastolic_bp'],
        patient_data['glucose'],
        patient_data['allergies'],
        patient_data['dietary_preference'],
        patient_data['activity_level'],
        patient_data['bmi'],
        patient_data['bmi_category'],
        patient_data['tdee'],
        patient_data.get('diabetes_risk'),
        patient_data.get('heart_disease_risk')
    ))
    
    patient_id = cursor.lastrowid
    conn.commit()
    conn.close()
    return patient_id

def save_meal_plan(patient_id, plan_text, calories=None, carbs=None, protein=None, fat=None):
    """Saves a generated meal plan associated with a patient."""
    conn = get_connection()
    cursor = conn.cursor()
    
    query = """
        INSERT INTO meal_plans (patient_id, meal_plan_text, calories, carbs_g, protein_g, fat_g)
        VALUES (?, ?, ?, ?, ?, ?)
    """
    cursor.execute(query, (patient_id, plan_text, calories, carbs, protein, fat))
    conn.commit()
    conn.close()

def get_all_patients():
    """Returns all patient records, sorted by the latest created."""
    conn = get_connection()
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM patients ORDER BY created_at DESC")
    rows = [dict(row) for row in cursor.fetchall()]
    conn.close()
    return rows

def get_patient_by_id(patient_id):
    """Retrieves a single patient record by ID."""
    conn = get_connection()
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM patients WHERE id = ?", (patient_id,))
    row = cursor.fetchone()
    conn.close()
    return dict(row) if row else None

def get_meal_plans_by_patient(patient_id):
    """Retrieves all meal plans for a specific patient."""
    conn = get_connection()
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM meal_plans WHERE patient_id = ? ORDER BY created_at DESC", (patient_id,))
    rows = [dict(row) for row in cursor.fetchall()]
    conn.close()
    return rows

# Initialize database on import
init_db()
