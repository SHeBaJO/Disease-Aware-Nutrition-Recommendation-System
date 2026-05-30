# Disease-Aware Nutrition Recommendation System

A Streamlit-based patient nutrition and diet planning application that combines clinical intake data, machine learning risk prediction, calorie and macronutrient calculations, and AI-assisted meal plan generation.

The app helps create personalized nutrition guidance for patients based on BMI, blood pressure, fasting glucose, activity level, dietary preference, allergies, and predicted diabetes and cardiovascular risk.

## Features

- Patient intake form for demographics, vitals, allergies, activity level, and dietary preferences
- BMI calculation with clinical category classification
- Diabetes and heart disease risk prediction using Random Forest models
- Disease-aware calorie, BMR, TDEE, and macronutrient planning
- Health dashboard with interactive Plotly visualizations
- Personalized food recommendations and foods-to-avoid lists
- AI meal planner powered by Google Gemini when an API key is available
- Local fallback meal plan template when no Gemini API key is provided
- SQLite patient history and saved meal plan storage
- Custom Streamlit styling through `styles.css`

## Tech Stack

- Python
- Streamlit
- Pandas
- NumPy
- Scikit-learn
- Plotly
- SQLite
- Google Generative AI SDK
- python-dotenv

## Project Structure

```text
.
|-- app.py                 # Main Streamlit application
|-- database.py            # SQLite database setup and data access helpers
|-- gemini_service.py      # Gemini meal plan generation and fallback template
|-- ml_models.py           # Synthetic data generation, model training, and risk prediction
|-- nutrition_engine.py    # BMI, calorie, macro, and dietary guideline logic
|-- styles.css             # Custom UI styles
|-- requirements.txt       # Python dependencies
|-- diabetes_model.pkl     # Trained diabetes prediction model
`-- heart_model.pkl        # Trained heart disease prediction model
```

## Installation

1. Clone the repository:

```bash
git clone https://github.com/SHeBaJO/Disease-Aware-Nutrition-Recommendation-System.git
cd Disease-Aware-Nutrition-Recommendation-System
```

2. Create and activate a virtual environment:

```bash
python -m venv venv
venv\Scripts\activate
```

On macOS or Linux:

```bash
python3 -m venv venv
source venv/bin/activate
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

## Gemini API Setup

The app can run without a Gemini API key by using its local fallback meal plan template.

To enable Gemini-powered meal plan generation, set your API key in one of these ways:

Create a `.env` file:

```env
GEMINI_API_KEY=your_api_key_here
```

Or enter the key directly in the app sidebar when the application is running.

## Run the App

```bash
streamlit run app.py
```

Then open the local URL shown in the terminal, usually:

```text
http://localhost:8501
```

## How It Works

1. Enter patient demographics, vitals, activity level, dietary preference, and allergies.
2. The app calculates BMI, BMR, TDEE, target calories, and macronutrient split.
3. Trained Random Forest models estimate diabetes and heart disease risk.
4. The nutrition engine adjusts dietary recommendations using risk level, BMI category, allergies, and preferences.
5. Gemini generates a detailed 7-day meal plan when configured. Otherwise, a local template is shown.
6. Patient records and generated meal plans are saved locally in SQLite.

## Model Notes

The included machine learning models are trained on synthetic clinical-style data generated inside `ml_models.py`. They are useful for demonstration and educational workflows, but they should not be treated as clinically validated diagnostic tools.

If the model files are missing, the application can regenerate them by running:

```bash
python ml_models.py
```

## Data Storage

The app creates a local SQLite database named `patient_nutrition.db` to store patient records and meal plans. This database is ignored by Git so private local patient data is not pushed to the repository.

## Medical Disclaimer

This project is for educational and demonstration purposes only. It does not provide medical diagnosis, treatment, or professional dietary advice. Patients should consult qualified healthcare professionals before making medical, nutrition, or lifestyle changes.
