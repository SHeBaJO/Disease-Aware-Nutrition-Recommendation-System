import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import os
from datetime import datetime

# Import backend modules
import database as db
import ml_models as ml
import nutrition_engine as ne
import gemini_service as gs

# Set page configuration
st.set_page_config(
    page_title="Disease-Aware Patient Nutrition & Diet Planner",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Load Custom Stylesheet
def load_css():
    css_path = "styles.css"
    if os.path.exists(css_path):
        with open(css_path) as f:
            st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

load_css()

# Initialize session state variables
if 'current_patient_id' not in st.session_state:
    st.session_state['current_patient_id'] = None
if 'api_key' not in st.session_state:
    st.session_state['api_key'] = os.getenv("GEMINI_API_KEY", "")

# App Title banner
st.markdown("<h1 class='main-title'>🏥 Intelligent Disease-Aware Patient Nutrition System</h1>", unsafe_allow_html=True)

# ----------------- SIDEBAR NAV & CONFIG -----------------
st.sidebar.markdown("<h2 style='text-align: center; color: #10b981;'>Navigation</h2>", unsafe_allow_html=True)
page = st.sidebar.radio(
    "Select a view:",
    ["👤 Patient Intake", "📊 Health Dashboard", "🍽️ AI Meal Planner", "📜 Patient History & Trends"],
    index=0
)

st.sidebar.markdown("---")
st.sidebar.markdown("<h3 style='color: #3b82f6;'>API Configuration</h3>", unsafe_allow_html=True)

# Gemini API Key config
api_key_input = st.sidebar.text_input(
    "Google Gemini API Key",
    value=st.session_state['api_key'],
    type="password",
    help="Enter your Gemini API key. If left blank, the app will run in fallback template mode."
)
if api_key_input != st.session_state['api_key']:
    st.session_state['api_key'] = api_key_input
    # Also set in environment for convenience
    os.environ["GEMINI_API_KEY"] = api_key_input

# Show indicator if API key is loaded
if st.session_state['api_key']:
    st.sidebar.success("✓ Gemini API Key Loaded")
else:
    st.sidebar.warning("⚠ Using Local Mock Template Mode")

# Selected patient summary in sidebar
if st.session_state['current_patient_id']:
    try:
        p = db.get_patient_by_id(st.session_state['current_patient_id'])
        if p:
            st.sidebar.markdown("---")
            st.sidebar.markdown("<h3 style='color: #10b981;'>Active Patient</h3>", unsafe_allow_html=True)
            st.sidebar.markdown(f"**Name:** {p['name']}")
            st.sidebar.markdown(f"**Age/Gender:** {p['age']}y / {p['gender']}")
            st.sidebar.markdown(f"**BMI:** {p['bmi']:.1f} ({p['bmi_category']})")
    except Exception as e:
        pass

# ----------------- PAGE 1: PATIENT INTAKE -----------------
if page == "👤 Patient Intake":
    st.header("Patient Intake & Clinical Metrics Collection")
    st.write("Please fill in the patient's physiological metrics, clinical vitals, allergies, and dietary preferences.")
    
    with st.form("patient_intake_form"):
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### Demographics & Body Metrics")
            name = st.text_input("Patient Full Name", placeholder="e.g. John Doe", value="")
            age = st.number_input("Age", min_value=1, max_value=120, value=45, step=1)
            gender = st.selectbox("Biological Gender", ["Female", "Male", "Other"])
            height = st.number_input("Height (cm)", min_value=50.0, max_value=250.0, value=170.0, step=0.5)
            weight = st.number_input("Weight (kg)", min_value=10.0, max_value=300.0, value=75.0, step=0.5)
            
        with col2:
            st.markdown("### Clinical Vitals")
            systolic_bp = st.number_input("Systolic Blood Pressure (mmHg)", min_value=70, max_value=220, value=125, step=1, help="Top blood pressure number")
            diastolic_bp = st.number_input("Diastolic Blood Pressure (mmHg)", min_value=40, max_value=130, value=82, step=1, help="Bottom blood pressure number")
            glucose = st.number_input("Fasting Blood Glucose (mg/dL)", min_value=50, max_value=400, value=102, step=1, help="Fasting blood sugar level")
            
            st.markdown("### Preferences & Restrictions")
            activity_level = st.selectbox(
                "Physical Activity Level",
                ["Sedentary", "Light", "Moderate", "Active", "Very Active"],
                index=2,
                help="Sedentary: little to no exercise. Very Active: heavy daily training."
            )
            dietary_preference = st.selectbox(
                "Dietary Preference",
                ["Non-Vegetarian", "Vegetarian", "Vegan", "Pescatarian", "Keto"],
                index=0
            )
            allergies = st.multiselect(
                "Food Allergies / Intolerances",
                ["Gluten", "Dairy", "Peanuts", "Soy", "Shellfish", "Eggs"]
            )
            
        st.markdown("<br>", unsafe_allow_html=True)
        submit_btn = st.form_submit_button("Analyze Vitals & Save Patient")
        
        if submit_btn:
            if not name.strip():
                st.error("Please enter a valid Patient Name.")
            else:
                with st.spinner("Calculating metrics & running ML disease prediction..."):
                    # 1. Calculate BMI
                    bmi, bmi_category = ne.calculate_bmi(weight, height)
                    
                    # 2. Run ML models for risk predictions
                    diabetes_risk, heart_risk = ml.predict_risks(
                        age=age,
                        gender=gender,
                        height_cm=height,
                        weight_kg=weight,
                        systolic_bp=systolic_bp,
                        diastolic_bp=diastolic_bp,
                        glucose=glucose,
                        activity_level=activity_level
                    )
                    
                    # 3. Calculate Calories
                    cal_info = ne.calculate_calories_and_macros(
                        weight, height, age, gender, activity_level, bmi_category, diabetes_risk, heart_risk
                    )
                    
                    # 4. Save to Database
                    patient_data = {
                        'name': name,
                        'age': age,
                        'gender': gender,
                        'height': height,
                        'weight': weight,
                        'systolic_bp': systolic_bp,
                        'diastolic_bp': diastolic_bp,
                        'glucose': glucose,
                        'allergies': ", ".join(allergies) if allergies else "None",
                        'dietary_preference': dietary_preference,
                        'activity_level': activity_level,
                        'bmi': bmi,
                        'bmi_category': bmi_category,
                        'tdee': cal_info['tdee'],
                        'diabetes_risk': diabetes_risk,
                        'heart_disease_risk': heart_risk
                    }
                    
                    try:
                        patient_id = db.save_patient(patient_data)
                        st.session_state['current_patient_id'] = patient_id
                        st.success(f"✓ Health profile saved for **{name}** (Patient ID: {patient_id})!")
                        st.info("👈 Navigate to the **Health Dashboard** tab in the sidebar to review the full risk analysis and caloric profiles.")
                    except Exception as err:
                        st.error(f"Error saving to database: {err}")

# ----------------- PAGE 2: HEALTH DASHBOARD -----------------
elif page == "📊 Health Dashboard":
    patient_id = st.session_state['current_patient_id']
    if not patient_id:
        st.warning("⚠ No patient selected. Please complete the 'Patient Intake' form or load a patient from 'Patient History' first.")
    else:
        # Load active patient
        p = db.get_patient_by_id(patient_id)
        
        st.header(f"Health Assessment: {p['name']}")
        st.markdown(f"**Intake Date:** {p['created_at']}")
        
        # Calculate daily caloric needs to display
        cal_info = ne.calculate_calories_and_macros(
            weight_kg=p['weight'],
            height_cm=p['height'],
            age=p['age'],
            gender=p['gender'],
            activity_level=p['activity_level'],
            bmi_category=p['bmi_category'],
            diabetes_risk=p['diabetes_risk'],
            heart_risk=p['heart_disease_risk']
        )
        
        # Row 1: Physiological KPI Metrics
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">Weight & Height</div>
                <div class="metric-value">{p['weight']} kg</div>
                <div class="metric-desc">Height: {p['height']} cm</div>
            </div>
            """, unsafe_allow_html=True)
        with col2:
            # BP formatting
            bp_systolic = p['systolic_bp']
            bp_diastolic = p['diastolic_bp']
            bp_status = "Normal"
            bp_color = "#34d399"
            if bp_systolic >= 140 or bp_diastolic >= 90:
                bp_status = "Hypertension Stage 2"
                bp_color = "#f87171"
            elif 130 <= bp_systolic < 140 or 80 <= bp_diastolic < 90:
                bp_status = "Hypertension Stage 1"
                bp_color = "#fbbf24"
            elif 120 <= bp_systolic < 130 and bp_diastolic < 80:
                bp_status = "Elevated"
                bp_color = "#fbbf24"
                
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">Blood Pressure</div>
                <div class="metric-value" style="color: {bp_color};">{bp_systolic}/{bp_diastolic}</div>
                <div class="metric-desc">Status: {bp_status}</div>
            </div>
            """, unsafe_allow_html=True)
        with col3:
            glucose = p['glucose']
            g_status = "Normal"
            g_color = "#34d399"
            if glucose >= 126:
                g_status = "Diabetic"
                g_color = "#f87171"
            elif 100 <= glucose < 126:
                g_status = "Prediabetic"
                g_color = "#fbbf24"
                
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">Fasting Glucose</div>
                <div class="metric-value" style="color: {g_color};">{glucose} mg/dL</div>
                <div class="metric-desc">Status: {g_status}</div>
            </div>
            """, unsafe_allow_html=True)
        with col4:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">Physical Activity</div>
                <div class="metric-value" style="font-size: 1.5rem; padding-top: 10px;">{p['activity_level']}</div>
                <div class="metric-desc">TDEE: {p['tdee']:.0f} kcal</div>
            </div>
            """, unsafe_allow_html=True)
            
        # Row 2: BMI Gauge Chart
        st.markdown("---")
        col_bmi, col_risks = st.columns([1, 1])
        
        with col_bmi:
            st.subheader("Body Mass Index (BMI) Dial")
            bmi_val = p['bmi']
            bmi_cat = p['bmi_category']
            
            fig_bmi = go.Figure(go.Indicator(
                mode="gauge+number",
                value=bmi_val,
                title={'text': f"Category: {bmi_cat}", 'font': {'size': 18, 'color': '#94a3b8'}},
                gauge={
                    'axis': {'range': [10, 45], 'tickwidth': 1, 'tickcolor': "#94a3b8"},
                    'bar': {'color': "#ffffff"},
                    'bgcolor': "#0f172a",
                    'borderwidth': 2,
                    'bordercolor': "#334155",
                    'steps': [
                        {'range': [10, 18.5], 'color': '#3b82f6'}, # Underweight
                        {'range': [18.5, 25.0], 'color': '#10b981'}, # Normal
                        {'range': [25.0, 30.0], 'color': '#fbbf24'}, # Overweight
                        {'range': [30.0, 45.0], 'color': '#ef4444'}  # Obese
                    ]
                }
            ))
            fig_bmi.update_layout(
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                font={'color': "#f3f4f6", 'family': "Plus Jakarta Sans"},
                height=300,
                margin=dict(t=30, b=10, l=30, r=30)
            )
            st.plotly_chart(fig_bmi, use_container_width=True)
            
        with col_risks:
            st.subheader("Predictive Machine Learning Disease Risks")
            d_risk = p['diabetes_risk']
            h_risk = p['heart_disease_risk']
            
            # Create interactive side-by-side indicator gauges or bar charts
            # Bar chart is cleaner for side-by-side comparison
            risk_df = pd.DataFrame({
                'Disease': ['Diabetes Risk', 'Cardiovascular Risk'],
                'Probability (%)': [d_risk * 100, h_risk * 100],
                'Category': [
                    'High' if d_risk > 0.4 else ('Elevated' if d_risk > 0.2 else 'Normal'),
                    'High' if h_risk > 0.4 else ('Elevated' if h_risk > 0.2 else 'Normal')
                ]
            })
            
            fig_risk = px.bar(
                risk_df,
                x='Disease',
                y='Probability (%)',
                color='Category',
                text='Probability (%)',
                color_discrete_map={'Normal': '#10b981', 'Elevated': '#fbbf24', 'High': '#ef4444'},
                range_y=[0, 100]
            )
            fig_risk.update_traces(
                texttemplate='%{text:.1f}%', 
                textposition='outside', 
                marker_line_color='#1e293b', 
                marker_line_width=1.5
            )
            fig_risk.update_layout(
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                font={'color': "#f3f4f6", 'family': "Plus Jakarta Sans"},
                height=300,
                xaxis_title=None,
                yaxis_title="Probability Risk (%)",
                legend_title="Risk Scale",
                margin=dict(t=30, b=10, l=10, r=10)
            )
            st.plotly_chart(fig_risk, use_container_width=True)
            
        # Row 3: Nutrition Energy and Macronutrient split
        st.markdown("---")
        col_target, col_macros = st.columns([1, 1.2])
        
        with col_target:
            st.subheader("Daily Energy Strategy")
            st.markdown(f"""
            <div class="metric-card" style="margin-top: 15px;">
                <div class="metric-label">Daily Target Intake</div>
                <div class="metric-value" style="font-size: 2.8rem; color: #10b981;">{cal_info['target_calories']:.0f} kcal</div>
                <div class="metric-desc">Goal: {cal_info['goal_type']}</div>
            </div>
            """, unsafe_allow_html=True)
            
            # Small breakdown of math
            st.markdown(f"""
            * **Basal Metabolic Rate (BMR):** {cal_info['bmr']:.0f} kcal (resting metabolism)
            * **Total Daily Energy Expenditure (TDEE):** {cal_info['tdee']:.0f} kcal (with {p['activity_level'].lower()} activity multiplier)
            * **Strategy:** Weight management calculations adjust intake to generate safe, disease-specific caloric loads.
            """)
            
        with col_macros:
            st.subheader("Recommended Macronutrient Targets")
            
            macro_data = pd.DataFrame({
                'Macronutrient': ['Carbohydrates', 'Protein', 'Fat'],
                'Grams (g)': [cal_info['carbs_g'], cal_info['protein_g'], cal_info['fat_g']],
                'Percentage (%)': [cal_info['carbs_pct'], cal_info['protein_pct'], cal_info['fat_pct']],
                'Calories (kcal)': [cal_info['carbs_g'] * 4, cal_info['protein_g'] * 4, cal_info['fat_g'] * 9]
            })
            
            fig_macro = px.pie(
                macro_data,
                values='Calories (kcal)',
                names='Macronutrient',
                hole=0.4,
                color='Macronutrient',
                color_discrete_map={'Carbohydrates': '#3b82f6', 'Protein': '#10b981', 'Fat': '#fbbf24'},
                custom_data=['Grams (g)', 'Percentage (%)']
            )
            
            fig_macro.update_traces(
                hovertemplate="<b>%{label}</b><br>Calories: %{value:.0f} kcal<br>Weight: %{customdata[0]:.1f}g<br>Percent: %{customdata[1]}%",
                textinfo='percent+label',
                textfont={'size': 14, 'color': 'white'}
            )
            
            fig_macro.update_layout(
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                font={'color': "#f3f4f6", 'family': "Plus Jakarta Sans"},
                height=280,
                legend=dict(orientation="h", yanchor="bottom", y=-0.1, xanchor="center", x=0.5),
                margin=dict(t=10, b=10, l=10, r=10)
            )
            st.plotly_chart(fig_macro, use_container_width=True)

# ----------------- PAGE 3: AI MEAL PLANNER -----------------
elif page == "🍽️ AI Meal Planner":
    patient_id = st.session_state['current_patient_id']
    if not patient_id:
        st.warning("⚠ No patient selected. Please complete the 'Patient Intake' form or load a patient from 'Patient History' first.")
    else:
        p = db.get_patient_by_id(patient_id)
        st.header(f"Personalized Meal Planner: {p['name']}")
        
        # Fetch dietary guidelines
        allergies_list = [a.strip() for a in p['allergies'].split(',') if a.strip() and a.strip() != "None"]
        rec_foods, avoid_foods = ne.get_dietary_guidelines(
            p['diabetes_risk'], p['heart_disease_risk'], allergies_list, p['dietary_preference']
        )
        
        # Display Recommended & Avoid Matrix
        col1, col2 = st.columns(2)
        
        with col1:
            rec_html = "".join([f"<li>{food}</li>" for food in rec_foods])
            st.markdown(f"""
            <div class="food-card food-card-recommend">
                <h4>✓ Recommended Foods to Include</h4>
                <ul class="food-list">
                    {rec_html}
                </ul>
            </div>
            """, unsafe_allow_html=True)
            
        with col2:
            avoid_html = "".join([f"<li>{food}</li>" for food in avoid_foods]) if avoid_foods else "<li>No strict limits. Follow general balanced guidelines.</li>"
            st.markdown(f"""
            <div class="food-card food-card-avoid">
                <h4>✗ Foods to Limit / Avoid</h4>
                <ul class="food-list">
                    {avoid_html}
                </ul>
            </div>
            """, unsafe_allow_html=True)
            
        # AI Meal Plan Section
        st.markdown("---")
        st.subheader("Generate Clinical AI Meal Plan & Diet Strategy")
        st.write("Using the Google Gemini LLM, we generate a comprehensive 7-day meal outline tailored to the clinical predictions, allergies, and caloric needs above.")
        
        # Load previous meal plans if any exist
        saved_plans = db.get_meal_plans_by_patient(patient_id)
        
        # Calorie info
        cal_info = ne.calculate_calories_and_macros(
            weight_kg=p['weight'],
            height_cm=p['height'],
            age=p['age'],
            gender=p['gender'],
            activity_level=p['activity_level'],
            bmi_category=p['bmi_category'],
            diabetes_risk=p['diabetes_risk'],
            heart_risk=p['heart_disease_risk']
        )
        
        # Show prompt trigger
        btn_col, status_col = st.columns([1, 2])
        
        with btn_col:
            generate_btn = st.button("Generate AI Meal Plan", help="Sends the patient clinical card to Gemini to construct the plan.")
            
        if generate_btn:
            with st.spinner("Gemini is analyzing patient metabolism and generating meal plans..."):
                # Call service
                meal_plan_text = gs.generate_meal_plan(
                    patient_profile=p,
                    calories_info=cal_info,
                    guidelines=(rec_foods, avoid_foods),
                    api_key=st.session_state['api_key']
                )
                
                # Save to database
                db.save_meal_plan(
                    patient_id=patient_id,
                    plan_text=meal_plan_text,
                    calories=cal_info['target_calories'],
                    carbs=cal_info['carbs_g'],
                    protein=cal_info['protein_g'],
                    fat=cal_info['fat_g']
                )
                # Refresh plans list
                saved_plans = db.get_meal_plans_by_patient(patient_id)
                st.success("✓ AI Meal Plan generated and saved successfully!")
                
        # Display the active/latest plan
        if saved_plans:
            st.markdown("### Active Meal Plan")
            latest_plan = saved_plans[0]
            st.caption(f"Generated on {latest_plan['created_at']} | Calories: {latest_plan['calories']:.0f} kcal")
            
            # Show markdown text
            st.markdown(latest_plan['meal_plan_text'])
            
            # Download button
            plan_filename = f"meal_plan_{p['name'].lower().replace(' ', '_')}_{latest_plan['id']}.md"
            st.download_button(
                label="📥 Download Meal Plan as Markdown File",
                data=latest_plan['meal_plan_text'],
                file_name=plan_filename,
                mime="text/markdown"
            )
            
            # History of previous versions
            if len(saved_plans) > 1:
                st.markdown("---")
                st.markdown("### Older Meal Plan Versions for this Patient")
                for index, old_plan in enumerate(saved_plans[1:]):
                    with st.expander(f"Version {len(saved_plans) - 1 - index} - Generated {old_plan['created_at']}"):
                        st.markdown(old_plan['meal_plan_text'])
        else:
            st.info("No meal plan generated yet. Click 'Generate AI Meal Plan' above to create one.")

# ----------------- PAGE 4: PATIENT HISTORY & TRENDS -----------------
elif page == "📜 Patient History & Trends":
    st.header("Patient Profiles History & Analytics")
    
    # Load all records
    patients = db.get_all_patients()
    
    if not patients:
        st.info("No patient records found in the database. Please navigate to 'Patient Intake' to add your first patient.")
    else:
        df_patients = pd.DataFrame(patients)
        
        # Display patient overview table
        st.subheader("All Patient Entries")
        
        # Create columns to display and format nice headers
        display_df = df_patients[[
            'id', 'name', 'age', 'gender', 'height', 'weight', 'bmi', 'bmi_category', 
            'systolic_bp', 'diastolic_bp', 'glucose', 'dietary_preference', 'created_at'
        ]].copy()
        
        display_df.columns = [
            'ID', 'Name', 'Age', 'Gender', 'Height (cm)', 'Weight (kg)', 'BMI', 'BMI Status', 
            'Systolic BP', 'Diastolic BP', 'Glucose (mg/dL)', 'Diet Preference', 'Date Created'
        ]
        
        # Display as dataframe
        st.dataframe(display_df, use_container_width=True, hide_index=True)
        
        # Selection Box to load a patient profile
        st.markdown("---")
        st.subheader("Select Patient to Load / View Vitals Trend")
        
        patient_options = {f"{p['name']} (ID: {p['id']}, Created: {p['created_at'][:16]})": p['id'] for p in patients}
        selected_option = st.selectbox("Select Patient Profile", list(patient_options.keys()))
        
        if selected_option:
            selected_id = patient_options[selected_option]
            
            col_sel1, col_sel2 = st.columns([1, 3])
            with col_sel1:
                st.markdown("<br>", unsafe_allow_html=True)
                if st.button("Set Active Patient", use_container_width=True):
                    st.session_state['current_patient_id'] = selected_id
                    st.rerun()
                    
            with col_sel2:
                # Vitals trends for selected name
                selected_patient_data = db.get_patient_by_id(selected_id)
                patient_name = selected_patient_data['name']
                
                # Fetch all profiles matching this name to see trends over time
                conn = db.get_connection()
                query = "SELECT * FROM patients WHERE name = ? ORDER BY created_at ASC"
                df_trends = pd.read_sql(query, conn, params=[patient_name])
                conn.close()
                
                if len(df_trends) > 1:
                    st.markdown(f"#### Vitals Trend Analysis for **{patient_name}** ({len(df_trends)} entries)")
                    
                    df_trends['created_at'] = pd.to_datetime(df_trends['created_at'])
                    
                    # Weight trend
                    fig_w = px.line(
                        df_trends, 
                        x='created_at', 
                        y='weight', 
                        title='Weight Trend (kg)',
                        markers=True
                    )
                    fig_w.update_layout(
                        paper_bgcolor='rgba(0,0,0,0)',
                        plot_bgcolor='rgba(0,0,0,0)',
                        font={'color': "#f3f4f6", 'family': "Plus Jakarta Sans"},
                        height=200,
                        xaxis_title=None,
                        yaxis_title="Weight (kg)",
                        margin=dict(t=30, b=10, l=10, r=10)
                    )
                    
                    # Blood Pressure & Glucose trends
                    fig_vp = go.Figure()
                    fig_vp.add_trace(go.Scatter(x=df_trends['created_at'], y=df_trends['systolic_bp'], name='Systolic BP', mode='lines+markers', line=dict(color='#ef4444')))
                    fig_vp.add_trace(go.Scatter(x=df_trends['created_at'], y=df_trends['glucose'], name='Glucose (mg/dL)', mode='lines+markers', line=dict(color='#fbbf24')))
                    fig_vp.update_layout(
                        paper_bgcolor='rgba(0,0,0,0)',
                        plot_bgcolor='rgba(0,0,0,0)',
                        font={'color': "#f3f4f6", 'family': "Plus Jakarta Sans"},
                        title='Cardiovascular and Glycemic Vital Indicators Trend',
                        height=200,
                        xaxis_title=None,
                        margin=dict(t=30, b=10, l=10, r=10)
                    )
                    
                    st.plotly_chart(fig_w, use_container_width=True)
                    st.plotly_chart(fig_vp, use_container_width=True)
                else:
                    st.info(f"Vitals trends require multiple intakes with the exact same name. Currently, only 1 entry exists for '{patient_name}'. Add another entry for this patient under 'Patient Intake' to view progress charts.")
