import google.generativeai as genai
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

def get_gemini_api_key():
    """Retrieves the Gemini API Key from environment variables."""
    return os.getenv("GEMINI_API_KEY", "")

def generate_meal_plan(patient_profile, calories_info, guidelines, api_key=None):
    """
    Generates a personalized, disease-aware meal plan using Gemini.
    If API key is unavailable or fails, returns a high-quality pre-formatted clinical template.
    """
    key = api_key or get_gemini_api_key()
    
    # Extract patient variables
    name = patient_profile.get('name', 'Patient')
    age = patient_profile.get('age')
    gender = patient_profile.get('gender')
    height = patient_profile.get('height')
    weight = patient_profile.get('weight')
    bmi = patient_profile.get('bmi')
    bmi_category = patient_profile.get('bmi_category')
    
    diabetes_risk = patient_profile.get('diabetes_risk', 0.0)
    heart_risk = patient_profile.get('heart_disease_risk', 0.0)
    allergies = patient_profile.get('allergies', 'None')
    preference = patient_profile.get('dietary_preference', 'Balanced')
    
    target_calories = calories_info.get('target_calories')
    goal_type = calories_info.get('goal_type')
    carbs_g = calories_info.get('carbs_g')
    carbs_pct = calories_info.get('carbs_pct')
    protein_g = calories_info.get('protein_g')
    protein_pct = calories_info.get('protein_pct')
    fat_g = calories_info.get('fat_g')
    fat_pct = calories_info.get('fat_pct')
    
    recommended_foods, avoided_foods = guidelines
    
    # If no key, generate fallback
    if not key or key.strip() == "":
        return generate_fallback_meal_plan(patient_profile, calories_info, guidelines, "API Key Missing")
        
    try:
        genai.configure(api_key=key)
        # Use gemini-1.5-flash as default fast model
        model = genai.GenerativeModel('gemini-1.5-flash')
        
        prompt = f"""
You are an expert clinical nutritionist and registered dietitian. Generate a comprehensive, personalized, disease-aware dietary strategy and 7-day meal plan for a patient named {name}.

### PATIENT PROFILE:
- Demographics: {age}-year-old {gender}
- Vitals & Metrics: Height {height} cm, Weight {weight} kg, BMI {bmi} ({bmi_category})
- Health Status:
  * Diabetes Risk: {diabetes_risk*100:.1f}% (Normal: < 20%, Elevated: 20-40%, High: > 40%)
  * Heart Disease/Hypertension Risk: {heart_risk*100:.1f}% (Normal: < 20%, Elevated: 20-40%, High: > 40%)
- Preferences & Restrictions:
  * Dietary Preference: {preference}
  * Food Allergies: {allergies}

### CALCULATED NUTRITIONAL TARGETS:
- Daily Caloric Goal: {target_calories} kcal ({goal_type})
- Target Macronutrient Split:
  * Carbohydrates: {carbs_g}g ({carbs_pct}%)
  * Protein: {protein_g}g ({protein_pct}%)
  * Fat: {fat_g}g ({fat_pct}%)

### DIETARY GUIDELINES:
- Recommended Foods to Focus On: {', '.join(recommended_foods)}
- Foods to STRICTLY Avoid: {', '.join(avoided_foods)}

---

### INSTRUCTIONS FOR GENERATION:
Provide a highly detailed, professional clinical response in Markdown. Use clean headers, bullet points, tables, and spacing.
Include these exact sections:
1. **Clinical Nutritional Strategy**: Explain the metabolic rationale behind the calorie target, carbs, protein, and fat levels chosen, specifically addressing their BMI and any elevated disease risks.
2. **7-Day Disease-Aware Meal Plan**: Create an interactive 7-day plan. For each day, provide specific meals for Breakfast, Lunch, Dinner, and 1-2 Snacks. Make sure it respects their dietary preference ({preference}) and strictly excludes any allergens ({allergies}) or avoided foods.
3. **Hydration & Micronutrient Focus**: Outline daily water intake goals and vital micronutrients (e.g., sodium restriction, potassium, fiber) relative to their risks.
4. **Smart Grocery Shopping List**: Structured list of items (Proteins, Veggies, Healthy Fats, Grains, etc.) to buy for this plan.
5. **Lifestyle & Preventive Health Recommendations**: Practical strategies for sleep, stress, and physical exercise (based on their profile).
6. **Clinical Disclaimer**: Standard medical disclaimer stating this is AI-generated guidance.
"""
        response = model.generate_content(prompt)
        return response.text
        
    except Exception as e:
        print(f"Error calling Gemini API: {e}")
        return generate_fallback_meal_plan(patient_profile, calories_info, guidelines, str(e))

def generate_fallback_meal_plan(patient_profile, calories_info, guidelines, error_msg):
    """Generates a detailed, clinically logical markdown template when Gemini API is unavailable."""
    name = patient_profile.get('name', 'Patient')
    age = patient_profile.get('age')
    gender = patient_profile.get('gender')
    bmi = patient_profile.get('bmi')
    bmi_category = patient_profile.get('bmi_category')
    diabetes_risk = patient_profile.get('diabetes_risk', 0.0)
    heart_risk = patient_profile.get('heart_disease_risk', 0.0)
    allergies = patient_profile.get('allergies', 'None')
    preference = patient_profile.get('dietary_preference', 'Balanced')
    
    target_calories = calories_info.get('target_calories')
    goal_type = calories_info.get('goal_type')
    carbs_g = calories_info.get('carbs_g')
    carbs_pct = calories_info.get('carbs_pct')
    protein_g = calories_info.get('protein_g')
    protein_pct = calories_info.get('protein_pct')
    fat_g = calories_info.get('fat_g')
    fat_pct = calories_info.get('fat_pct')
    
    rec_list, avoid_list = guidelines
    
    status_msg = f"*Note: Showing a pre-constructed clinical template based on your parameters. (Reason: {error_msg})*"
    
    template = f"""# AI-Generated Personal Nutrition & Meal Plan for {name}
{status_msg}

## 1. Clinical Nutritional Strategy
* **Caloric Target ({target_calories} kcal - {goal_type})**: This target is calculated using the Mifflin-St Jeor equation, modified to adjust for your **{bmi_category}** status.
* **Macronutrient Split**:
  * **Carbohydrates ({carbs_pct}% - {carbs_g}g)**: Balanced to manage blood sugar, especially considering your **{diabetes_risk*100:.1f}% diabetes risk**.
  * **Protein ({protein_pct}% - {protein_g}g)**: Optimized to support lean muscle retention and promote satiety.
  * **Fats ({fat_pct}% - {fat_g}g)**: Incorporates healthy polyunsaturated and monounsaturated fats while keeping saturated and trans fats at a minimum to protect heart health (**{heart_risk*100:.1f}% cardiovascular risk**).

---

## 2. 7-Day Disease-Aware Meal Plan
*Configured for a **{preference}** diet. Free from allergens: **{allergies}**.*

| Day | Breakfast | Lunch | Dinner | Snacks |
| :--- | :--- | :--- | :--- | :--- |
| **Day 1** | Warm oatmeal with walnuts and chia seeds (Gluten-free oats if allergic) | Grilled chicken/tofu salad with leafy greens, cucumbers, and olive oil dressing | Baked salmon or grilled tempeh with steamed broccoli and quinoa | A handful of almonds (or pumpkin seeds if allergic) |
| **Day 2** | Chia seed pudding made with unsweetened almond/soy milk and fresh berries | Quinoa bowl with roasted bell peppers, zucchini, black beans, and avocado slice | Stir-fried lean turkey or edamame with garlic, ginger, spinach, and brown rice | Cucumber slices with hummus |
| **Day 3** | Scrambled egg whites or tofu scramble with baby spinach and mushrooms | Grilled chicken breast or lentil soup with a large mixed greens side salad | Baked cod or chickpea curry with cauliflower rice and olive oil drizzle | Celery sticks with almond butter (or seed butter) |
| **Day 4** | Greek yogurt or coconut yogurt topped with flaxseeds and wild berries | Whole-wheat or brown rice wrap with hummus, sprouts, grated carrots, and grilled tempeh | Grilled turkey patty or bean burgers wrapped in lettuce, side of roasted asparagus | Air-popped popcorn (unsalted) |
| **Day 5** | Smoothie with vegan/whey protein powder, spinach, almond milk, and half banana | Quinoa and lentil salad with cherry tomatoes, green olives, parsley, lemon juice | Grilled sea bass or baked firm tofu with sautéed kale and sweet potato mash | Sliced bell peppers with guacamole |
| **Day 6** | Oatmeal cooked in water, topped with pumpkin seeds and a dash of cinnamon | Chickpea and avocado salad mash on gluten-free toast or large lettuce cups | Sautéed lean beef strips or baked seitan with bell peppers, onions, and broccoli | A small pear or green apple |
| **Day 7** | Poached eggs or tofu scramble on sautéed spinach, grilled tomatoes | Mixed vegetable soup with white beans, served with a side of steamed asparagus | Baked chicken breast or lentil loaf with a side of roasted Brussels sprouts | Baked kale chips with a sprinkle of nutritional yeast |

---

## 3. Hydration & Micronutrient Focus
* **Hydration**: Target **2.5 to 3.0 Liters of water daily**. Limit all sugar-sweetened beverages, sodas, and juices.
* **Sodium Restriction**: Keep daily sodium intake under **1,500 mg** to manage blood pressure and protect cardiovascular pathways. Avoid processed, cured, and pre-packaged foods.
* **Potassium & Magnesium**: Incorporate leafy greens, avocados, and bananas (in moderation) to naturally regulate blood pressure.
* **Dietary Fiber**: Aim for at least **30g of fiber daily** from whole grains, legumes, and vegetables to improve glycemic control and lower LDL cholesterol.

---

## 4. Smart Grocery Shopping List
* **Proteins**: Lean poultry, fresh fish (salmon/cod), firm tofu, tempeh, dry lentils, chickpeas, or kidney beans.
* **Produce**: Baby spinach, kale, broccoli, asparagus, mushrooms, bell peppers, cucumbers, avocados, lemons, and fresh berries.
* **Grains & Starches**: Quinoa, brown rice, sweet potatoes, and gluten-free/whole grain wraps.
* **Healthy Fats & Seeds**: Extra virgin olive oil, raw almonds, walnuts, chia seeds, and flaxseeds.

---

## 5. Lifestyle & Preventive Health Recommendations
* **Physical Activity**: Aim for 150 minutes of moderate-intensity aerobic exercise (e.g., brisk walking, cycling) per week, plus 2 days of strength training.
* **Sleep Hygiene**: Target 7-8 hours of quality sleep nightly to help regulate hunger hormones (leptin and ghrelin) and cortisol.
* **Stress Management**: Practice mindfulness, deep breathing, or yoga for 10-15 minutes daily to improve blood pressure and glucose sensitivity.

---

## 6. Clinical Disclaimer
*Disclaimer: The suggestions provided in this meal plan are for educational and informational purposes only. It is not a substitute for professional medical advice, diagnosis, or treatment. Always seek the advice of your physician or other qualified health provider before starting any new diet or exercise regimen.*
"""
    return template
