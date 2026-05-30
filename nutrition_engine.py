def calculate_bmi(weight_kg, height_cm):
    """Calculates BMI and returns BMI value and clinical category."""
    height_m = height_cm / 100.0
    bmi = weight_kg / (height_m ** 2)
    
    if bmi < 18.5:
        category = "Underweight"
    elif 18.5 <= bmi < 25.0:
        category = "Normal Weight"
    elif 25.0 <= bmi < 30.0:
        category = "Overweight"
    else:
        category = "Obese"
        
    return round(bmi, 2), category

def calculate_calories_and_macros(weight_kg, height_cm, age, gender, activity_level, bmi_category, diabetes_risk, heart_risk):
    """
    Calculates BMR, TDEE, and disease-aware target calories & macronutrient split.
    Returns: BMR, TDEE, Target Calories, Carbs(g), Protein(g), Fat(g)
    """
    # 1. BMR calculation (Mifflin-St Jeor)
    if gender == 'Male':
        bmr = 10 * weight_kg + 6.25 * height_cm - 5 * age + 5
    elif gender == 'Female':
        bmr = 10 * weight_kg + 6.25 * height_cm - 5 * age - 161
    else: # Other / Average
        bmr = 10 * weight_kg + 6.25 * height_cm - 5 * age - 78
        
    # 2. TDEE calculation
    activity_multipliers = {
        'Sedentary': 1.2,
        'Light': 1.375,
        'Moderate': 1.55,
        'Active': 1.725,
        'Very Active': 1.9
    }
    multiplier = activity_multipliers.get(activity_level, 1.2)
    tdee = bmr * multiplier
    
    # 3. Determine Goal Calories based on BMI and health conditions
    target_calories = tdee
    goal_type = "Maintain Weight"
    
    if bmi_category in ["Overweight", "Obese"] or diabetes_risk > 0.40 or heart_risk > 0.40:
        # Calorie deficit for weight management
        target_calories = tdee - 500
        # Prevent starving levels
        min_calories = 1500 if gender == 'Male' else 1200
        target_calories = max(target_calories, min_calories)
        goal_type = "Weight Loss (Calorie Deficit)"
    elif bmi_category == "Underweight":
        # Calorie surplus
        target_calories = tdee + 450
        goal_type = "Weight Gain (Calorie Surplus)"
        
    # 4. Macro Splits (Carbs, Protein, Fat)
    # Default: Balanced (50% Carbs, 25% Protein, 25% Fat)
    carbs_pct, protein_pct, fat_pct = 0.50, 0.25, 0.25
    
    if diabetes_risk > 0.35:
        # Low carb, high protein/healthy fat diet for blood sugar control
        carbs_pct, protein_pct, fat_pct = 0.35, 0.35, 0.30
    elif heart_risk > 0.35:
        # Heart-healthy (Mediterranean style): Moderate carbs, moderate healthy fats, lower protein
        carbs_pct, protein_pct, fat_pct = 0.45, 0.25, 0.30
    elif bmi_category in ["Overweight", "Obese"]:
        # Higher protein to preserve lean muscle while losing weight
        carbs_pct, protein_pct, fat_pct = 0.40, 0.30, 0.30

    # Calculate grams (Carbs: 4 kcal/g, Protein: 4 kcal/g, Fat: 9 kcal/g)
    carbs_g = (target_calories * carbs_pct) / 4
    protein_g = (target_calories * protein_pct) / 4
    fat_g = (target_calories * fat_pct) / 9
    
    return {
        'bmr': round(bmr, 1),
        'tdee': round(tdee, 1),
        'target_calories': round(target_calories, 1),
        'goal_type': goal_type,
        'carbs_g': round(carbs_g, 1),
        'protein_g': round(protein_g, 1),
        'fat_g': round(fat_g, 1),
        'carbs_pct': int(carbs_pct * 100),
        'protein_pct': int(protein_pct * 100),
        'fat_pct': int(fat_pct * 100)
    }

def get_dietary_guidelines(diabetes_risk, heart_risk, allergies_list, preference):
    """
    Returns lists of recommended foods and foods to avoid based on health risk factors,
    allergies, and preferences.
    """
    recommended_foods = []
    avoided_foods = []
    
    # 1. Base guidelines for healthy conditions
    recommended_foods.extend(["Whole grains (oats, brown rice, quinoa)", "Lean proteins", "Fresh vegetables", "Water (8-10 glasses daily)"])
    
    # 2. Disease specific guidelines
    if diabetes_risk > 0.35:
        recommended_foods.extend([
            "Leafy green vegetables (spinach, kale)", 
            "Fatty fish (salmon, mackerel) for Omega-3s", 
            "Legumes and beans", 
            "Chia seeds and flaxseeds",
            "Berries (blueberries, strawberries) in moderation"
        ])
        avoided_foods.extend([
            "Refined sugars (soda, candy, pastries)", 
            "White bread, white pasta, and white rice", 
            "Sweetened fruit juices and energy drinks", 
            "Trans fats (packaged snack foods)",
            "High-glycemic dried fruits"
        ])
        
    if heart_risk > 0.35:
        recommended_foods.extend([
            "Extra virgin olive oil", 
            "Avocados and nuts (walnuts, almonds)", 
            "Oatmeal and barley (soluble fiber)", 
            "Garlic and green tea",
            "Low-fat dairy or plant alternatives"
        ])
        avoided_foods.extend([
            "High-sodium foods (processed meats, canned soups, table salt)", 
            "Saturated fats (butter, fatty cuts of red meat)", 
            "Deep-fried foods", 
            "Fast food and packaged chips",
            "Excessive alcohol"
        ])
        
    if diabetes_risk <= 0.35 and heart_risk <= 0.35:
        recommended_foods.extend(["Diverse colorful fruits", "Balanced dietary fats", "Assorted nuts and seeds"])

    # 3. Preference adjustments
    if preference == 'Vegan':
        # Remove non-vegan foods from recommended list
        recommended_foods = [f for f in recommended_foods if not any(x in f.lower() for x in ["lean protein", "fish", "dairy", "meat"])]
        recommended_foods.extend(["Plant-based proteins (tofu, tempeh, seitan, lentils)", "Nutritional yeast", "Plant-based milk (almond, soy, oat)"])
        avoided_foods.append("All animal products (meat, poultry, fish, eggs, dairy, honey)")
    elif preference == 'Vegetarian':
        recommended_foods = [f for f in recommended_foods if not any(x in f.lower() for x in ["lean protein", "fish", "meat"])]
        recommended_foods.extend(["Eggs", "Dairy (greek yogurt, cottage cheese)", "Plant-based proteins (tofu, lentils)"])
        avoided_foods.append("Meat, poultry, and fish/seafood")
    elif preference == 'Pescatarian':
        recommended_foods = [f for f in recommended_foods if not any(x in f.lower() for x in ["lean protein", "meat"])]
        recommended_foods.extend(["Fish and seafood", "Eggs", "Dairy", "Plant proteins"])
        avoided_foods.append("Red meat and poultry")
    elif preference == 'Keto':
        # Low carb, high fat
        recommended_foods = [f for f in recommended_foods if not any(x in f.lower() for x in ["brown rice", "quinoa", "oats", "oatmeal", "barley"])]
        recommended_foods.extend(["Healthy oils (coconut oil, butter)", "Avocados", "Eggs", "Meat, fish and poultry", "Low-carb vegetables (zucchini, broccoli, cauliflower)"])
        avoided_foods.extend(["All high-carb foods (grains, bread, pasta, potatoes, sugar, sweet fruits)"])

    # 4. Allergy filtering
    for allergy in allergies_list:
        allergy_clean = allergy.strip().lower()
        if not allergy_clean:
            continue
            
        if 'dairy' in allergy_clean:
            recommended_foods = [f for f in recommended_foods if 'dairy' not in f.lower()]
            avoided_foods.extend(["Milk, cheese, butter, yogurt, cream, whey protein"])
        elif 'gluten' in allergy_clean:
            recommended_foods = [f for f in recommended_foods if not any(x in f.lower() for x in ["whole grain", "oats", "barley", "pasta", "bread", "seitan"])]
            recommended_foods.extend(["Gluten-free grains (quinoa, brown rice, wild rice, millet)"])
            avoided_foods.extend(["Wheat, barley, rye, standard oats, regular bread, pasta, soy sauce"])
        elif 'peanut' in allergy_clean:
            recommended_foods = [f for f in recommended_foods if 'peanut' not in f.lower()]
            avoided_foods.extend(["Peanuts, peanut butter, peanut oil"])
        elif 'soy' in allergy_clean:
            recommended_foods = [f for f in recommended_foods if not any(x in f.lower() for x in ["tofu", "tempeh", "soy"])]
            avoided_foods.extend(["Soybeans, tofu, tempeh, edamame, soy sauce, soy milk"])
        elif 'shellfish' in allergy_clean:
            recommended_foods = [f for f in recommended_foods if 'seafood' not in f.lower()]
            avoided_foods.extend(["Shellfish (shrimp, crab, lobster, clams, oysters)"])
        elif 'egg' in allergy_clean:
            recommended_foods = [f for f in recommended_foods if 'eggs' not in f.lower()]
            avoided_foods.extend(["Whole eggs, egg whites, egg-derived ingredients"])

    # Remove duplicates and format
    recommended_foods = list(dict.fromkeys(recommended_foods))
    avoided_foods = list(dict.fromkeys(avoided_foods))
    
    return recommended_foods, avoided_foods
