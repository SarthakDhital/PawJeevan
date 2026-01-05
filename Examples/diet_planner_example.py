"""
PawJeevan: AI Diet Planner (V1.0)
Task: Predict daily calorie requirements based on dog weight.
Algorithm: Linear Regression (Supervised Machine Learning)
"""

# 1. IMPORT LIBRARIES
# numpy handles numerical arrays; sklearn handles the actual AI model logic.
import numpy as np
from sklearn.linear_model import LinearRegression

# 2. TRAINING DATA (The "Knowledge Base")
# X (Inputs): Dog weight in kilograms. Needs to be a 2D array [[val]].
# y (Outputs): Recommended daily calories.
X_train = np.array([[5], [10], [20], [30], [40]]) 
y_train = np.array([400, 700, 1300, 1800, 2200]) 

# 3. INITIALIZE & TRAIN THE MODEL
# We create an instance of the LinearRegression "brain" and feed it our data.
model = LinearRegression()
model.fit(X_train, y_train)  # The .fit() method is where the learning happens

# ---------------------------------------------------------
# 4. USER INTERACTION & PREDICTION
# ---------------------------------------------------------

try:
    # Get weight from the user via the terminal
    user_input = input("Enter your dog's weight in kg: ")
    
    # Convert string input to a float (decimal) for calculation
    target_weight = float(user_input)

    # Scikit-learn models expect a 2D array for prediction: [[value]]
    # This is like putting our single value into a one-row table.
    input_formatted = np.array([[target_weight]])

    # Generate the prediction based on the patterns learned during training
    prediction = model.predict(input_formatted)

    # 5. OUTPUT RESULTS
    # We use f-strings to inject variables directly into our text.
    print("-" * 40)
    print("🐾 PAWJEEVAN AI DIET REPORT 🐾")
    print("-" * 40)
    print(f"Target Weight:   {target_weight} kg")
    print(f"Daily Calories:  {prediction[0]:.2f} kcal")
    print("-" * 40)
    print("Disclaimer: Consult a vet for specific medical conditions.")

except ValueError:
    # This block runs if the user types letters instead of numbers.
    print("\n[!] ERROR: Please enter a numeric value (e.g., 15 or 15.5).")

except Exception as e:
    # This catches any other unexpected errors.
    print(f"\n[!] An unexpected error occurred: {e}")