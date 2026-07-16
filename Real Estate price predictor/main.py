import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# Set chart visualization theme
sns.set_theme(style="whitegrid")

# ==========================================
# 1. LOAD YOUR LOCAL KARACHI DATASET
# ==========================================
print("--- Step 1: Loading 'karachi_properties.csv' ---")
try:
    df = pd.read_csv('karachi_properties.csv')
    print("✅ Dataset successfully loaded into PyCharm.")
except FileNotFoundError:
    print("❌ Error: 'karachi_properties.csv' not found in the current directory.")
    print("Please make sure the file is placed in your project root folder.")
    exit()

print("\nFirst 5 rows of your dataset:")
print(df.head())

# ==========================================
# 2. FEATURE ENGINEERING & CATEGORICAL ENCODING
# ==========================================
print("\n--- Step 2: Preparing Features for Linear Regression ---")

# Save baseline listings of text metadata for interactive matching later
unique_locations = sorted(df['location'].unique())
unique_types = sorted(df['property_type'].unique())

# One-Hot Encode 'location' and 'property_type' into structural numerical binary groups
df_encoded = pd.get_dummies(df, columns=['location', 'property_type'], drop_first=True)

# Separate Independent Features (X) and Target Label (y)
X = df_encoded.drop(columns=['price_pkr_millions'])
y = df_encoded['price_pkr_millions']

# Save the structural alignment of feature headers
feature_columns = X.columns.tolist()

# ==========================================
# 3. EXPLORATORY DATA VISUALIZATION
# ==========================================
print("\n--- Step 3: Displaying Interactive Charts ---")
print("ℹ️ Note: Close the plot windows when they pop up to let the program continue running.")

# Plot 1: Correlation Matrix Heatmap
plt.figure(figsize=(8, 5))
numeric_cols = ['area_marla', 'bedrooms', 'bathrooms', 'property_age_years', 'price_pkr_millions']
sns.heatmap(df[numeric_cols].corr(), annot=True, cmap='RdYlBu', fmt=".2f", linewidths=0.5)
plt.title('Correlation Matrix of Core Property Features')
plt.tight_layout()
plt.show()

# Plot 2: Scatter plot mapping pricing curves vs Property size (Converted to Sq Yards for visual ease)
plt.figure(figsize=(8, 5))
df_visual = df.copy()
df_visual['area_sq_yards'] = df_visual['area_marla'] * 30.25
sns.scatterplot(data=df_visual, x='area_sq_yards', y='price_pkr_millions', hue='property_type', alpha=0.7)
plt.title('Property Prices vs. Size (Square Yards) by Type')
plt.xlabel('Area (Square Yards)')
plt.ylabel('Price (PKR Millions)')
plt.tight_layout()
plt.show()

# ==========================================
# 4. TRAINING & EVALUATING THE MODEL
# ==========================================
print("\n--- Step 4: Training Linear Regression Model ---")

# Train/Test Splitting (80/20 division ratio)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Training execution
model = LinearRegression()
model.fit(X_train, y_train)

# Evaluation checks
y_pred = model.predict(X_test)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print(f"\n📊 Trained Model Metrics Overview:")
print(f"   - Average Estimation Variance Margin (RMSE): {rmse:.2f} Million PKR")
print(f"   - Model Variance Accuracy Representation (R² Score): {r2:.4f} ({r2 * 100:.1f}%)")

# ==========================================
# 5. INTERACTIVE VALUE EVALUATOR & FUTURE PREDICTOR
# ==========================================
print("\n--- Step 5: Interactive Current & 5-Year Future Price Estimator ---")
print("-----------------------------------------------------------------------")

# Constant benchmark reflecting historical compounding growth rate (inflation/land trends) in Karachi
KARACHI_ANNUAL_APPRECIATION = 0.10

while True:
    print("\n=========================================================")
    print("📍 AVAILABLE LOCATIONS IN DATASET:")
    print("=========================================================")
    for idx, area in enumerate(unique_locations, 1):
        print(f"  {idx}. {area}")
    print("=========================================================")

    user_loc = input("Which area from the list above do you want to analyze? ").strip()

    # Check for case-insensitive partial user strings
    matched_locations = [loc for loc in unique_locations if user_loc.lower() in loc.lower()]
    if not matched_locations:
        print("❌ That location wasn't found in the dataset records. Please try again.")
        continue
    selected_location = matched_locations[0]
    print(f"   ✅ Targeted Area: '{selected_location}'")

    print(f"\n🏠 Available Property Types: {unique_types}")
    user_type = input("Which property type do you want? ").strip()
    matched_types = [t for t in unique_types if user_type.lower() in t.lower()]
    if not matched_types:
        print("❌ Invalid property structural type selection. Try again.")
        continue
    selected_type = matched_types[0]
    print(f"   ✅ Targeted Type: '{selected_type}'")

    try:
        # Collect physical property specifications using standard Karachi sizing units
        sq_yards = float(input("\nEnter house size requirement in Square Yards (e.g., 120, 240, 500): "))
        beds = int(input("Enter number of bedrooms needed: "))
        baths = int(input("Enter number of bathrooms needed: "))
        current_age = int(input("Current age of property (in years, enter 0 for brand new): "))

        # Mathematical Unit Conversion: Sq Yards back to Marla for the ML model matrix input
        # Standard Pakistani Benchmark conversion factor: 1 Marla = 30.25 Square Yards
        marla_converted = sq_yards / 30.25

        # --- PHASE A: ESTIMATE CURRENT MARKET VALUE ---
        # Initialize an empty structural tracking DataFrame filled with baseline zeros
        input_data_current = pd.DataFrame(0, index=[0], columns=feature_columns)
        input_data_current['area_marla'] = marla_converted
        input_data_current['bedrooms'] = beds
        input_data_current['bathrooms'] = baths
        input_data_current['property_age_years'] = current_age

        # Route dummy flag identifiers to 1
        loc_col = f"location_{selected_location}"
        type_col = f"property_type_{selected_type}"
        if loc_col in input_data_current.columns:
            input_data_current[loc_col] = 1
        if type_col in input_data_current.columns:
            input_data_current[type_col] = 1

        # Predict current baseline index value
        current_price = model.predict(input_data_current)[0]
        if current_price < 0.1:
            current_price = 0.5  # Safety clamp to avoid negative prices for extreme inputs

        # --- PHASE B: SIMULATE 5-YEAR FUTURE PROGRESSION ---
        # 1. Structure ages by 5 years (accounts for real physical structure depreciation)
        input_data_future = input_data_current.copy()
        input_data_future['property_age_years'] = current_age + 5
        base_future_price = model.predict(input_data_future)[0]
        if base_future_price < 0.1:
            base_future_price = 0.5

        # 2. Apply compounding market value appreciation formula over 5 years
        # Future Price = Depreciation Baseline * (1 + Growth Rate) ^ 5
        future_price = base_future_price * ((1 + KARACHI_ANNUAL_APPRECIATION) ** 5)


        # Helper function to print custom currencies smoothly
        def format_price(pkr_millions):
            if pkr_millions >= 10:
                return f"{pkr_millions / 10:.2f} Crore PKR (approx {pkr_millions:.2f} Million)"
            else:
                return f"{pkr_millions:.2f} Million PKR (approx {pkr_millions * 10:.1f} Lakh)"


        # Present Final Results Summary
        print("\n=======================================================================")
        print(f"🏠 REAL ESTATE INVESTMENT ANALYSIS FOR {selected_location.upper()} 🏠")
        print("=======================================================================")
        print(f" 📍 Location:       {selected_location}")
        print(f" 📐 Property Size:  {sq_yards:.0f} Square Yards ({beds} Bed / {baths} Bath)")
        print(f" 🧱 Current Age:    {current_age} Years old Structure Class ({selected_type})")
        print("-----------------------------------------------------------------------")
        print(f" 💵 CURRENT VALUATION:  {format_price(current_price)}")
        print(f" 🔮 FUTURE VALUATION:   {format_price(future_price)}  <-- Predicted in 5 Years")
        print(f" 📈 Estimated Return:  {format_price(future_price - current_price)} Net Profit Gain")
        print("=======================================================================")

    except ValueError:
        print("❌ Operational Input Error. Please use valid digits only.")

    choice = input("\nDo you want to predict another property? (yes/no): ").lower().strip()
    if choice != 'yes' and choice != 'y':
        print("\nClosing script. Good luck with your property investments!")
        break