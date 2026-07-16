# Karachi Property Price Predictor & Future Forecaster 🇵🇰📈

An end-to-end Machine Learning project that models and predicts housing prices in Karachi, Pakistan. Using a dataset of local property listings, this application estimates a property's current market value and projects its **5-year future price** by combining structural depreciation calculations with real-world compound market inflation.

---

## 🛠️ Tech Stack & Libraries Used

This project utilizes fundamental data science libraries to clean, visualize, and model the real estate market:

*   **Pandas:** For data wrangling, cleaning, and one-hot encoding categorical variables.
*   **NumPy:** For mathematical computations and compounding appreciation logic.
*   **Seaborn & Matplotlib:** For exploratory data analysis (EDA), correlation heatmaps, and price distribution plots.
*   **Scikit-Learn:** For splitting training data and fitting the core **Linear Regression** model.

---

## 📍 Covered Locations in Karachi
The model is trained on real-world listings across **12 prime sectors** in Karachi:
1. Bahria Town Karachi
2. Clifton
3. DHA Phase 5
4. DHA Phase 6
5. Gulistan-e-Johar
6. Gulshan-e-Iqbal
7. Korangi
8. Malir
9. Nazimabad
10. North Nazimabad
11. PECHS
12. Scheme 33

---

## 🚀 Key Features

*   **Karachi-Specific Sizing:** Takes property inputs in **Square Yards** (Sq. Yds) and handles the conversion to Marla for the underlying model automatically.
*   **Double-Force Future Estimator:** Simulates a 5-year future price by calculating physical structure aging (depreciation) *and* applying a standard 10% annual Karachi market growth rate.
*   **Interactive Command Line:** A user-friendly CLI menu with auto-matching suggestions for typed-in areas.
*   **Exploratory Data Analysis:** Instantly pops up correlation heatmaps and price distribution scatter plots.

---

## 📋 Installation & Setup

1. **Clone the Repository:**
   ```bash
   git clone [https://github.com/fariq205-debug/Karachi-Real-Estate-Forecaste.git](https://github.com/fariq205-debug/Karachi-Real-Estate-Forecaste.git)
   cd Karachi-Real-Estate-Forecaste
