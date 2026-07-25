# 🏠 Karachi Real Estate Price Predictor & Growth Estimator

An end-to-end Machine Learning web application designed to predict real estate property prices in Karachi, Pakistan, and forecast their estimated 5-year valuation growth using historical market features.

Built with **Python**, **Scikit-Learn**, and **Streamlit**.

---

## ✨ Features

* **Instant Price Prediction:** Predicts current valuation based on location, area tier, size, structure, and property features.
* **5-Year Growth Valuation:** Projects property values 5 years into the future using a 12% Compound Annual Growth Rate (CAGR) model.
* **User-Friendly Currency Formatting:** Converts raw numeric values into easily readable **Lakhs** and **Crores** (PKR).
* **Interactive UI:** Built using Streamlit for a fast, responsive, and intuitive web experience.

---

## 🛠️ Tech Stack & Libraries

* **Language:** Python
* **Web Framework:** Streamlit
* **Machine Learning:** Scikit-Learn (`RandomForestRegressor`, `LabelEncoder`)
* **Data Processing:** Pandas, NumPy

---

## 📊 Model Performance

The regression engine leverages a **Random Forest Regressor** model trained on Karachi real estate market data.

* **Algorithm:** `RandomForestRegressor(n_estimators=100)`
* **Dataset Features Used:**
  * `Area`
  * `Location_Tier`
  * `Property_Type`
  * `Size_Sq_Yard`
  * `Structure_Detail`
  * `Property_Feature`

---

## 🚀 Quick Start & Local Setup

Follow these steps to run the project locally on your machine:

### 1. Clone the Repository
```bash
git clone [https://github.com/your-username/karachi-real-estate-predictor.git](https://github.com/your-username/karachi-real-estate-predictor.git)
cd karachi-real-estate-predictor
