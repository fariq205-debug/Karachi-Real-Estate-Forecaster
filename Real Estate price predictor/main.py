import streamlit as st
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# Page Configuration & Styling
st.set_page_config(
    page_title="Karachi Real Estate Predictor",
    page_icon="🏠",
    layout="centered"
)

def format_pkr_words(amount):
    """Converts raw PKR numbers into clear words (Crore / Lakh format)."""
    if amount >= 10_000_000:
        crores = amount / 10_000_000
        return f"{crores:.2f} Crore"
    elif amount >= 100_000:
        lakhs = amount / 100_000
        return f"{lakhs:.2f} Lakh"
    else:
        return f"{amount:,.2f}"

# Caching to avoid retraining on every page refresh
@st.cache_resource
def train_real_estate_model(data_path):
    # PyCharm Inspection Fix using # type: ignore and pd.DataFrame wrapper
    raw_data = pd.read_csv(data_path)
    df = pd.DataFrame(raw_data)  # type: ignore

    label_encoders = {}
    categorical_cols = [
        "Area",
        "Location_Tier",
        "Property_Type",
        "Structure_Detail",
        "Property_Feature",
    ]

    for col in categorical_cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])
        label_encoders[col] = le

    x_features = df[
        [
            "Area",
            "Location_Tier",
            "Property_Type",
            "Size_Sq_Yard",
            "Structure_Detail",
            "Property_Feature",
        ]
    ]
    y_target = df["Price_PKR"]

    x_train, x_test, y_train, y_test = train_test_split(
        x_features, y_target, test_size=0.2, random_state=42
    )

    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(x_train, y_train)

    test_score = model.score(x_test, y_test)
    return model, label_encoders, test_score

# Main App Layout
def main():
    st.title("🏠 Karachi Real Estate Price Predictor")
    st.markdown("Enter property details below to predict current valuation and 5-year estimated growth.")
    st.divider()

    dataset_name = "karachi_property_prices_dataset_v5.csv"

    # Load & train model with progress status
    try:
        with st.spinner("⚡ Loading dataset & initializing ML model..."):
            model, encoders, test_score = train_real_estate_model(dataset_name)
        st.caption(f"✅ Model Active | Test Accuracy (R² Score): **{test_score:.2f}**")
    except FileNotFoundError:
        st.error(f"❌ Dataset file `{dataset_name}` not found in the directory!")
        st.stop()

    st.subheader("📍 Property Details")

    # Layout using columns for clean UI
    col1, col2 = st.columns(2)

    with col1:
        selected_area = st.selectbox("Select Area:", encoders["Area"].classes_)
        selected_tier = st.selectbox("Location Tier:", encoders["Location_Tier"].classes_)
        selected_type = st.selectbox("Property Type:", encoders["Property_Type"].classes_)

    with col2:
        size_sq_yard = st.number_input("Size in Square Yards:", min_value=10.0, max_value=5000.0, value=120.0, step=10.0)
        selected_struct = st.selectbox("Structure Detail:", encoders["Structure_Detail"].classes_)
        selected_feature = st.selectbox("Property Feature:", encoders["Property_Feature"].classes_)

    st.divider()

    # Prediction Action
    if st.button("🚀 Calculate Estimated Price", type="primary", use_container_width=True):
        # Transform inputs
        encoded_area = encoders["Area"].transform([selected_area])[0]
        encoded_tier = encoders["Location_Tier"].transform([selected_tier])[0]
        encoded_type = encoders["Property_Type"].transform([selected_type])[0]
        encoded_struct = encoders["Structure_Detail"].transform([selected_struct])[0]
        encoded_feature = encoders["Property_Feature"].transform([selected_feature])[0]

        user_features = [
            encoded_area,
            encoded_tier,
            encoded_type,
            size_sq_yard,
            encoded_struct,
            encoded_feature,
        ]

        # Predictions
        current_price_pred = model.predict([user_features])[0]
        annual_growth_rate = 0.12
        future_price_pred = current_price_pred * ((1 + annual_growth_rate) ** 5)

        current_words = format_pkr_words(current_price_pred)
        future_words = format_pkr_words(future_price_pred)

        # Output Presentation
        st.subheader("📊 Price Prediction Report")

        res_col1, res_col2 = st.columns(2)

        with res_col1:
            st.metric(
                label="💰 Current Valuation",
                value=f"{current_words} PKR",
                help=f"Exact Value: PKR {current_price_pred:,.2f}"
            )
            st.caption(f"**Exact:** PKR {current_price_pred:,.2f}")

        with res_col2:
            st.metric(
                label="📈 Est. 5-Yr Valuation (12% CAGR)",
                value=f"{future_words} PKR",
                delta=f"+{((future_price_pred - current_price_pred)/current_price_pred)*100:.1f}%",
                help=f"Exact Value: PKR {future_price_pred:,.2f}"
            )
            st.caption(f"**Exact:** PKR {future_price_pred:,.2f}")

        st.info("💡 *Note: 5-year valuation assumes a 12% average annual compounding growth rate.*")

if __name__ == "__main__":
    main()
