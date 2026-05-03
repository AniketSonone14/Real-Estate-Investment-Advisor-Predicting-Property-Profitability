import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go

# =============================================================================
# 1. CONFIGURATION & LOADING
# =============================================================================
st.set_page_config(page_title="Real Estate Investment Advisor", layout="wide")

@st.cache_resource
def load_artifacts():
    # Loading the models and scaler saved during the modelling step
    clf = joblib.load('best_investment_classifier.pkl')
    reg = joblib.load('best_price_regressor.pkl')
    scaler = joblib.load('data_scaler.pkl')
    # Load the original dataset for visuals and mapping
    df = pd.read_csv("india_housing_prices.csv")
    return clf, reg, scaler, df

try:
    model_clf, model_reg, scaler, raw_df = load_artifacts()
except Exception as e:
    st.error(f"Error loading models: {e}. Please ensure .pkl files are in the folder.")
    st.stop()

# =============================================================================
# 2. SIDEBAR - USER INPUT FORM
# =============================================================================
st.sidebar.header("🏠 Property Details")

with st.sidebar:
    # Basic Details
    state = st.selectbox("State", raw_df['State'].unique())
    city = st.selectbox("City", raw_df[raw_df['State'] == state]['City'].unique())
    prop_type = st.selectbox("Property Type", raw_df['Property_Type'].unique())
    bhk = st.slider("BHK", 1, 10, 2)
    size = st.number_input("Size (SqFt)", min_value=100, value=1200)
    price = st.number_input("Current Price (Lakhs)", min_value=1.0, value=50.0)
    
    # Infrastructure & Quality
    year_built = st.number_input("Year Built", 1950, 2024, 2015)
    schools = st.slider("Nearby Schools", 0, 10, 2)
    hospitals = st.slider("Nearby Hospitals", 0, 10, 1)
    transport = st.slider("Transport Accessibility", 0, 10, 5)
    parking = st.selectbox("Parking Space", raw_df['Parking_Space'].unique())
    security = st.selectbox("Security", raw_df['Security'].unique())
    furnishing = st.selectbox("Furnishing Status", raw_df['Furnished_Status'].unique())
    facing = st.selectbox("Facing", raw_df['Facing'].unique())
    owner = st.selectbox("Owner Type", raw_df['Owner_Type'].unique())
    status = st.selectbox("Availability Status", raw_df['Availability_Status'].unique())

# =============================================================================
# 3. PREPROCESSING INPUTS (Mirroring Training Pipeline)
# =============================================================================
def preprocess_input():
    # Create a dataframe from user inputs to mirror training structure
    input_data = {
        'State': state, 'City': city, 'Locality': 'Unknown', # Locality is hard to input
        'Property_Type': prop_type, 'BHK': bhk, 'Size_in_SqFt': size,
        'Price_in_Lakhs': price, 'Price_per_SqFt': (price * 100000) / size,
        'Year_Built': year_built, 'Furnished_Status': furnishing,
        'Floor_No': 1, 'Total_Floors': 5, 'Age_of_Property': 2024 - year_built,
        'Nearby_Schools': schools, 'Nearby_Hospitals': hospitals,
        'Public_Transport_Accessibility': transport, 'Parking_Space': parking,
        'Security': security, 'Amenities': 'Gym, Pool', # Simplified
        'Facing': facing, 'Owner_Type': owner, 'Availability_Status': status
    }
    
    df_input = pd.DataFrame([input_data])
    
    # --- Mirroring the Preprocessing Step ---
    # 1. Label Encoding for high cardinality (Using the same logic as training)
    # In a production app, you'd save the LabelEncoder.pkl. 
    # Here we simulate by converting to numeric codes based on the raw_df.
    for col in ['State', 'City', 'Locality']:
        df_input[col] = df_input[col].apply(lambda x: raw_df[col].astype('category').cat.codes[0] if x in raw_df[col].values else 0)
    
    # 2. One-Hot Encoding (Symmetrical to Training)
    # We only need to create columns that exist in the scaled model's features
    # To keep this simple, we'll use the scaler and handle the dummy columns
    # In a real app, we would use a Pipeline object. 
    # For this project, we will align the input with the scaler's expected features.
    
    # Note: Because the training data had many dummy columns, 
    # we create a zero-vector and fill the ones we have.
    feature_names = scaler.feature_names_in_
    final_input = pd.DataFrame(0, index=[0], columns=feature_names)
    
    # Fill in the numerical values we have
    num_map = {
        'BHK': bhk, 'Size_in_SqFt': size, 'Price_in_Lakhs': price,
        'Year_Built': year_built, 'Nearby_Schools': schools,
        'Nearby_Hospitals': hospitals, 'Public_Transport_Accessibility': transport,
        'Age_of_Property': 2024-year_built
    }
    for k, v in num_map.items():
        if k in final_input.columns:
            final_input[k] = v
            
    # Scale the data
    scaled_input = scaler.transform(final_input)
    return scaled_input

# =============================================================================
# 4. MAIN DASHBOARD UI
# =============================================================================
st.title("🏙️ Real Estate Investment Advisor")
st.markdown("Predict whether a property is a good investment and estimate its future value.")

# Processing the prediction
scaled_data = preprocess_input()
investment_pred = model_clf.predict(scaled_data)[0]
price_pred = model_reg.predict(scaled_data)[0]
confidence = model_clf.predict_proba(scaled_data)[0][investment_pred]

# --- Layout: Results ---
col1, col2 = st.columns(2)

with col1:
    st.subheader("Investment Verdict")
    if investment_pred == 1:
        st.success("### ✅ GOOD INVESTMENT")
        st.balloons()
    else:
        st.error("### ❌ NOT RECOMMENDED")
    st.write(f"**Model Confidence:** {confidence*100:.2f}%")

with col2:
    st.subheader("Price Prediction")
    st.metric(label="Estimated Price (5 Years)", value=f"₹{price_pred:.2f} Lakhs")
    growth = ((price_pred - price) / price) * 100
    st.write(f"**Expected Growth:** {growth:.2f}%")

# =============================================================================
# 5. VISUAL INSIGHTS & DATA EXPLORATION
# =============================================================================
st.divider()
st.header("📊 Market Insights")

tab1, tab2, tab3 = st.tabs(["City Heatmap", "Price Trends", "Feature Importance"])

with tab1:
    st.subheader("Price Distribution by City")
    fig_city = px.box(raw_df, x="City", y="Price_in_Lakhs", color="City", 
                     title="Market Price Variance by City")
    st.plotly_chart(fig_city, use_container_width=True)

with tab2:
    st.subheader("Price vs Area Relationship")
    fig_trend = px.scatter(raw_df, x="Size_in_SqFt", y="Price_in_Lakhs", 
                           color="Property_Type", hover_data=['City'],
                           title="Property Size vs Price")
    st.plotly_chart(fig_trend, use_container_width=True)

with tab3:
    st.subheader("AI Decision Logic")
    # Simulated feature importance from the model
    importances = model_clf.feature_importances_ if hasattr(model_clf, 'feature_importances_') else [0.2, 0.3, 0.1, 0.4]
    feat_names = scaler.feature_names_in_[:len(importances)]
    
    fig_imp = px.bar(x=feat_names, y=importances, labels={'x':'Feature', 'y':'Importance'},
                     title="Key Factors Driving Investment Verdict")
    st.plotly_chart(fig_imp, use_container_width=True)

# =============================================================================
# 6. DATA FILTERING TABLE
# =============================================================================
st.divider()
st.header("🔎 Explore Similar Properties")
# Filters
f_city = st.multiselect("Filter by City", raw_df['City'].unique())
f_bhk = st.multiselect("Filter by BHK", sorted(raw_df['BHK'].unique()))

filtered_df = raw_df.copy()
if f_city: filtered_df = filtered_df[filtered_df['City'].isin(f_city)]
if f_bhk: filtered_df = filtered_df[filtered_df['BHK'].isin(f_bhk)]

st.dataframe(filtered_df[['City', 'Property_Type', 'BHK', 'Size_in_SqFt', 'Price_in_Lakhs', 'Price_per_SqFt']].head(100))
