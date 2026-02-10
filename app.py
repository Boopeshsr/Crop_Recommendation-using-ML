import streamlit as st
import pickle
import numpy as np
import pandas as pd

with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/2942/2942781.png", width=100)
    st.header("About the Tech")
    st.write("**Model:** Random Forest Classifier")
    st.write("**Accuracy:** ~99%")
    st.write("**Exchange:** RESTful Data Flow")

# Load the model
model = pickle.load(open('model.pkl', 'rb'))

# Season and Productivity Data
crop_info = {
    'rice': {'season': 'Kharif (Rainy)', 'tip': 'Requires standing water; ensure good drainage.'},
    'maize': {'season': 'Kharif/Summer', 'tip': 'High nitrogen requirement for better yield.'},
    'chickpea': {'season': 'Rabi (Winter)', 'tip': 'Requires cool weather and low humidity.'},
    'kidneybeans': {'season': 'Kharif', 'tip': 'Keep soil moist but not waterlogged.'},
    'pigeonpeas': {'season': 'Kharif', 'tip': 'Very drought tolerant; avoid excess water.'},
    'mothbeans': {'season': 'Kharif', 'tip': 'Grows well in sandy soils.'},
    'mungbean': {'season': 'Summer/Kharif', 'tip': 'Short duration crop; good for rotation.'},
    'blackgram': {'season': 'Kharif', 'tip': 'Rich in phosphoric acid.'},
    'lentil': {'season': 'Rabi', 'tip': 'Excellent for soil fertility restoration.'},
    'pomegranate': {'season': 'All Season', 'tip': 'Requires well-drained loamy soil.'},
    'banana': {'season': 'All Season', 'tip': 'High potassium and moisture needed.'},
    'mango': {'season': 'Summer', 'tip': 'Requires distinct dry season for flowering.'},
    'grapes': {'season': 'Rabi', 'tip': 'Pruning is key to high productivity.'},
    'watermelon': {'season': 'Summer', 'tip': 'Needs high temperature and sandy soil.'},
    'muskmelon': {'season': 'Summer', 'tip': 'Pollination is critical for fruit set.'},
    'apple': {'season': 'Rabi/Cold', 'tip': 'Needs chilling hours for good fruit.'},
    'orange': {'season': 'Rabi', 'tip': 'Sensitive to high salt in soil.'},
    'papaya': {'season': 'All Season', 'tip': 'Fast-growing; needs constant nutrients.'},
    'coconut': {'season': 'All Season', 'tip': 'Salt-tolerant; needs high humidity.'},
    'cotton': {'season': 'Kharif', 'tip': 'Needs deep soil and high temperature.'},
    'jute': {'season': 'Kharif', 'tip': 'Requires high rainfall and humidity.'},
    'coffee': {'season': 'All Season', 'tip': 'Needs shade and rich organic soil.'}
}

# --- PAGE CONFIG ---
st.set_page_config(page_title="Agri-Smart Recommender", page_icon="🚜", layout="wide")

# --- CUSTOM CSS ---
st.markdown("""
    <style>
    /* Main background color */
    .main { 
        background-color: #f5f7f9; 
    }
    
    /* Custom style for the button */
    .stButton>button {
        width: 100%;
        border-radius: 10px;
        height: 3.5em;
        background-color: #2e7d32;
        color: white;
        font-weight: bold;
        font-size: 18px;
        border: none;
        transition: 0.3s;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }
    .stButton>button:hover { 
        background-color: #1b5e20; 
        color: white; 
        transform: translateY(-2px);
        box-shadow: 0 6px 12px rgba(0,0,0,0.15);
    }
    
    /* Prediction Card styling */
    .prediction-card {
        padding: 40px;
        border-radius: 15px;
        background-color: white;
        box-shadow: 0 10px 25px rgba(0,0,0,0.05);
        text-align: center;
        border-top: 10px solid #2e7d32;
        margin-top: 20px;
    }

    /* Hero Banner styling */
    .hero-section {
        background-image: linear-gradient(rgba(0,0,0,0.5), rgba(0,0,0,0.5)), 
                          url('https://images.unsplash.com/photo-1500382017468-9049fed747ef?auto=format&fit=crop&w=1600&q=80');
        background-size: cover;
        background-position: center;
        padding: 60px;
        border-radius: 15px;
        text-align: center;
        margin-bottom: 25px;
        color: white;
    }
    </style>
    """, unsafe_allow_html=True)

# --- HEADER (REPLACED st.title) ---
st.markdown("""
    <div class="hero-section">
        <h1 style="font-size: 45px; margin: 0; text-shadow: 2px 2px 4px rgba(0,0,0,0.7);">
             Precision Agriculture Decision Support
        </h1>
        <p style="font-size: 18px; opacity: 0.9; text-shadow: 1px 1px 3px rgba(0,0,0,0.7);">
            Optimizing Crop Yield through Environmental Intelligence
        </p>
    </div>
    """, unsafe_allow_html=True)

# --- LAYOUT: INPUTS ---
with st.container():
    st.subheader("📍 Input Environmental Factors")
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("**Soil Nutrients**")
        n = st.slider("Nitrogen (N)", 0, 150, 70)
        p = st.slider("Phosphorus (P)", 0, 150, 50)
        k = st.slider("Potassium (K)", 0, 250, 40)
    
    with col2:
        st.markdown("**Climate Factors**")
        temp = st.number_input("Temperature (°C)", 0.0, 50.0, 25.0)
        hum = st.number_input("Humidity (%)", 0.0, 100.0, 60.0)
        rain = st.number_input("Rainfall (mm)", 0.0, 500.0, 150.0)
        
    with col3:
        st.markdown("**Soil Chemistry**")
        ph = st.select_slider("Soil pH Level", options=np.arange(0, 14.5, 0.5).tolist(), value=6.5)
        st.info("💡 pH 6-7 is ideal for most crops.")

# --- PREDICTION LOGIC ---
st.markdown("<br>", unsafe_allow_html=True)
if st.button("RUN CROP ANALYSIS"):
    # The keys here MUST match the error message's 'Feature names seen at fit time'
    feature_dict = {
        'Nitrogen': [n],
        'phosphorus': [p],
        'potassium': [k],
        'temperature': [temp],
        'humidity': [hum],
        'ph': [ph],
        'rainfall': [rain]
    }
    
    input_df = pd.DataFrame(feature_dict)
    
    # Now the model will recognize the columns correctly
    prediction = model.predict(input_df)[0].lower()
    
    
    # 1. Get the crop data from your dictionary
    crop_data = crop_info.get(prediction, {})
    
    # 2. Use .get() with defaults so it never crashes if a key is missing
    icon = crop_data.get('icon', '🌱')  # Defaults to a sprout if no icon found
    color = crop_data.get('color', '#2e7d32') # Defaults to green
    season = crop_data.get('season', 'General/Year-round')
    tip = crop_data.get('tip', 'Follow standard organic farming practices.')

    # --- DISPLAY RESULT AS A CARD ---
    st.markdown(f"""
        <div class="prediction-card">
            <h1 style='font-size: 80px;'>{icon}</h1>
            <h2 style='color: {color};'>Recommended: {prediction.upper()}</h2>
            <p style='font-size: 20px;'><b>Best Season:</b> {season}</p>
            <p style='font-style: italic;'><b>Pro Tip:</b> {tip}</p>
        </div>
    """, unsafe_allow_html=True)
    
    st.balloons()