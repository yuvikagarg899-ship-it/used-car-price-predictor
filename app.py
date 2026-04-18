import streamlit as st
import pandas as pd
import numpy as np
import pickle

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Used Car Price Predictor",
    page_icon="🚗",
    layout="centered",
)

# ── CSS ───────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .stApp { background-color: #0f172a; color: #e2e8f0; }
    section[data-testid="stSidebar"] { background-color: #1e293b; }

    .card {
        background: #1e293b;
        border-radius: 16px;
        padding: 24px 28px;
        margin-bottom: 18px;
        border: 1px solid #334155;
    }
    .section-title {
        font-size: 0.78rem;
        font-weight: 700;
        letter-spacing: 0.12em;
        text-transform: uppercase;
        color: #94a3b8;
        margin-bottom: 14px;
    }
    .hero {
        background: linear-gradient(135deg, #1e40af 0%, #7c3aed 100%);
        border-radius: 20px;
        padding: 34px 28px;
        margin-bottom: 24px;
        text-align: center;
    }
    .hero h1 { color: #fff; font-size: 2.1rem; font-weight: 800; margin: 0; }
    .hero p  { color: #bfdbfe; font-size: 1rem; margin-top: 8px; margin-bottom: 0; }

    /* Auto-filled spec badge */
    .spec-badge {
        display: inline-block;
        background: #172554;
        color: #93c5fd;
        border: 1px solid #1d4ed8;
        padding: 2px 10px;
        border-radius: 999px;
        font-size: 0.72rem;
        font-weight: 600;
        margin-left: 6px;
        vertical-align: middle;
    }
    .override-badge {
        display: inline-block;
        background: #431407;
        color: #fdba74;
        border: 1px solid #c2410c;
        padding: 2px 10px;
        border-radius: 999px;
        font-size: 0.72rem;
        font-weight: 600;
        margin-left: 6px;
        vertical-align: middle;
    }

    /* Price result */
    .price-box {
        background: linear-gradient(135deg, #065f46 0%, #064e3b 100%);
        border-radius: 16px;
        padding: 28px;
        text-align: center;
        border: 1px solid #059669;
        margin-top: 8px;
    }
    .price-label { color: #6ee7b7; font-size: 0.85rem; font-weight: 600; letter-spacing: 0.1em; text-transform: uppercase; }
    .price-value { color: #fff; font-size: 2.8rem; font-weight: 900; margin: 8px 0 4px; }
    .price-sub   { color: #a7f3d0; font-size: 0.88rem; }
    .model-badge {
        display: inline-block;
        background: #312e81;
        color: #c7d2fe;
        padding: 4px 14px;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        margin-top: 12px;
    }

    label { color: #e2e8f0 !important; font-size: 0.88rem !important; }

    /* Disabled input styling — show it's locked */
    div[data-testid="stNumberInput"] input:disabled,
    div[data-testid="stSelectbox"] div[aria-disabled="true"] {
        opacity: 0.55;
        cursor: not-allowed;
    }
</style>
""", unsafe_allow_html=True)

# ── Load artifacts ────────────────────────────────────────────────────────────
@st.cache_resource
def load_artifacts():
    le      = pickle.load(open("le_fitted.pkl",      "rb"))
    ohe     = pickle.load(open("ohe_fitted.pkl",     "rb"))
    scaler  = pickle.load(open("scaler_fitted.pkl",  "rb"))
    base    = pickle.load(open("rf_base_model.pkl",  "rb"))
    tuned   = pickle.load(open("rf_tuned_model.pkl", "rb"))
    return le, ohe, scaler, base, tuned

le, ohe, scaler, rf_base, rf_tuned = load_artifacts()

OHE_COLS = ["seller_type", "fuel_type", "transmission_type"]
NUM_COLS  = ["model", "vehicle_age", "km_driven", "mileage", "engine", "max_power", "seats"]

# ── Model-level spec lookup (median/mode per brand+model from training data) ──
MODEL_SPECS = {"Audi||A4": {"engine": 1968, "max_power": 167.6, "seats": 5, "fuel_type": "Diesel", "transmission_type": "Automatic", "mileage": 17.1}, "Audi||A6": {"engine": 1968, "max_power": 174.3, "seats": 5, "fuel_type": "Diesel", "transmission_type": "Automatic", "mileage": 17.7}, "Audi||A8": {"engine": 2967, "max_power": 246.7, "seats": 5, "fuel_type": "Diesel", "transmission_type": "Automatic", "mileage": 11.8}, "Audi||Q7": {"engine": 2967, "max_power": 241.4, "seats": 7, "fuel_type": "Diesel", "transmission_type": "Automatic", "mileage": 12.1}, "BMW||3": {"engine": 1995, "max_power": 184.0, "seats": 5, "fuel_type": "Diesel", "transmission_type": "Automatic", "mileage": 18.9}, "BMW||5": {"engine": 1995, "max_power": 190.0, "seats": 5, "fuel_type": "Diesel", "transmission_type": "Automatic", "mileage": 18.1}, "BMW||6": {"engine": 2993, "max_power": 261.4, "seats": 4, "fuel_type": "Diesel", "transmission_type": "Automatic", "mileage": 14.3}, "BMW||7": {"engine": 2993, "max_power": 258.0, "seats": 5, "fuel_type": "Diesel", "transmission_type": "Automatic", "mileage": 16.5}, "BMW||X1": {"engine": 1995, "max_power": 188.0, "seats": 5, "fuel_type": "Diesel", "transmission_type": "Automatic", "mileage": 19.6}, "BMW||X3": {"engine": 1995, "max_power": 184.0, "seats": 5, "fuel_type": "Diesel", "transmission_type": "Automatic", "mileage": 16.1}, "BMW||X4": {"engine": 1995, "max_power": 190.0, "seats": 5, "fuel_type": "Diesel", "transmission_type": "Automatic", "mileage": 16.8}, "BMW||X5": {"engine": 2993, "max_power": 258.0, "seats": 5, "fuel_type": "Diesel", "transmission_type": "Automatic", "mileage": 15.3}, "BMW||Z4": {"engine": 2979, "max_power": 303.9, "seats": 2, "fuel_type": "Petrol", "transmission_type": "Automatic", "mileage": 10.4}, "Bentley||Continental": {"engine": 5998, "max_power": 600.0, "seats": 4, "fuel_type": "Petrol", "transmission_type": "Automatic", "mileage": 8.6}, "Datsun||GO": {"engine": 1198, "max_power": 67.0, "seats": 7, "fuel_type": "Petrol", "transmission_type": "Manual", "mileage": 19.8}, "Datsun||RediGO": {"engine": 799, "max_power": 53.6, "seats": 5, "fuel_type": "Petrol", "transmission_type": "Manual", "mileage": 22.7}, "Datsun||redi-GO": {"engine": 799, "max_power": 60.3, "seats": 5, "fuel_type": "Petrol", "transmission_type": "Manual", "mileage": 21.2}, "Ferrari||GTC4Lusso": {"engine": 3855, "max_power": 601.0, "seats": 4, "fuel_type": "Petrol", "transmission_type": "Automatic", "mileage": 4.0}, "Force||Gurkha": {"engine": 2596, "max_power": 80.8, "seats": 5, "fuel_type": "Diesel", "transmission_type": "Manual", "mileage": 17.0}, "Ford||Aspire": {"engine": 1498, "max_power": 99.0, "seats": 5, "fuel_type": "Diesel", "transmission_type": "Manual", "mileage": 25.8}, "Ford||Ecosport": {"engine": 1498, "max_power": 99.0, "seats": 5, "fuel_type": "Diesel", "transmission_type": "Manual", "mileage": 22.7}, "Ford||Endeavour": {"engine": 3198, "max_power": 197.0, "seats": 7, "fuel_type": "Diesel", "transmission_type": "Automatic", "mileage": 10.9}, "Ford||Figo": {"engine": 1399, "max_power": 68.0, "seats": 5, "fuel_type": "Diesel", "transmission_type": "Manual", "mileage": 20.0}, "Ford||Freestyle": {"engine": 1194, "max_power": 94.7, "seats": 5, "fuel_type": "Petrol", "transmission_type": "Manual", "mileage": 19.0}, "Honda||Amaze": {"engine": 1498, "max_power": 88.8, "seats": 5, "fuel_type": "Petrol", "transmission_type": "Manual", "mileage": 19.5}, "Honda||CR": {"engine": 2354, "max_power": 187.4, "seats": 5, "fuel_type": "Petrol", "transmission_type": "Automatic", "mileage": 12.0}, "Honda||CR-V": {"engine": 2354, "max_power": 152.0, "seats": 5, "fuel_type": "Petrol", "transmission_type": "Automatic", "mileage": 12.0}, "Honda||City": {"engine": 1497, "max_power": 117.3, "seats": 5, "fuel_type": "Petrol", "transmission_type": "Manual", "mileage": 17.7}, "Honda||Civic": {"engine": 1799, "max_power": 130.0, "seats": 5, "fuel_type": "Petrol", "transmission_type": "Manual", "mileage": 13.5}, "Honda||Jazz": {"engine": 1199, "max_power": 88.7, "seats": 5, "fuel_type": "Petrol", "transmission_type": "Manual", "mileage": 18.7}, "Honda||WR-V": {"engine": 1498, "max_power": 98.6, "seats": 5, "fuel_type": "Diesel", "transmission_type": "Manual", "mileage": 25.5}, "Hyundai||Aura": {"engine": 1197, "max_power": 81.9, "seats": 5, "fuel_type": "Petrol", "transmission_type": "Manual", "mileage": 20.5}, "Hyundai||Creta": {"engine": 1582, "max_power": 121.3, "seats": 5, "fuel_type": "Diesel", "transmission_type": "Manual", "mileage": 19.7}, "Hyundai||Elantra": {"engine": 1582, "max_power": 126.2, "seats": 5, "fuel_type": "Diesel", "transmission_type": "Automatic", "mileage": 16.3}, "Hyundai||Grand": {"engine": 1197, "max_power": 81.9, "seats": 5, "fuel_type": "Petrol", "transmission_type": "Manual", "mileage": 18.9}, "Hyundai||Santro": {"engine": 1086, "max_power": 62.1, "seats": 5, "fuel_type": "Petrol", "transmission_type": "Manual", "mileage": 17.9}, "Hyundai||Tucson": {"engine": 1995, "max_power": 182.5, "seats": 5, "fuel_type": "Diesel", "transmission_type": "Automatic", "mileage": 16.4}, "Hyundai||Venue": {"engine": 998, "max_power": 118.3, "seats": 5, "fuel_type": "Petrol", "transmission_type": "Manual", "mileage": 18.3}, "Hyundai||Verna": {"engine": 1582, "max_power": 121.4, "seats": 5, "fuel_type": "Diesel", "transmission_type": "Manual", "mileage": 19.1}, "Hyundai||i10": {"engine": 1197, "max_power": 78.9, "seats": 5, "fuel_type": "Petrol", "transmission_type": "Manual", "mileage": 20.4}, "Hyundai||i20": {"engine": 1197, "max_power": 81.9, "seats": 5, "fuel_type": "Petrol", "transmission_type": "Manual", "mileage": 18.6}, "ISUZU||MUX": {"engine": 2999, "max_power": 175.0, "seats": 7, "fuel_type": "Diesel", "transmission_type": "Automatic", "mileage": 13.8}, "Isuzu||D-Max": {"engine": 2499, "max_power": 134.0, "seats": 5, "fuel_type": "Diesel", "transmission_type": "Manual", "mileage": 12.4}, "Isuzu||MUX": {"engine": 2999, "max_power": 174.6, "seats": 7, "fuel_type": "Diesel", "transmission_type": "Automatic", "mileage": 13.8}, "Jaguar||F-PACE": {"engine": 1999, "max_power": 177.0, "seats": 5, "fuel_type": "Diesel", "transmission_type": "Automatic", "mileage": 16.4}, "Jaguar||XE": {"engine": 1999, "max_power": 177.0, "seats": 5, "fuel_type": "Diesel", "transmission_type": "Automatic", "mileage": 13.6}, "Jaguar||XF": {"engine": 2179, "max_power": 187.7, "seats": 5, "fuel_type": "Diesel", "transmission_type": "Automatic", "mileage": 16.4}, "Jeep||Compass": {"engine": 1956, "max_power": 170.0, "seats": 5, "fuel_type": "Diesel", "transmission_type": "Manual", "mileage": 17.1}, "Jeep||Wrangler": {"engine": 3604, "max_power": 280.0, "seats": 5, "fuel_type": "Petrol", "transmission_type": "Automatic", "mileage": 9.5}, "Kia||Carnival": {"engine": 2199, "max_power": 197.2, "seats": 7, "fuel_type": "Diesel", "transmission_type": "Automatic", "mileage": 14.1}, "Kia||Seltos": {"engine": 1493, "max_power": 113.4, "seats": 5, "fuel_type": "Petrol", "transmission_type": "Manual", "mileage": 16.8}, "Land Rover||Rover": {"engine": 2179, "max_power": 187.7, "seats": 5, "fuel_type": "Diesel", "transmission_type": "Automatic", "mileage": 12.7}, "Lexus||ES": {"engine": 2487, "max_power": 214.6, "seats": 5, "fuel_type": "Petrol", "transmission_type": "Automatic", "mileage": 22.4}, "Lexus||NX": {"engine": 2499, "max_power": 194.3, "seats": 5, "fuel_type": "Petrol", "transmission_type": "Automatic", "mileage": 18.3}, "Lexus||RX": {"engine": 3456, "max_power": 258.9, "seats": 5, "fuel_type": "Petrol", "transmission_type": "Automatic", "mileage": 18.8}, "MG||Hector": {"engine": 1451, "max_power": 141.0, "seats": 5, "fuel_type": "Petrol", "transmission_type": "Manual", "mileage": 15.8}, "Mahindra||Alturas": {"engine": 2157, "max_power": 178.5, "seats": 7, "fuel_type": "Diesel", "transmission_type": "Automatic", "mileage": 12.1}, "Mahindra||Bolero": {"engine": 2523, "max_power": 63.0, "seats": 7, "fuel_type": "Diesel", "transmission_type": "Manual", "mileage": 16.0}, "Mahindra||KUV": {"engine": 1198, "max_power": 79.5, "seats": 6, "fuel_type": "Diesel", "transmission_type": "Manual", "mileage": 21.7}, "Mahindra||KUV100": {"engine": 1198, "max_power": 77.0, "seats": 6, "fuel_type": "Diesel", "transmission_type": "Manual", "mileage": 25.3}, "Mahindra||Marazzo": {"engine": 1497, "max_power": 121.0, "seats": 7, "fuel_type": "Diesel", "transmission_type": "Manual", "mileage": 17.3}, "Mahindra||Scorpio": {"engine": 2179, "max_power": 120.0, "seats": 7, "fuel_type": "Diesel", "transmission_type": "Manual", "mileage": 15.4}, "Mahindra||Thar": {"engine": 2498, "max_power": 105.0, "seats": 6, "fuel_type": "Diesel", "transmission_type": "Manual", "mileage": 16.6}, "Mahindra||XUV300": {"engine": 1197, "max_power": 110.0, "seats": 5, "fuel_type": "Petrol", "transmission_type": "Manual", "mileage": 17.0}, "Mahindra||XUV500": {"engine": 2179, "max_power": 140.0, "seats": 7, "fuel_type": "Diesel", "transmission_type": "Manual", "mileage": 15.1}, "Maruti||Alto": {"engine": 796, "max_power": 47.3, "seats": 5, "fuel_type": "Petrol", "transmission_type": "Manual", "mileage": 22.7}, "Maruti||Baleno": {"engine": 1197, "max_power": 83.1, "seats": 5, "fuel_type": "Petrol", "transmission_type": "Manual", "mileage": 21.4}, "Maruti||Celerio": {"engine": 998, "max_power": 67.0, "seats": 5, "fuel_type": "Petrol", "transmission_type": "Manual", "mileage": 23.1}, "Maruti||Ciaz": {"engine": 1248, "max_power": 89.8, "seats": 5, "fuel_type": "Diesel", "transmission_type": "Manual", "mileage": 26.2}, "Maruti||Dzire LXI": {"engine": 1197, "max_power": 88.5, "seats": 5, "fuel_type": "Petrol", "transmission_type": "Manual", "mileage": 23.3}, "Maruti||Dzire VXI": {"engine": 1197, "max_power": 88.5, "seats": 5, "fuel_type": "Petrol", "transmission_type": "Manual", "mileage": 23.3}, "Maruti||Dzire ZXI": {"engine": 1197, "max_power": 88.5, "seats": 5, "fuel_type": "Petrol", "transmission_type": "Manual", "mileage": 23.3}, "Maruti||Eeco": {"engine": 1196, "max_power": 73.0, "seats": 5, "fuel_type": "Petrol", "transmission_type": "Manual", "mileage": 15.4}, "Maruti||Ertiga": {"engine": 1248, "max_power": 88.8, "seats": 7, "fuel_type": "Diesel", "transmission_type": "Manual", "mileage": 20.8}, "Maruti||Ignis": {"engine": 1197, "max_power": 81.8, "seats": 5, "fuel_type": "Petrol", "transmission_type": "Manual", "mileage": 20.9}, "Maruti||S-Presso": {"engine": 998, "max_power": 67.0, "seats": 5, "fuel_type": "Petrol", "transmission_type": "Manual", "mileage": 21.7}, "Maruti||Swift": {"engine": 1248, "max_power": 74.0, "seats": 5, "fuel_type": "Diesel", "transmission_type": "Manual", "mileage": 22.9}, "Maruti||Swift Dzire": {"engine": 1248, "max_power": 74.0, "seats": 5, "fuel_type": "Diesel", "transmission_type": "Manual", "mileage": 21.2}, "Maruti||Vitara": {"engine": 1248, "max_power": 88.5, "seats": 5, "fuel_type": "Diesel", "transmission_type": "Manual", "mileage": 24.3}, "Maruti||Wagon R": {"engine": 998, "max_power": 67.0, "seats": 5, "fuel_type": "Petrol", "transmission_type": "Manual", "mileage": 20.5}, "Maruti||XL6": {"engine": 1462, "max_power": 103.2, "seats": 6, "fuel_type": "Petrol", "transmission_type": "Manual", "mileage": 19.0}, "Maserati||Ghibli": {"engine": 2987, "max_power": 271.0, "seats": 5, "fuel_type": "Diesel", "transmission_type": "Automatic", "mileage": 20.4}, "Maserati||Quattroporte": {"engine": 2987, "max_power": 270.9, "seats": 5, "fuel_type": "Diesel", "transmission_type": "Automatic", "mileage": 19.2}, "Mercedes-AMG||C": {"engine": 2996, "max_power": 362.1, "seats": 5, "fuel_type": "Petrol", "transmission_type": "Automatic", "mileage": 11.9}, "Mercedes-Benz||C-Class": {"engine": 2143, "max_power": 170.0, "seats": 5, "fuel_type": "Diesel", "transmission_type": "Automatic", "mileage": 14.8}, "Mercedes-Benz||CLS": {"engine": 2143, "max_power": 204.0, "seats": 4, "fuel_type": "Diesel", "transmission_type": "Automatic", "mileage": 19.4}, "Mercedes-Benz||E-Class": {"engine": 2143, "max_power": 203.0, "seats": 5, "fuel_type": "Diesel", "transmission_type": "Automatic", "mileage": 13.0}, "Mercedes-Benz||GL-Class": {"engine": 2987, "max_power": 245.0, "seats": 7, "fuel_type": "Diesel", "transmission_type": "Automatic", "mileage": 11.5}, "Mercedes-Benz||GLS": {"engine": 2987, "max_power": 258.0, "seats": 7, "fuel_type": "Diesel", "transmission_type": "Automatic", "mileage": 11.0}, "Mercedes-Benz||S-Class": {"engine": 2987, "max_power": 282.0, "seats": 5, "fuel_type": "Diesel", "transmission_type": "Automatic", "mileage": 13.5}, "Mini||Cooper": {"engine": 1998, "max_power": 181.0, "seats": 5, "fuel_type": "Petrol", "transmission_type": "Automatic", "mileage": 17.3}, "Nissan||Kicks": {"engine": 1461, "max_power": 108.0, "seats": 5, "fuel_type": "Diesel", "transmission_type": "Manual", "mileage": 16.8}, "Nissan||X-Trail": {"engine": 1995, "max_power": 147.6, "seats": 5, "fuel_type": "Diesel", "transmission_type": "Manual", "mileage": 14.4}, "Porsche||Cayenne": {"engine": 2967, "max_power": 240.0, "seats": 5, "fuel_type": "Diesel", "transmission_type": "Automatic", "mileage": 14.7}, "Porsche||Macan": {"engine": 1984, "max_power": 250.5, "seats": 5, "fuel_type": "Petrol", "transmission_type": "Automatic", "mileage": 13.6}, "Porsche||Panamera": {"engine": 4806, "max_power": 394.3, "seats": 4, "fuel_type": "Diesel", "transmission_type": "Automatic", "mileage": 7.5}, "Renault||Duster": {"engine": 1461, "max_power": 83.8, "seats": 5, "fuel_type": "Diesel", "transmission_type": "Manual", "mileage": 19.9}, "Renault||KWID": {"engine": 999, "max_power": 67.0, "seats": 5, "fuel_type": "Petrol", "transmission_type": "Manual", "mileage": 24.0}, "Renault||Triber": {"engine": 999, "max_power": 72.0, "seats": 7, "fuel_type": "Petrol", "transmission_type": "Manual", "mileage": 20.0}, "Rolls-Royce||Ghost": {"engine": 6592, "max_power": 563.0, "seats": 4, "fuel_type": "Petrol", "transmission_type": "Automatic", "mileage": 10.2}, "Skoda||Octavia": {"engine": 1968, "max_power": 141.0, "seats": 5, "fuel_type": "Diesel", "transmission_type": "Automatic", "mileage": 18.7}, "Skoda||Rapid": {"engine": 1598, "max_power": 103.5, "seats": 5, "fuel_type": "Diesel", "transmission_type": "Manual", "mileage": 20.5}, "Skoda||Superb": {"engine": 1798, "max_power": 157.8, "seats": 5, "fuel_type": "Petrol", "transmission_type": "Automatic", "mileage": 13.7}, "Tata||Altroz": {"engine": 1199, "max_power": 84.8, "seats": 5, "fuel_type": "Petrol", "transmission_type": "Manual", "mileage": 19.1}, "Tata||Harrier": {"engine": 1956, "max_power": 138.1, "seats": 5, "fuel_type": "Diesel", "transmission_type": "Manual", "mileage": 17.0}, "Tata||Hexa": {"engine": 2179, "max_power": 153.9, "seats": 7, "fuel_type": "Diesel", "transmission_type": "Manual", "mileage": 17.6}, "Tata||Nexon": {"engine": 1497, "max_power": 108.5, "seats": 5, "fuel_type": "Diesel", "transmission_type": "Manual", "mileage": 21.5}, "Tata||Safari": {"engine": 2179, "max_power": 138.1, "seats": 7, "fuel_type": "Diesel", "transmission_type": "Manual", "mileage": 14.0}, "Tata||Tiago": {"engine": 1199, "max_power": 84.0, "seats": 5, "fuel_type": "Petrol", "transmission_type": "Manual", "mileage": 23.8}, "Tata||Tigor": {"engine": 1199, "max_power": 84.0, "seats": 5, "fuel_type": "Petrol", "transmission_type": "Manual", "mileage": 20.3}, "Toyota||Camry": {"engine": 2494, "max_power": 164.7, "seats": 5, "fuel_type": "Petrol", "transmission_type": "Automatic", "mileage": 19.2}, "Toyota||Fortuner": {"engine": 2982, "max_power": 171.0, "seats": 7, "fuel_type": "Diesel", "transmission_type": "Manual", "mileage": 12.6}, "Toyota||Glanza": {"engine": 1197, "max_power": 81.8, "seats": 5, "fuel_type": "Petrol", "transmission_type": "Manual", "mileage": 21.0}, "Toyota||Innova": {"engine": 2494, "max_power": 102.0, "seats": 7, "fuel_type": "Diesel", "transmission_type": "Manual", "mileage": 13.0}, "Toyota||Yaris": {"engine": 1496, "max_power": 105.5, "seats": 5, "fuel_type": "Petrol", "transmission_type": "Automatic", "mileage": 17.8}, "Volkswagen||Polo": {"engine": 1199, "max_power": 75.0, "seats": 5, "fuel_type": "Petrol", "transmission_type": "Manual", "mileage": 17.2}, "Volkswagen||Vento": {"engine": 1598, "max_power": 103.6, "seats": 5, "fuel_type": "Diesel", "transmission_type": "Manual", "mileage": 20.3}, "Volvo||S90": {"engine": 1969, "max_power": 190.0, "seats": 5, "fuel_type": "Diesel", "transmission_type": "Automatic", "mileage": 18.0}, "Volvo||XC": {"engine": 2400, "max_power": 200.0, "seats": 7, "fuel_type": "Diesel", "transmission_type": "Automatic", "mileage": 11.1}, "Volvo||XC60": {"engine": 1985, "max_power": 181.0, "seats": 5, "fuel_type": "Diesel", "transmission_type": "Automatic", "mileage": 14.7}, "Volvo||XC90": {"engine": 1969, "max_power": 235.0, "seats": 7, "fuel_type": "Diesel", "transmission_type": "Automatic", "mileage": 17.2}}

# ── Brand → Model mapping ─────────────────────────────────────────────────────
BRAND_MODELS = {
    "Audi":         ["A4","A6","A8","Q7"],
    "BMW":          ["3","5","6","7","X1","X3","X4","X5","Z4"],
    "Bentley":      ["Continental"],
    "Datsun":       ["GO","RediGO","redi-GO"],
    "Ferrari":      ["GTC4Lusso"],
    "Force":        ["Gurkha"],
    "Ford":         ["Aspire","Ecosport","Endeavour","Figo","Freestyle"],
    "Honda":        ["Amaze","CR","CR-V","City","Civic","Jazz","WR-V"],
    "Hyundai":      ["Aura","Creta","Elantra","Grand","Santro","Tucson","Venue","Verna","i10","i20"],
    "ISUZU":        ["MUX"],
    "Isuzu":        ["D-Max","MUX"],
    "Jaguar":       ["F-PACE","XE","XF"],
    "Jeep":         ["Compass","Wrangler"],
    "Kia":          ["Carnival","Seltos"],
    "Land Rover":   ["Rover"],
    "Lexus":        ["ES","NX","RX"],
    "MG":           ["Hector"],
    "Mahindra":     ["Alturas","Bolero","KUV","KUV100","Marazzo","Scorpio","Thar","XUV300","XUV500"],
    "Maruti":       ["Alto","Baleno","Celerio","Ciaz","Dzire LXI","Dzire VXI","Dzire ZXI",
                     "Eeco","Ertiga","Ignis","S-Presso","Swift","Swift Dzire","Vitara","Wagon R","XL6"],
    "Maserati":     ["Ghibli","Quattroporte"],
    "Mercedes-AMG": ["C"],
    "Mercedes-Benz":["C-Class","CLS","E-Class","GL-Class","GLS","S-Class"],
    "Mini":         ["Cooper"],
    "Nissan":       ["Kicks","X-Trail"],
    "Porsche":      ["Cayenne","Macan","Panamera"],
    "Renault":      ["Duster","KWID","Triber"],
    "Rolls-Royce":  ["Ghost"],
    "Skoda":        ["Octavia","Rapid","Superb"],
    "Tata":         ["Altroz","Harrier","Hexa","Nexon","Safari","Tiago","Tigor"],
    "Toyota":       ["Camry","Fortuner","Glanza","Innova","Yaris"],
    "Volkswagen":   ["Polo","Vento"],
    "Volvo":        ["S90","XC","XC60","XC90"],
}

# ── Hero ──────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero">
    <h1>🚗 Used Car Price Predictor</h1>
    <p>Select a car — specs auto-fill from training data. Only enter what you actually know.</p>
</div>
""", unsafe_allow_html=True)

# ── 1. Model selection ────────────────────────────────────────────────────────
st.markdown('<div class="card"><div class="section-title">⚙️ Model Selection</div>', unsafe_allow_html=True)
model_choice = st.selectbox(
    "Choose Random Forest Model",
    ["RF Base Model  (Default Hyperparameters)",
     "RF Tuned Model  (n_estimators=200, max_features=5)"],
)
selected_model = rf_base if "Base" in model_choice else rf_tuned
st.markdown('</div>', unsafe_allow_html=True)

# ── 2. Car identity ───────────────────────────────────────────────────────────
st.markdown('<div class="card"><div class="section-title">🏷️ Car Identity</div>', unsafe_allow_html=True)
col1, col2 = st.columns(2)
with col1:
    brand = st.selectbox("Brand", sorted(BRAND_MODELS.keys()))
with col2:
    model_name = st.selectbox("Model", BRAND_MODELS[brand])

# Lookup specs for selected brand+model
spec_key  = f"{brand}||{model_name}"
auto_spec = MODEL_SPECS.get(spec_key, {})

if auto_spec:
    st.success(f"✅ Specs auto-loaded for **{brand} {model_name}** from training data")
else:
    st.warning("⚠️ No spec data found for this combination — please enter values manually.")

st.markdown('</div>', unsafe_allow_html=True)

# ── 3. Mileage + Age + KM (always manual — varies per unit) ──────────────────
st.markdown('<div class="card"><div class="section-title">📋 Usage Details — Enter Manually</div>', unsafe_allow_html=True)
col1, col2, col3 = st.columns(3)
with col1:
    vehicle_age = st.number_input("Vehicle Age (years)", min_value=0, max_value=30, value=5)
with col2:
    km_driven = st.number_input("KM Driven", min_value=0, max_value=500000, value=30000, step=1000)
with col3:
    mileage = st.number_input(
        "Mileage (kmpl)",
        min_value=1.0, max_value=40.0,
        value=float(auto_spec.get("mileage", 18.0)),
        step=0.1,
        help="Mileage can vary with variant — feel free to adjust"
    )
st.markdown('</div>', unsafe_allow_html=True)

# ── 4. Auto-filled specs (locked by default, override toggle available) ───────
st.markdown('<div class="card"><div class="section-title">🔧 Vehicle Specs — Auto-filled from Training Data</div>', unsafe_allow_html=True)

allow_override = st.toggle(
    "✏️ Override specs manually",
    value=False,
    help="Enable this only if your specific variant differs from the typical spec (e.g. different engine variant, CNG kit, etc.)"
)

if allow_override:
    st.markdown('<span class="override-badge">MANUAL OVERRIDE ON</span>', unsafe_allow_html=True)
else:
    st.markdown('<span class="spec-badge">AUTO-FILLED · READ ONLY</span>', unsafe_allow_html=True)

st.markdown("")

col1, col2 = st.columns(2)

with col1:
    engine_default = int(auto_spec.get("engine", 1200))
    engine = st.number_input(
        "Engine (cc)",
        min_value=600, max_value=7000,
        value=engine_default,
        step=50,
        disabled=not allow_override,
        help=f"Typical for {brand} {model_name}: {engine_default} cc"
    )

    max_power_default = float(auto_spec.get("max_power", 80.0))
    max_power = st.number_input(
        "Max Power (bhp)",
        min_value=30.0, max_value=650.0,
        value=max_power_default,
        step=0.5,
        disabled=not allow_override,
        help=f"Typical for {brand} {model_name}: {max_power_default} bhp"
    )

    seats_options = [2, 4, 5, 6, 7, 8, 9]
    seats_default = int(auto_spec.get("seats", 5))
    seats_idx = seats_options.index(seats_default) if seats_default in seats_options else 2
    seats = st.selectbox(
        "Seats",
        seats_options,
        index=seats_idx,
        disabled=not allow_override,
        help=f"Typical for {brand} {model_name}: {seats_default} seats"
    )

with col2:
    fuel_options = ["Petrol", "Diesel", "CNG", "LPG", "Electric"]
    fuel_default  = auto_spec.get("fuel_type", "Petrol")
    fuel_idx = fuel_options.index(fuel_default) if fuel_default in fuel_options else 0
    fuel_type = st.selectbox(
        "Fuel Type",
        fuel_options,
        index=fuel_idx,
        disabled=not allow_override,
        help=f"Typical for {brand} {model_name}: {fuel_default}"
    )

    trans_options  = ["Manual", "Automatic"]
    trans_default  = auto_spec.get("transmission_type", "Manual")
    trans_idx = trans_options.index(trans_default) if trans_default in trans_options else 0
    transmission_type = st.selectbox(
        "Transmission",
        trans_options,
        index=trans_idx,
        disabled=not allow_override,
        help=f"Typical for {brand} {model_name}: {trans_default}"
    )

    seller_type = st.selectbox(
        "Seller Type",
        ["Individual", "Dealer", "Trustmark Dealer"],
        help="Who is selling the car?"
    )

if not allow_override and auto_spec:
    st.caption(
        f"📌 Specs locked to **{brand} {model_name}** defaults: "
        f"{engine_default} cc · {max_power_default} bhp · {seats_default} seats · "
        f"{fuel_default} · {trans_default}"
    )

st.markdown('</div>', unsafe_allow_html=True)

# ── Predict ───────────────────────────────────────────────────────────────────
predict_btn = st.button("🔮 Predict Selling Price", use_container_width=True, type="primary")

if predict_btn:
    try:
        model_encoded = int(le.transform([model_name])[0])

        ohe_arr = ohe.transform(
            pd.DataFrame([[seller_type, fuel_type, transmission_type]], columns=OHE_COLS)
        )
        num_arr = scaler.transform(
            pd.DataFrame([[model_encoded, vehicle_age, km_driven, mileage, engine, max_power, seats]],
                         columns=NUM_COLS)
        )
        X_final = np.hstack([ohe_arr, num_arr])
        price      = selected_model.predict(X_final)[0]
        price_lakh = price / 1_00_000

        tag = "RF Base" if "Base" in model_choice else "RF Tuned"
        mode_tag = "Manual Override" if allow_override else "Auto Specs"

        st.markdown(f"""
        <div class="price-box">
            <div class="price-label">Estimated Selling Price</div>
            <div class="price-value">₹ {price:,.0f}</div>
            <div class="price-sub">{price_lakh:.2f} Lakhs &nbsp;·&nbsp; {brand} {model_name} · {vehicle_age} yr · {km_driven:,} km</div>
            <div class="model-badge">{tag} &nbsp;·&nbsp; {mode_tag}</div>
        </div>
        """, unsafe_allow_html=True)

        with st.expander("📊 Full Input Summary", expanded=False):
            summary_df = pd.DataFrame({
                "Feature": ["Brand", "Model", "Model (LE encoded)", "Vehicle Age", "KM Driven",
                             "Mileage", "Engine", "Max Power", "Seats",
                             "Fuel Type", "Transmission", "Seller Type"],
                "Value":   [brand, model_name, model_encoded, f"{vehicle_age} yrs",
                             f"{km_driven:,} km", f"{mileage} kmpl", f"{engine} cc",
                             f"{max_power} bhp", seats, fuel_type, transmission_type, seller_type],
                "Source":  ["—", "—", "LabelEncoder", "Manual", "Manual",
                             "Manual", "Auto-fill" if not allow_override else "Override",
                             "Auto-fill" if not allow_override else "Override",
                             "Auto-fill" if not allow_override else "Override",
                             "Auto-fill" if not allow_override else "Override",
                             "Auto-fill" if not allow_override else "Override", "Manual"]
            })
            st.dataframe(summary_df, use_container_width=True, hide_index=True)

    except Exception as e:
        st.error(f"❌ Prediction error: {e}")
        st.exception(e)