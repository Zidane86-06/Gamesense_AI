import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json

# ✅ MUST BE FIRST
st.set_page_config(page_title="🎮 Game Success Predictor", layout="centered")

st.title("🎮 Game Success Predictor")

# =============================
# LOAD MODEL
# =============================
model = joblib.load("models/best_model.pkl")
scaler = joblib.load("models/scaler.pkl")

with open("models/feature_names.json") as f:
    feature_names = json.load(f)

# =============================
# USER INPUTS
# =============================
st.header("Enter Game Details")

rating = st.slider("User Rating (0–5)", 0.0, 5.0, 4.0)
ratings_count = st.slider("Number of Ratings", 0, 10000, 500)
metacritic = st.slider("Metacritic Score", 0, 100, 70)
playtime = st.slider("Avg Playtime (hours)", 0, 100, 10)

release_month = st.selectbox("Release Month", list(range(1, 13)))

platform_pc = st.checkbox("PC")
platform_ps = st.checkbox("PlayStation")
platform_xbox = st.checkbox("Xbox")

genre = st.selectbox(
    "Genre",
    ["Action", "RPG", "Indie", "Strategy", "Adventure"]
)

# =============================
# BUILD INPUT VECTOR (FIXED)
# =============================
input_dict = {feature: 0 for feature in feature_names}

# ---- TRANSFORMATIONS (MATCH TRAINING) ----

# rating → 0–100
rating_norm = (rating / 5.0) * 100

# popularity
ratings_log = np.log1p(ratings_count)
popularity_score = (ratings_log / np.log1p(10000)) * 100

# metacritic
metacritic_norm = metacritic

# playtime
playtime_log = np.log1p(playtime)
playtime_norm = (playtime_log / np.log1p(100)) * 100

# ---- ASSIGN FEATURES ----
for col in input_dict:
    if col == "rating_norm":
        input_dict[col] = rating_norm
    elif col == "popularity_score":
        input_dict[col] = popularity_score
    elif col == "metacritic_norm":
        input_dict[col] = metacritic_norm
    elif col == "playtime_norm":
        input_dict[col] = playtime_norm
    elif col == "release_month":
        input_dict[col] = release_month
    elif col == "is_pc":
        input_dict[col] = int(platform_pc)
    elif col == "is_playstation":
        input_dict[col] = int(platform_ps)
    elif col == "is_xbox":
        input_dict[col] = int(platform_xbox)
    elif col == "is_holiday_release":
        input_dict[col] = int(release_month in [11, 12])
    elif col == "is_summer_release":
        input_dict[col] = int(release_month in [6, 7, 8])

# ---- GENRE ----
genre_map = {
    "Action": "genre_action",
    "RPG": "genre_rpg",
    "Indie": "genre_indie",
    "Strategy": "genre_strategy",
    "Adventure": "genre_adventure"
}

if genre_map.get(genre) in input_dict:
    input_dict[genre_map[genre]] = 1

# =============================
# CONVERT TO MODEL INPUT
# =============================
input_df = pd.DataFrame([input_dict])
input_df = input_df[feature_names]

# scale
input_scaled = scaler.transform(input_df)

# =============================
# PREDICT
# =============================
if st.button("Predict Success"):
    prediction = model.predict(input_scaled)[0]

    if prediction < 40:
        category = "Flop ❌"
    elif prediction < 70:
        category = "Moderate ⚠️"
    else:
        category = "Hit ✅"

    st.subheader(f"🎯 Score: {prediction:.1f}/100")
    st.subheader(f"📊 Category: {category}")
