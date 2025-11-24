# crop_rules.py
# Rule-based suitability tables for Kaggle Crop Recommendation crops.
# Use this to multiply the ML probabilities for realistic results.

import re

# --- Kaggle crop list (A) ---
KAGGLE_CROPS = [
    "rice","maize","chickpea","kidneybeans","pigeonpeas","mothbeans",
    "mungbean","blackgram","lentil","pomegranate","banana","mango",
    "grapes","watermelon","muskmelon","apple","orange","papaya",
    "coconut","cotton","jute","coffee"
]

# Normalize helper
def norm(s):
    if not s:
        return ""
    return re.sub(r'[\s\.]+', ' ', s.strip().lower())

# --- Season suitability (0.0 to 1.4) ---
# Base multiplier: >1.0 means the crop likes that season, <1 means dislikes it.
# Values are coarse — tweak as you wish later.
SEASON_SUITABILITY = {
    "kharif": {
        "rice": 1.15, "maize": 1.1, "cotton": 1.05, "jute": 1.0, "soybean": 1.0,
        "sugarcane": 1.0, "pigeonpeas": 1.05, "mungbean": 0.9, "blackgram":0.95,
        "coffee":1.05, "banana":1.05, "watermelon":1.0, "muskmelon":1.0
    },
    "rabi": {
        "wheat": 1.2, "lentil":1.05, "chickpea":1.1, "mustard":1.05,
        "maize": 0.8, "rice":0.6, "cotton":0.8, "mungbean":0.8
    },
    "zaid": {
        "melon":1.1, "watermelon":1.1, "muskmelon":1.1, "banana":0.9
    },
    "summer": {
        "cotton":1.05, "groundnut":1.0, "coconut":1.0, "mango":1.0
    },
    "winter": {
        "wheat":1.15, "barley":1.05, "rapeseed":1.0
    }
}

# fallback for crops/seasons not listed -> multiplier 1.0

# --- Soil type suitability  (0.6 - 1.2) ---
# Many crops prefer specific soil types. We only list common favorable soils.
SOIL_SUITABILITY = {
    "alluvial": {"rice":1.1,"sugarcane":1.05,"wheat":1.0,"groundnut":0.95,"banana":1.0},
    "black":    {"cotton":1.15,"soybean":1.05,"groundnut":1.0,"maize":1.05},
    "red":      {"groundnut":1.05,"millets":1.0},
    "laterite": {"coffee":1.15,"tea":1.1,"banana":1.05},
    "sandy":    {"watermelon":1.05,"muskmelon":1.05},
    "clay":     {"rice":1.05,"sugarcane":1.05}
}

# --- State-level allowed/boost mapping ---
# If crop grows well in these states -> boost >1, if irrelevant or impossible -> small penalty (0.2 - 0.7)
# I've included common Indian states for a sample. Extend as needed.
STATE_SUITABILITY = {
    # Coffee likes Karnataka, Kerala, Tamil Nadu
    "coffee": {
        "karnataka": 1.25, "kerala": 1.25, "tamil nadu": 1.2,
        # major NON-coffee states get penalty
        "madhya pradesh": 0.25, "uttar pradesh": 0.25, "rajasthan": 0.25
    },
    # Rice likes alluvial flood plains — e.g., west bengal, uttar pradesh, bihar, odisha
    "rice": {
        "west bengal":1.2, "uttar pradesh":1.15, "bihar":1.1, "odisha":1.05, "assam":1.15
    },
    "cotton": {"maharashtra":1.15, "gujarat":1.1, "mp":1.05, "rajasthan":0.95},
    "mango": {"uttar pradesh":1.0,"madhya pradesh":1.1,"uttarakhand":1.0,"tamil nadu":0.95},
    "banana": {"kerala":1.2,"karnataka":1.1,"tamil nadu":1.05},
    "coconut": {"kerala":1.3,"karnataka":1.05,"tamil nadu":1.05},
    "grapes": {"maharashtra":1.15,"karnataka":1.05},
    "coffee": {"karnataka":1.3,"kerala":1.25,"tamil nadu":1.2}
}

# --- Field size influence mapping ---
# Small fields (<0.5 acres) favor horticulture / vegetables.
# Large fields (>3 acres) favor commercial crops like cotton, sugarcane.
def field_size_weight(crop_name, acres):
    c = crop_name.lower()
    if acres <= 0:
        return 1.0
    if acres < 0.5:
        if c in ("tomato","chili","onion","potato","brinjal","okra","vegetables","watermelon","muskmelon"):
            return 1.12
        return 0.98
    if acres >= 3:
        if c in ("cotton","sugarcane","maize","wheat","soybean","groundnut"):
            return 1.12
        return 0.98
    # medium field: neutral
    return 1.0

# --- Combined suitability function ---
def combined_suitability(crop_name, season, soil_type, state_name, field_acres):
    """
    returns a multiplier >= 0
    """
    crop_key = crop_name.strip().lower()

    # season factor
    season = (season or "").strip().lower()
    season_map = SEASON_SUITABILITY.get(season, {})
    season_factor = season_map.get(crop_key, 1.0)

    # soil factor
    soil_key = (soil_type or "").strip().lower()
    soil_map = SOIL_SUITABILITY.get(soil_key, {})
    soil_factor = soil_map.get(crop_key, 1.0)

    # state factor
    st = (state_name or "").strip().lower()
    # fuzzy check: allow "madhya pradesh" vs "mp"
    st_short = st
    if len(st) <= 3:
        st_short = st
    state_factor = 1.0
    # direct crop-specific mapping
    crop_state_map = STATE_SUITABILITY.get(crop_key, {})
    if crop_state_map:
        # exact match
        if st in crop_state_map:
            state_factor = crop_state_map[st]
        else:
            # try prefix matching (e.g., "madhya pradesh" vs "madhya")
            for k in crop_state_map.keys():
                if k and k.split()[0] and k.split()[0] in st:
                    state_factor = crop_state_map[k]
                    break

    # field size
    size_factor = field_size_weight(crop_key, field_acres)

    # final combination: multiply; cap to reasonable range
    final = season_factor * soil_factor * state_factor * size_factor

    # guard: keep multiplier between 0.2 and 2.0
    if final < 0.2: final = 0.2
    if final > 2.0: final = 2.0
    return round(final, 4)
