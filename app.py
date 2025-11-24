from flask import Flask, render_template, request, redirect, url_for, flash, session, jsonify, current_app
from werkzeug.utils import secure_filename
from werkzeug.security import generate_password_hash, check_password_hash
from pymongo import MongoClient
import os, uuid, json, random
from datetime import datetime
from dotenv import load_dotenv
import requests, joblib
from crop_rules import combined_suitability, norm, KAGGLE_CROPS
import numpy as np 
import tensorflow as tf
from tensorflow.keras.models import load_model
from PIL import Image

load_dotenv()

UPLOAD_FOLDER = "static/uploads"
ALLOWED_EXT = {"png","jpg","jpeg"}
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.secret_key = os.environ.get("AGRI_SECRET","change-me")

MONGO_URI = os.environ.get("MONGO_URI","mongodb://localhost:27017/agribot")
client = MongoClient(MONGO_URI)
db = client.get_default_database() if client.get_default_database() is not None else client["agribot"]

MODEL_PATH = "models/crop_model.pkl"
ENCODER_PATH = "models/crop_encoder.pkl"
model = joblib.load(MODEL_PATH)
encoder = joblib.load(ENCODER_PATH)

users_coll = db["users"]
history_coll = db["disease_history"]
yield_coll = db["yield_records"]

from utils.disease_detect import predict_disease
from utils.yield_predict import predict_yield_ensemble
from utils.crop_sugg import suggest_crops

import random

# -----------------------------------------------
# REQUIRED GLOBALS
# -----------------------------------------------
KAGGLE_CROPS = [
    "rice","wheat","maize","sugarcane","cotton","pulses","oilseeds",
    "tea","coffee","jute","millets","groundnut","soybean","mustard","tobacco"
]

# Basic rules for realistic Indian crop suitability
def combined_suitability(crop, season, soil, state, size_acres):
    crop = crop.lower()
    season = season.lower()
    soil = soil.lower()
    state = state.lower()

    score = 1.0

    # ------------- HARD RULES -------------
    # sugarcane grows ONLY in Kharif
    if crop == "sugarcane" and season != "kharif":
        return 0.0

    # wheat is Rabi only
    if crop == "wheat" and season != "rabi":
        score *= 0.2

    # rice prefers Kharif
    if crop == "rice" and season != "kharif":
        score *= 0.3

    # maize prefers Kharif but also ok in Rabi
    if crop == "maize" and season == "winter":
        score *= 0.4

    # tea & coffee only in South India
    if crop in ["tea","coffee"] and state not in ["kerala","karnataka","tamil nadu","assam"]:
        score *= 0.1

    # jute only in eastern states
    if crop == "jute" and state not in ["west bengal","bihar","assam","odisha"]:
        score *= 0.1

    # soybeans mainly Kharif
    if crop == "soybean" and season != "kharif":
        score *= 0.3

    # pulses & mustard mainly Rabi
    if crop in ["pulses","mustard"] and season != "rabi":
        score *= 0.4

    # ---------------- SOIL RULES ----------------
    if soil == "sandy":
        if crop in ["rice","cotton","jute"]:
            score *= 0.4

    if soil == "clay":
        if crop in ["groundnut","millets"]:
            score *= 0.5

    if soil == "black":
        if crop in ["cotton","soybean"]:
            score *= 1.25

    # ---------------- FIELD SIZE RULE ----------------
    if size_acres < 0.5:
        if crop in ["tomato","onion","vegetables"]:
            score *= 1.3

    if size_acres > 3:
        if crop in ["sugarcane","cotton","wheat","maize","mustard"]:
            score *= 1.15

    return score


def get_daily_fact():
    """Return a random daily farming/crop fact."""
    facts = [
        "Did you know? Rice is the most consumed staple food for over 50% of the world population.",
        "Healthy soil can store more carbon than all the plants on Earth combined.",
        "The right fertilizer balance can increase your yield by up to 30%.",
        "India is the second-largest producer of wheat after China.",
        "Sowing crops early in the morning helps preserve soil moisture.",
        "A loamy soil mix offers the best drainage and nutrient retention for most crops.",
        "Rotating crops every season prevents pest buildup and improves soil fertility.",
        "Drip irrigation saves up to 60% of water compared to flood irrigation.",
        "Sunlight between 6–10 AM helps plants photosynthesize at their peak rate.",
        "Using organic compost boosts long-term soil health and microbe activity."
    ]
    return random.choice(facts)


@app.route('/')
def index():
    return render_template('index.html')

@app.route('/register', methods=['GET','POST'])
def register():
    if request.method=='POST':
        name = request.form.get('name'); email = request.form.get('email'); pw = request.form.get('password')
        if users_coll.find_one({'email':email}):
            flash('Email exists','danger'); return redirect(url_for('register'))
        ph = generate_password_hash(pw)
        users_coll.insert_one({'name':name,'email':email,'password_hash':ph,'language':request.form.get('language','en'),'farmer_id':f"FARM-{str(uuid.uuid4())[:8]}","created_at":datetime.utcnow().isoformat()})
        flash('Registered. Login now.','success'); return redirect(url_for('login'))
    return render_template('register.html')

@app.route('/login', methods=['GET','POST'])
def login():
    if request.method=='POST':
        email = request.form.get('email'); pw = request.form.get('password')
        user = users_coll.find_one({'email':email})
        if user and check_password_hash(user['password_hash'], pw):
            session['user_id'] = str(user['_id']); session['name']=user.get('name'); return redirect(url_for('dashboard'))
        flash('Invalid credentials','danger')
    return render_template('login.html')

@app.route('/logout')
def logout():
    session.clear(); return redirect(url_for('index'))

def get_weather(lat, lon):
    api_key = "5d78dbd3447228411a9b8f66ff2cd815"  # 👈 Replace with your actual key
    url = f"https://api.openweathermap.org/data/2.5/weather?lat={lat}&lon={lon}&appid={api_key}&units=metric"
    response = requests.get(url)
    data = response.json()
    return {
        "location": data.get("name", "Unknown"),
        "temp": round(data["main"]["temp"], 1),
        "condition": data["weather"][0]["description"].title()
    }

@app.route('/dashboard')
def dashboard():
    if 'user_id' not in session:
        return redirect(url_for('login'))

    uid = session['user_id']

    # ----------------------------
    # RECENT DISEASE DETECTION HISTORY
    # ----------------------------
    recent_scans = list(history_coll.find(
        {"user_id": uid},
        {"_id": 0}
    ).sort("timestamp", -1).limit(5))

    # ----------------------------
    # RECENT CROP SUGGESTION HISTORY
    # ----------------------------
    recent_suggestions = list(db.crop_suggestions_history.find(
        {"user_id": uid},
        {"_id": 0}
    ).sort("timestamp", -1).limit(5))

    # ----------------------------
    # DAILY FACT
    # ----------------------------
    daily_fact = random.choice([
        "Healthy soil = healthy crops!",
        "Mulching improves moisture retention.",
        "Rotate crops to avoid soil diseases.",
        "Use organic compost for long-term fertility."
    ])

    # Weather & soil data (you already had)
    weather = None
    soil = None

    return render_template(
        "dashboard.html",
        recent=recent_scans,
        recent_suggestions=recent_suggestions,
        daily_fact=daily_fact,
        weather=weather,
        soil=soil
    )



@app.route("/get_weather", methods=["POST"])
def get_weather_api():
    data = request.get_json()
    lat = data.get("lat")
    lon = data.get("lon")
    if not lat or not lon:
        return jsonify({"error": "Missing coordinates"}), 400
    try:
        weather = get_weather(lat, lon)
        return jsonify(weather)
    except Exception as e:
        print("Weather error:", e)
        return jsonify({"error": "Failed to fetch weather"}), 500
    
def get_disease_info(disease):
    disease = disease.lower()

    data = {

        # ---------------------------------------------------------
        # 🌾 EARLY BLIGHT (Tomato / Potato)
        # ---------------------------------------------------------
        "early_blight": {
            "about": (
                "Early blight is a fungal disease caused by *Alternaria solani*. "
                "It affects mainly tomatoes and potatoes, producing large brown spots "
                "with concentric rings ('bullseye pattern'). It spreads rapidly in "
                "warm and humid conditions."
            ),
            "symptoms": [
                "Dark brown circular spots with rings",
                "Yellowing around lesions",
                "Weak stems and reduced fruit size",
                "Lower leaves affected first"
            ],
            "spread": [
                "Spread by wind, rain splash, infected soil",
                "High humidity accelerates growth"
            ],
            "organic": [
                "Spray neem oil (3000 ppm)",
                "Apply garlic extract spray (natural fungicide)",
                "Use cow dung-based 'Jeevamrut' foliar spray"
            ],
            "chemical": [
                "Mancozeb 0.25%",
                "Chlorothalonil 2ml/L",
                "Copper Oxychloride 3g/L"
            ],
            "prevention": [
                "Maintain 2–3 feet spacing for air flow",
                "Avoid overhead watering",
                "Rotate crops every season"
            ],
            "when_to_call_expert": "If entire lower canopy is yellowing or fruits show rot."
        },

        # ---------------------------------------------------------
        # 🌾 LATE BLIGHT (Potato / Tomato)
        # ---------------------------------------------------------
        "late_blight": {
            "about": (
                "Late blight is caused by *Phytophthora infestans*, the same disease "
                "responsible for the Irish Potato Famine. It thrives in cold + wet climates "
                "and can destroy fields in 3–5 days."
            ),
            "symptoms": [
                "Water-soaked dark patches on leaves",
                "White fungal growth on undersides",
                "Fruits turning brown and hard",
                "Rapid plant death"
            ],
            "spread": [
                "Airborne spores during wet weather",
                "Contaminated crop residue"
            ],
            "organic": [
                "Spray 1% baking soda solution",
                "Use compost tea (boosts microbe defense)",
                "Neem + turmeric mixture (ancient remedy)"
            ],
            "chemical": [
                "Metalaxyl + Mancozeb mix",
                "Cyazofamid 1ml/L",
                "Dimethomorph 1.5g/L"
            ],
            "prevention": [
                "Plant resistant varieties",
                "Ensure good drainage",
                "Avoid water standing"
            ],
            "when_to_call_expert": "If stems also start turning black — irreversible stage."
        },

        # ---------------------------------------------------------
        # 🌾 LEAF BLIGHT
        # ---------------------------------------------------------
        "leaf_blight": {
            "about": (
                "Leaf blight is a fungal disease that causes rapid drying of leaf tips and edges. "
                "Caused by multiple fungi including *Helminthosporium* and *Alternaria*."
            ),
            "symptoms": [
                "Drying of leaf tips",
                "Irregular necrotic patches",
                "Leaves turn brown & fall"
            ],
            "spread": [
                "Warm + humid conditions",
                "Contaminated tools or seeds",
                "Water splash during rains"
            ],
            "organic": [
                "Neem oil 3000 ppm spray",
                "Trichoderma biofungicide in soil",
                "Cow urine ferment spray"
            ],
            "chemical": [
                "Mancozeb 3g/L",
                "Azoxystrobin 1ml/L",
                "Carbendazim 1g/L"
            ],
            "prevention": [
                "Remove infected leaves immediately",
                "Improve air circulation",
                "Use drip irrigation instead of overhead"
            ],
            "when_to_call_expert": "If more than 40% leaves show necrosis."
        },

        # ---------------------------------------------------------
        # 🌾 LEAF SPOT
        # ---------------------------------------------------------
        "leaf_spot": {
            "about": (
                "Leaf spot is caused by fungal/bacterial pathogens such as *Cercospora*, "
                "*Septoria*, and *Xanthomonas*. It forms circular spots that merge into patches."
            ),
            "symptoms": [
                "Brown/black circular spots",
                "Yellow halos around spots",
                "Multiple small lesions merging",
                "Reduced leaf strength"
            ],
            "spread": [
                "High humidity > 80%",
                "Rain splash, insects"
            ],
            "organic": [
                "Spray neem oil weekly",
                "Use baking soda + soap water mix",
                "Trichoderma on soil"
            ],
            "chemical": [
                "Copper Oxychloride 3g/L",
                "Zineb 2g/L",
                "Hexaconazole 1ml/L"
            ],
            "prevention": [
                "Avoid overcrowding plants",
                "Sterilize tools",
                "Use certified seeds"
            ],
            "when_to_call_expert": "If lesions appear on stems or fruits."
        },

        # ---------------------------------------------------------
        # 🌾 RUST
        # ---------------------------------------------------------
        "rust": {
            "about": (
                "Rust is a fungal disease caused by *Puccinia species*. "
                "It forms powdery orange/brown pustules on leaves and stems."
            ),
            "symptoms": [
                "Orange-brown powder spots",
                "Premature leaf drop",
                "Thin, weak leaves"
            ],
            "spread": [
                "Wind-borne spores",
                "High humidity"
            ],
            "organic": [
                "Baking soda spray",
                "Milk + water spray (ancient remedy)",
                "Neem oil"
            ],
            "chemical": [
                "Propiconazole 1ml/L",
                "Tebuconazole 1ml/L",
                "Mancozeb 3g/L"
            ],
            "prevention": [
                "Avoid wetting leaves",
                "Keep fields weed-free",
                "Use resistant varieties"
            ],
            "when_to_call_expert": "If rust appears on stems — advanced stage."
        },

        # ---------------------------------------------------------
        # 🌱 HEALTHY
        # ---------------------------------------------------------
        "healthy": {
            "about": "Your plant shows no major symptoms. Everything looks good! 🌿",
            "symptoms": ["Green leaves", "No lesions", "No wilting"],
            "organic": [
                "Use organic compost monthly",
                "Neem spray to prevent pests",
                "Maintain proper watering"
            ],
            "chemical": [],
            "prevention": [
                "Regularly monitor leaves",
                "Keep soil well-drained",
                "Rotate crops annually"
            ],
            "when_to_call_expert": "Only if new symptoms appear unexpectedly."
        }
    }

    return data.get(disease, {
        "about": "No details available for this disease.",
        "symptoms": ["Unknown disease pattern"],
        "organic": ["Use neem oil", "Improve field hygiene"],
        "chemical": ["Copper oxychloride (general protection)"],
        "prevention": ["Avoid overwatering", "Remove infected leaves"],
        "when_to_call_expert": "If symptoms spread rapidly."
    })


# ==========================================
#   🔥 CORRECT PREPROCESSOR FOR RANDOMFOREST 
# ==========================================
def preprocess_image_dl(path):
    img = Image.open(path).convert("RGB")
    img = img.resize((224, 224))
    arr = np.array(img) / 255.0
    arr = np.expand_dims(arr, axis=0)
    return arr




# ==========================================
#              🔥 DETECT ROUTE
# ==========================================
@app.route('/detect', methods=['GET', 'POST'])
def detect():
    if 'user_id' not in session:
        return redirect(url_for('login'))

    if request.method == 'POST':

        if 'image' not in request.files:
            flash("No image uploaded", "danger")
            return redirect(request.url)

        file = request.files['image']
        if file.filename == "":
            flash("No selected file", "danger")
            return redirect(request.url)

        ext = file.filename.rsplit('.', 1)[-1].lower()
        if ext not in ["jpg", "jpeg", "png"]:
            flash("Upload JPG or PNG", "danger")
            return redirect(request.url)

        # --- Save file ---
        filename = secure_filename(file.filename)
        unique = f"{uuid.uuid4().hex}_{filename}"
        save_path = os.path.join(app.config['UPLOAD_FOLDER'], unique)
        file.save(save_path)

        # --- Load model (only once if needed) ---
        model = load_model("models/disease_model.h5")
        labels = json.load(open("models/labels.json"))

        # --- Predict ---
        img_arr = preprocess_image_dl(save_path)
        preds = model.predict(img_arr)[0]  # softmax vector

        # Top-1
        top_idx = preds.argmax()
        top_label = labels[str(top_idx)]
        top_conf = round(float(preds[top_idx]) * 100, 2)

        # Top-3 list
        sorted_idx = preds.argsort()[::-1][:3]
        top3 = [
            {"disease": labels[str(i)], "confidence": round(float(preds[i]) * 100, 2)}
            for i in sorted_idx
        ]

        # --- Disease remedies (you already have a function) ---
        disease_info = get_disease_info(top_label)

        # --- Save to DB ---
        record = {
            "user_id": session["user_id"],
            "crop_name": request.form.get("crop", "Unknown"),
            "image_path": "/" + save_path.replace("\\", "/"),
            "disease_detected": top_label,
            "confidence": top_conf,
            "top3": top3,
            "details": disease_info,
            "timestamp": datetime.utcnow().isoformat()
        }
        history_coll.insert_one(record)

        return render_template("detect_result.html", record=record)

    return render_template("detect.html")



@app.route('/yield', methods=['GET','POST'])
def yield_page():
    if 'user_id' not in session: return redirect(url_for('login'))
    if request.method=='POST':
        data = {'crop':request.form.get('crop'),'state':request.form.get('state'),'rainfall':float(request.form.get('rainfall',0)),'fertilizer':float(request.form.get('fertilizer',0))}
        result = predict_yield_ensemble(data)
        rec = {'user_id':session['user_id'],'input':data,'predicted_yield':float(result['ensemble_pred']),'models':result,'timestamp':datetime.utcnow().isoformat()}
        yield_coll.insert_one(rec)
        return render_template('yield_result.html', prediction=result)
    return render_template('yield.html')

def get_crop_scores(state, season, soil, ph, rainfall, temperature, humidity):
    # Dummy crop scoring logic (replace with ML later)
    crop_list = ["Wheat", "Rice", "Maize", "Soybean", "Cotton"]

    scores = {
        "Wheat": 0.8 * (10 - abs(ph - 6.5)) + 0.6 * (humidity/100) + 0.4,
        "Rice": 0.9 * (rainfall/200) + 0.5 * (humidity/100),
        "Maize": 0.7 * (temperature/40) + 0.8 * (ph/8),
        "Soybean": 0.6 * (humidity/100) + 0.7,
        "Cotton": 0.5 * (temperature/40) + 0.6 * (rainfall/200),
    }

    # Normalize to percentage
    max_value = max(scores.values())
    suggestions = [
        {"crop": crop, "score": round((value/max_value)*100, 2)}
        for crop, value in scores.items()
    ]

    # Sort descending
    return sorted(suggestions, key=lambda x: x["score"], reverse=True)


def _norm_input(s):
    return (s or "").strip().lower()

@app.route("/suggest", methods=["GET", "POST"])
def suggest():

    if request.method == "POST":

        # ------------------ Read form ------------------
        state = _norm_input(request.form.get("state"))
        season = _norm_input(request.form.get("season"))
        soil = _norm_input(request.form.get("soil"))
        unit = _norm_input(request.form.get("field_unit") or "acres")

        # ------------------ Field size ------------------
        try:
            fs = float(request.form.get("field_size", 0))
        except:
            fs = 0.0

        field_size_acres = fs * 2.47105 if unit == "hectares" else fs

        # ------------------ Climate defaults ------------------
        state_climate = {
            "madhya pradesh": {"temperature": 27, "humidity": 48, "rainfall": 1100},
            "maharashtra": {"temperature": 28, "humidity": 55, "rainfall": 1000},
            "karnataka": {"temperature": 27, "humidity": 60, "rainfall": 900},
            "uttar pradesh": {"temperature": 26, "humidity": 50, "rainfall": 800},
            "tamil nadu": {"temperature": 29, "humidity": 65, "rainfall": 750},
            "default": {"temperature": 27, "humidity": 55, "rainfall": 850}
        }

        soil_defaults = {
            "alluvial": {"N":50,"P":35,"K":40,"pH":7.0},
            "black":    {"N":60,"P":40,"K":45,"pH":7.5},
            "red":      {"N":35,"P":25,"K":30,"pH":6.5},
            "laterite": {"N":30,"P":20,"K":25,"pH":5.8},
            "sandy":    {"N":25,"P":18,"K":20,"pH":6.2},
            "clay":     {"N":45,"P":30,"K":35,"pH":6.8},
            "default":  {"N":40,"P":30,"K":35,"pH":7.0}
        }

        season_modifiers = {
            "kharif": 1.25, "rabi": 0.70, "zaid": 0.9,
            "summer": 0.60, "winter": 0.80
        }

        # ----------- Pick climate with fallback -----------
        climate = state_climate.get(state, state_climate["default"])
        soil_vals = soil_defaults.get(soil, soil_defaults["default"])

        temperature = float(climate["temperature"])
        humidity = float(climate["humidity"])
        rainfall = float(climate["rainfall"]) * float(season_modifiers.get(season, 1.0))

        # Hidden NP K + pH
        N, P, K = soil_vals["N"], soil_vals["P"], soil_vals["K"]
        pH = soil_vals["pH"]

        X_input = [[N, P, K, pH, rainfall, temperature, humidity]]

        print("\n===== DEBUG MODEL INPUT =====")
        print("State:", state, "Season:", season, "Soil:", soil)
        print("Vector:", X_input, "\n")

        # ------------------ ML Prediction ------------------
        probs = model.predict_proba(X_input)[0]

        # Map class index → crop name
        ml_pairs = []
        for idx, pr in enumerate(probs):
            try:
                crop = encoder.inverse_transform([idx])[0]
            except:
                crop = f"class_{idx}"
            ml_pairs.append((crop, float(pr)))

        # ------------------ Apply suitability ------------------
        final_scored = []
        final_json = []

        for crop, pr in ml_pairs:
            crop_l = crop.lower()

            if crop_l not in KAGGLE_CROPS:
                continue

            suit = combined_suitability(crop_l, season, soil, state, field_size_acres)
            final_score = pr * suit

            if final_score <= 0:
                continue

            final_scored.append((crop, final_score))
            final_json.append({"crop": crop, "score": round(final_score*100,2)})

        final_sorted = sorted(final_scored, key=lambda x: x[1], reverse=True)
        suggestions_sorted = [(c, round(s*100,2)) for c,s in final_sorted[:8]]

        # Save in DB
        record = {
            "user_id": session.get("user_id"),
            "timestamp": datetime.now(),
            "inputs": {
                "state": state, "season": season, "soil": soil,
                "field_size_acres": round(field_size_acres, 3)
            },
            "results": final_json[:8]
        }
        db.crop_suggestions_history.insert_one(record)

        return render_template("suggest_result.html",
                               suggestions=suggestions_sorted,
                               suggestions_json=final_json[:8])

    return render_template("suggest.html")




@app.route('/api/health')
def health():
    return jsonify({'status':'ok'})

if __name__=='__main__':
    app.run(debug=True)
