import pandas as pd
import random
import numpy as np

# -----------------------------
# CROP META INFORMATION
# -----------------------------
crop_info = {
    "rice":       {"season": ["kharif"],      "temp": (24, 32), "rain": (1000, 2500), "soil": ["alluvial", "clay"]},
    "wheat":      {"season": ["rabi"],        "temp": (10, 25), "rain": (300, 900),   "soil": ["alluvial", "black"]},
    "maize":      {"season": ["kharif"],      "temp": (18, 27), "rain": (500, 700),   "soil": ["alluvial", "red"]},
    "sugarcane":  {"season": ["annual"],      "temp": (20, 35), "rain": (1100, 1500), "soil": ["alluvial", "black"]},
    "cotton":     {"season": ["kharif"],      "temp": (25, 35), "rain": (600, 800),   "soil": ["black", "red"]},
    "pulses":     {"season": ["kharif","rabi"],"temp": (20, 28),"rain": (400, 700),   "soil": ["alluvial", "red"]},
    "oilseeds":   {"season": ["kharif"],      "temp": (22, 28), "rain": (400, 700),   "soil": ["black", "red"]},
    "tea":        {"season": ["annual"],      "temp": (20, 30), "rain": (1500, 2500), "soil": ["laterite"]},
    "coffee":     {"season": ["winter"],      "temp": (15, 25), "rain": (1200, 2000), "soil": ["laterite"]},
    "jute":       {"season": ["kharif"],      "temp": (24, 37), "rain": (1500, 2000), "soil": ["alluvial"]},
    "millets":    {"season": ["kharif"],      "temp": (25, 32), "rain": (300, 500),   "soil": ["sandy", "red"]},
    "groundnut":  {"season": ["kharif"],      "temp": (20, 30), "rain": (500, 800),   "soil": ["sandy", "red"]},
    "soybean":    {"season": ["kharif"],      "temp": (20, 30), "rain": (600, 900),   "soil": ["black"]},
    "mustard":    {"season": ["rabi"],        "temp": (10, 25), "rain": (350, 800),   "soil": ["alluvial"]},
    "tobacco":    {"season": ["rabi","summer"],"temp": (20, 28),"rain": (400, 600),   "soil": ["black","red"]},
}

soil_npk_defaults = {
    "alluvial": (50, 35, 40, 7.0),
    "black":    (60, 40, 45, 7.5),
    "red":      (35, 25, 30, 6.3),
    "laterite": (25, 20, 22, 5.5),
    "sandy":    (20, 18, 20, 6.0),
    "clay":     (45, 32, 38, 6.8),
}

seasons_all = ["kharif", "rabi", "zaid", "summer", "winter"]

# Generate dataset
rows = []

for crop, info in crop_info.items():
    for _ in range(1200):  # number of samples per crop
        season = random.choice(info["season"])

        # soil
        soil = random.choice(info["soil"])

        # climate realistic
        temp = round(random.uniform(*info["temp"]), 2)
        rain = random.randint(*info["rain"])
        humidity = random.randint(40, 85)

        # NPK
        N, P, K, ph = soil_npk_defaults[soil]
        N += random.randint(-5, 5)
        P += random.randint(-4, 4)
        K += random.randint(-4, 4)
        ph = round(ph + random.uniform(-0.2, 0.2), 2)

        # Field size logic
        if crop in ["pulses", "groundnut", "millets"]:
            field = round(random.uniform(0.5, 3.0), 2)
        elif crop in ["rice", "wheat", "maize"]:
            field = round(random.uniform(1.0, 5.0), 2)
        else:
            field = round(random.uniform(2.0, 10.0), 2)

        rows.append([
            season, soil, field, N, P, K, ph, temp, humidity, rain, crop
        ])

df = pd.DataFrame(rows, columns=[
    "season","soil_type","field_size_acres","N","P","K","ph",
    "temperature","humidity","rainfall","label"
])

df.to_csv("realistic_crop_dataset.csv", index=False)
print("Generated realistic_crop_dataset.csv with", len(df), "rows.")
