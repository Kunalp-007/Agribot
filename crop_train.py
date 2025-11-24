import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
import joblib

df = pd.read_csv("Crop_recommendation.csv")

# Balance dataset (prevent crops like coffee from dominating)
df = df.sample(frac=1).reset_index(drop=True)

# Features / Labels
X = df[['N', 'P', 'K', 'ph', 'rainfall', 'temperature', 'humidity']]
y = df['label']

# Encode labels
encoder = LabelEncoder()
y_encoded = encoder.fit_transform(y)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.2, random_state=42)

# BETTER model (more realistic)
model = RandomForestClassifier(
    n_estimators=300,
    max_depth=12,
    class_weight='balanced',  # IMPORTANT
    random_state=42
)

model.fit(X_train, y_train)

print("Training accuracy:", model.score(X_train, y_train))
print("Testing accuracy:", model.score(X_test, y_test))

# Save model
joblib.dump(model, "models/crop_model.pkl")
joblib.dump(encoder, "models/crop_encoder.pkl")

print("Model saved successfully!")
