import pandas as pd
import joblib
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

df = pd.read_csv("realistic_crop_dataset.csv")
df.loc[df['label'].str.lower() == 'sugarcane', 'season'] = 'kharif'

X = df[["N","P","K","ph","rainfall","temperature","humidity"]]
y = df["label"]

encoder = LabelEncoder()
y_enc = encoder.fit_transform(y)

X_train, X_test, y_train, y_test = train_test_split(
    X, y_enc, test_size=0.2, random_state=42, stratify=y_enc
)

model = RandomForestClassifier(
    n_estimators=350,
    max_depth=20,
    min_samples_split=4,
    min_samples_leaf=2,
    random_state=42
)

model.fit(X_train, y_train)

acc = model.score(X_test, y_test)
print("\n🔥 TEST ACCURACY:", acc)

joblib.dump(model, "models/crop_model.pkl")
joblib.dump(encoder, "models/crop_encoder.pkl")
print("Saved model and encoder.")
