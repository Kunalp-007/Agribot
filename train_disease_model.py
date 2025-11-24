import os
import json
import numpy as np
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam

# --------------------------
# PATHS
# --------------------------
DATASET_DIR = r"PlantVillage"     # <--- Your folder inside project
MODEL_PATH = r"models/disease_model.h5"
LABELS_PATH = r"models/labels.json"

IMG_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 10

# --------------------------
# CHECK DATASET EXISTS
# --------------------------
if not os.path.exists(DATASET_DIR):
    raise FileNotFoundError(
        f"❌ Dataset folder not found at: {DATASET_DIR}\n"
        f"Make sure you placed the PlantVillage folder inside the project!"
    )

# --------------------------
# READ LABELS
# --------------------------
labels = sorted([folder for folder in os.listdir(DATASET_DIR)
                 if os.path.isdir(os.path.join(DATASET_DIR, folder))])

label_map = {i: label for i, label in enumerate(labels)}

# Save labels.json
os.makedirs("models", exist_ok=True)
with open(LABELS_PATH, "w") as f:
    json.dump({str(k): v for k, v in label_map.items()}, f, indent=4)

print("✔ Labels saved to labels.json")

# --------------------------
# DATA AUGMENTATION
# --------------------------
datagen = ImageDataGenerator(
    validation_split=0.2,
    rescale=1/255.,
    rotation_range=20,
    zoom_range=0.25,
    horizontal_flip=True,
    width_shift_range=0.1,
    height_shift_range=0.1
)

train_gen = datagen.flow_from_directory(
    DATASET_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    subset="training"
)

val_gen = datagen.flow_from_directory(
    DATASET_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    subset="validation"
)

# --------------------------
# BUILD MODEL
# --------------------------
base_model = MobileNetV2(weights="imagenet", include_top=False,
                         input_shape=(IMG_SIZE, IMG_SIZE, 3))
base_model.trainable = False  # Freeze base layers

x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dropout(0.3)(x)
x = Dense(256, activation="relu")(x)
output = Dense(len(labels), activation="softmax")(x)

model = Model(inputs=base_model.input, outputs=output)

model.compile(
    optimizer=Adam(learning_rate=0.0008),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# --------------------------
# TRAIN MODEL
# --------------------------
print("\n🔥 Training started...\n")

history = model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=EPOCHS
)

# --------------------------
# SAVE MODEL
# --------------------------
model.save(MODEL_PATH)
print("✔ Disease Model Saved:", MODEL_PATH)
print("✔ Total Classes:", len(labels))
print("✔ Training Complete!")
