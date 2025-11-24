import os
import numpy as np
try:
    from tensorflow.keras.preprocessing import image as kimage
    from tensorflow.keras.models import load_model
except Exception:
    kimage=None; load_model=None
from utils.rf_nb import hybrid_predict
MODEL_PATH = os.path.join(os.path.dirname(__file__),'..','models','disease_model.h5')
LABELS_PATH = os.path.join(os.path.dirname(__file__),'..','models','labels.json')

def predict_disease(image_path, app=None):
    # try DL model
    try:
        if load_model and os.path.exists(MODEL_PATH):
            model = load_model(MODEL_PATH)
            img = kimage.load_img(image_path, target_size=(224,224))
            x = kimage.img_to_array(img)/255.0
            x = np.expand_dims(x,0)
            preds = model.predict(x)[0]
            idx = int(preds.argmax()); conf = float(preds[idx])
            label = str(idx)
            if os.path.exists(LABELS_PATH):
                import json
                with open(LABELS_PATH,'r') as f: labels=json.load(f); label=labels.get(str(idx),label)
            return label, conf
    except Exception:
        pass
    # fallback RF+NB hybrid
    try:
        label, conf = hybrid_predict(image_path, models_dir=os.path.join(os.path.dirname(__file__),'..','models'))
        return label, conf
    except Exception as e:
        return (f"Error: {e}", 0.0)
