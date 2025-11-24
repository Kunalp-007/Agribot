import os, cv2, numpy as np, pickle, json
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

def extract_features_from_image(image, size=(128,128)):
    img = cv2.resize(image, size)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0,1,2], None, [8,8,8], [0,180,0,256,0,256])
    hist = cv2.normalize(hist, hist).flatten()
    mean = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).mean()
    std = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).std()
    feats = np.concatenate([hist, np.array([mean, std])])
    return feats

def extract_features(image_path):
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError("Unable to read image: " + image_path)
    return extract_features_from_image(img)

def load_dataset_from_folder(folder):
    X, y = [], []
    labels = {}
    for i, cls in enumerate(sorted(os.listdir(folder))):
        cls_path = os.path.join(folder, cls)
        if not os.path.isdir(cls_path):
            continue
        labels[i] = cls
        for fname in os.listdir(cls_path):
            if fname.lower().endswith(('.png','.jpg','.jpeg')):
                path = os.path.join(cls_path, fname)
                try:
                    feats = extract_features(path)
                    X.append(feats); y.append(i)
                except Exception as e:
                    print("skip", path, e)
    import numpy as np
    return np.array(X), np.array(y), labels

def train_rf_nb(train_dir, out_dir='models', n_estimators=200):
    X, y, labels = load_dataset_from_folder(train_dir)
    if len(X)==0:
        raise ValueError('No training data')
    X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.2,random_state=42)
    rf = RandomForestClassifier(n_estimators=n_estimators, random_state=42)
    rf.fit(X_train, y_train)
    nb = GaussianNB(); nb.fit(X_train, y_train)
    rf_pred = rf.predict(X_test); nb_pred = nb.predict(X_test)
    rf_acc = accuracy_score(y_test, rf_pred); nb_acc = accuracy_score(y_test, nb_pred)
    with open(os.path.join(out_dir,'rf_model.pkl'),'wb') as f: pickle.dump(rf,f)
    with open(os.path.join(out_dir,'nb_model.pkl'),'wb') as f: pickle.dump(nb,f)
    with open(os.path.join(out_dir,'labels.json'),'w') as f: json.dump(labels,f,indent=2)
    return {'rf_acc':rf_acc,'nb_acc':nb_acc,'labels':labels}

def predict_rf_nb(image_path, models_dir='models'):
    with open(os.path.join(models_dir,'rf_model.pkl'),'rb') as f: rf=pickle.load(f)
    with open(os.path.join(models_dir,'nb_model.pkl'),'rb') as f: nb=pickle.load(f)
    with open(os.path.join(models_dir,'labels.json'),'r') as f: labels=json.load(f)
    feats = extract_features(image_path)
    rf_probs = rf.predict_proba([feats])[0] if hasattr(rf,'predict_proba') else None
    rf_pred = rf.predict([feats])[0]
    nb_probs = nb.predict_proba([feats])[0] if hasattr(nb,'predict_proba') else None
    nb_pred = nb.predict([feats])[0]
    rf_label = labels.get(str(int(rf_pred)), str(rf_pred))
    nb_label = labels.get(str(int(nb_pred)), str(nb_pred))
    rf_conf = float(rf_probs.max()) if rf_probs is not None else 1.0
    return rf_label, rf_conf, nb_label, nb_probs

def hybrid_predict(image_path, models_dir='models'):
    try:
        rf_label, rf_conf, nb_label, nb_probs = predict_rf_nb(image_path, models_dir=models_dir)
    except Exception as e:
        return ("RF/NB Error: "+str(e), 0.0)
    if rf_label==nb_label:
        return rf_label, rf_conf
    nb_conf = float(nb_probs.max()) if nb_probs is not None else 0.0
    if nb_conf>rf_conf:
        return nb_label, nb_conf*0.9
    return rf_label, rf_conf*0.9
