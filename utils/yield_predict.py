import os, pickle, numpy as np
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
# optional xgboost if installed
def _load_model(path):
    if os.path.exists(path):
        with open(path,'rb') as f: return pickle.load(f)
    return None

def predict_yield_ensemble(features, models_dir='models'):
    # features: dict with rainfall, fertilizer, maybe encoded crop/state
    # load models if present
    rf = _load_model(os.path.join(models_dir,'yield_rf.pkl'))
    gb = _load_model(os.path.join(models_dir,'yield_gb.pkl'))
    xgb = _load_model(os.path.join(models_dir,'yield_xgb.pkl'))  # optional
    # simple feature vector
    X = [features.get('rainfall',0), features.get('fertilizer',0)]
    preds = {}
    if rf is not None:
        preds['rf'] = float(rf.predict([X])[0])
    if gb is not None:
        preds['gb'] = float(gb.predict([X])[0])
    if xgb is not None:
        try: preds['xgb'] = float(xgb.predict([X])[0])
        except: pass
    # ensemble: average available preds
    if preds:
        ensemble = sum(preds.values())/len(preds)
    else:
        # fallback heuristic
        ensemble = round(20.0 + 0.05*features.get('rainfall',0) + 0.1*features.get('fertilizer',0),2)
    return {'models':preds, 'ensemble_pred':ensemble}
