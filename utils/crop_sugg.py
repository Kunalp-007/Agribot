import os, json
# Placeholder: a simple rule-based suggestion engine plus optional ML model hook
PREFERRED = {
    ('Punjab','Rabi'): ['Wheat','Barley'],
    ('Punjab','Kharif'): ['Rice','Maize'],
    ('Maharashtra','Kharif'): ['Cotton','Soybean']
}

def suggest_crops(info):
    state = info.get('state'); season = info.get('season'); soil = info.get('soil')
    key = (state, season)
    if key in PREFERRED:
        return PREFERRED[key]
    # fallback generic suggestions by soil
    if soil and 'sandy' in soil.lower():
        return ['Pearl Millet','Groundnut']
    return ['Maize','Wheat','Pulses']
