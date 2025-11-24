import requests, time, json, os
def get_weather_api(api_key, lat, lon):
    if not api_key: return {'error':'missing_api_key'}
    url = f"https://api.openweathermap.org/data/2.5/weather?lat={lat}&lon={lon}&appid={api_key}&units=metric"
    r = requests.get(url, timeout=10)
    if r.status_code==200: return r.json()
    return {'error':f'status_{r.status_code}'}

def fetch_market_prices_api(cfg, commodity='Wheat', state=None):
    # cfg may contain DATA_GOV_RESOURCE_ID or MARKET_API_URL
    if cfg.get('MARKET_API_URL'):
        try:
            r = requests.get(cfg['MARKET_API_URL'], timeout=10, params={'commodity':commodity,'state':state})
            if r.status_code==200: return r.json()
        except: pass
    # fallback demo
    return [{'commodity':commodity,'state':state or 'All','modal_price':1800,'date':time.strftime('%Y-%m-%d')}]
