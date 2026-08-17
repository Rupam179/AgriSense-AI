"""
Tool functions the Gemini agent can call.
"""

import os
import requests
from dotenv import load_dotenv

load_dotenv()
WEATHER_KEY = os.getenv("OPENWEATHER_API_KEY")


def get_weather(city: str) -> dict:
    """Fetch current weather for a city, useful for spray/irrigation timing advice."""
    if not WEATHER_KEY:
        return {"temp_c": 28, "humidity_pct": 65, "condition": "partly cloudy (demo mode — set OPENWEATHER_API_KEY)"}
    url = f"https://api.openweathermap.org/data/2.5/weather?q={city}&appid={WEATHER_KEY}&units=metric"
    try:
        r = requests.get(url, timeout=10).json()
        return {
            "temp_c": r.get("main", {}).get("temp"),
            "humidity_pct": r.get("main", {}).get("humidity"),
            "condition": r.get("weather", [{}])[0].get("description"),
        }
    except Exception as e:
        return {"error": str(e)}


def get_market_price(crop: str) -> dict:
    """Look up the current market price per kg for a crop."""
    prices = {
        "tomato": 18, "potato": 12, "onion": 22,
        "wheat": 24, "rice": 20, "pepper": 80,
        "chilli": 60, "brinjal": 15, "cabbage": 10,
    }
    return {"crop": crop, "price_per_kg_inr": prices.get(crop.lower(), "unknown")}


def get_fertilizer_advice(disease_label: str) -> str:
    """Return treatment/fertilizer advice for a diagnosed crop disease label."""
    advice_db = {
        "Tomato___Early_blight": "Apply copper-based fungicide every 7 days; remove lower infected leaves; avoid overhead watering; mulch around base.",
        "Tomato___Late_blight": "Use chlorothalonil or copper fungicide immediately; improve air circulation; remove and destroy infected plants.",
        "Tomato___Bacterial_spot": "Apply copper bactericide; use disease-free seeds; avoid working in wet fields.",
        "Tomato___Leaf_Miner": "Use neem oil spray; introduce natural predators; remove heavily infested leaves.",
        "Tomato___Septoria_leaf_spot": "Apply mancozeb fungicide; remove infected leaves; avoid wetting foliage when watering.",
        "Tomato___Spider_mites Two-spotted_spider_mite": "Spray with neem oil or insecticidal soap; increase humidity; avoid dusty conditions.",
        "Tomato___Target_Spot": "Apply azoxystrobin fungicide; improve drainage; rotate crops next season.",
        "Tomato___Tomato_Yellow_Leaf_Curl_Virus": "No cure — remove infected plants immediately; control whitefly with yellow sticky traps and neem oil.",
        "Tomato___Tomato_mosaic_virus": "No cure — remove infected plants; disinfect tools; control aphids; use resistant varieties next season.",
        "Tomato___healthy": "Your tomato plant looks healthy! Maintain regular watering, balanced NPK fertilizer, and monitor weekly.",
        "Potato___Early_blight": "Rotate crops yearly; apply mancozeb-based fungicide at first sign of spots; remove infected leaves.",
        "Potato___Late_blight": "Use mancozeb spray immediately; remove and destroy infected leaves; avoid wet foliage; harvest early if severe.",
        "Potato___healthy": "Your potato plant looks healthy! Ensure proper hilling, consistent moisture, and watch for pests.",
        "Pepper,_bell___Bacterial_spot": "Apply copper-based bactericide; use disease-free seeds; avoid overhead irrigation.",
        "Pepper,_bell___healthy": "Your pepper plant looks healthy! Maintain consistent watering and apply balanced fertilizer monthly.",
    }
    return advice_db.get(
        disease_label,
        "No specific entry found — consult your local Krishi Vigyan Kendra (KVK) agricultural extension office for guidance.",
    )
