# 🌱 AgriSense AI

An agentic crop advisory system: a CNN diagnoses crop leaf disease from a photo, and a Gemini-powered AI agent fetches live weather, market prices, and fertilizer advice to give farmers practical, localized next steps — in their own language.

**Live Demo:** https://agrisense-ai.netlify.app

**Tech Stack:**
- Frontend: HTML + CSS + Vanilla JS (deployed on Netlify)
- Backend: FastAPI + Python (deployed on Render)
- AI: Google Gemini 2.0 Flash (agentic tool-calling)
- CV Model: MobileNetV2 (TensorFlow/Keras) — falls back to mock in demo mode

---

## Features
- 📸 Upload a crop leaf photo
- 🧠 CNN diagnoses disease with confidence score
- 🤖 Gemini agent calls weather + market price tools
- 💡 Actionable numbered advice in 7 Indian languages
- 🌦️ Live weather via OpenWeatherMap API
- 💰 Market price lookup (INR/kg)

---

## Quick Start (Local)

```bash
git clone https://github.com/Rupam179/AgriSense-AI.git
cd AgriSense-AI
python -m venv venv
venv\Scripts\activate        # Windows
pip install -r requirements.txt
cp .env.example .env         # fill in your API keys
uvicorn src.api.main:app --reload
```

Open `frontend/index.html` in your browser.

---

## API Keys Needed

| Key | Where to get |
|---|---|
| `GEMINI_API_KEY` | [aistudio.google.com](https://aistudio.google.com) → Get API Key |
| `OPENWEATHER_API_KEY` | [openweathermap.org](https://openweathermap.org/api) → Free tier |

---

## Deploy

### Backend → Render
1. Push to GitHub
2. Render → New Web Service → connect repo
3. Build: `pip install -r requirements.txt`
4. Start: `uvicorn src.api.main:app --host 0.0.0.0 --port $PORT`
5. Add env vars: `GEMINI_API_KEY`, `OPENWEATHER_API_KEY`, `FRONTEND_URL`

### Frontend → Netlify
1. Netlify → Add New Site → import from GitHub
2. Publish directory: `frontend`
3. Deploy — done!
4. Update `API_URL` in `frontend/index.html` to your Render backend URL

---

## Project Structure

```
AgriSense-AI/
├── frontend/
│   └── index.html          ← Full UI
├── src/
│   ├── api/main.py         ← FastAPI backend
│   ├── agent/
│   │   ├── agent.py        ← Gemini agentic loop
│   │   └── tools.py        ← Weather, market, fertilizer tools
│   └── cv_model/
│       ├── train.py        ← MobileNetV2 training
│       ├── predict.py      ← Inference (with mock fallback)
│       └── evaluate.py     ← Metrics + confusion matrix
├── models/
│   └── class_names.txt     ← Disease class labels
├── requirements.txt
├── render.yaml
├── Procfile
└── netlify.toml
```
