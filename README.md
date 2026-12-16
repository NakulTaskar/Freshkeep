# 🥬 FreshKeep
### A Multimodal GenAI System for Zero-Waste Food Management

FreshKeep is an AI-powered web application that helps households reduce food waste. Users upload photos of their refrigerator, pantry or groceries. Google Gemini identifies the food items, estimates freshness and shelf life, and generates personalised zero-waste meal plans, recipes, preservation tips and shopping lists.

> B.Tech Final Year Project

---

## ✨ Features

- **Multimodal food recognition**: upload one or more fridge, pantry or grocery images, analysed by Google Gemini.
- **Detailed item detection**: food name, category, estimated quantity, visible freshness and estimated remaining shelf life.
- **Editable inventory with human confirmation**: review and correct AI results before planning.
- **Personalised planning**: household size, dietary preferences, allergies and a planning duration of 1 to 14 days.
- **Earliest Expiry First (EEF) prioritisation**: items closest to expiry are used first.
- **AI zero-waste recipes**: ingredients, preparation time and step-by-step cooking instructions.
- **Day-wise meal schedule**: breakfast, lunch and dinner for every day.
- **Food preservation recommendations** to extend shelf life.
- **Shopping-gap list** of items needed to complete the plan.
- **Scan history** stored in SQLite.
- **Food safety**: visibly spoiled items are excluded from recipes, and safety disclaimers are shown.

---

## 🏗️ System Architecture

**Stage 1: Food Detection**
Image upload → Preprocessing (validation, orientation fix, resize) → Gemini multimodal detection → JSON validation → Editable inventory → Human confirmation

**Stage 2: Plan Generation**
Confirmed inventory → Earliest Expiry First sorting → Gemini plan generation → JSON validation → Results dashboard → SQLite storage

Every Gemini response is returned as structured JSON and validated. Each call is retried up to **3 times**, and the reason for rejection is sent back to the model on each retry.

---

## 🛠️ Tech Stack

| Component | Technology |
|---|---|
| Language | Python |
| Frontend / UI | Streamlit + Custom CSS |
| AI Model | Google Gemini Flash (`google-genai` SDK) |
| Image Processing | Pillow |
| Database | SQLite |
| Data Handling | Pandas |
| Deployment | Streamlit Community Cloud |

---

## 📱 Application Pages

1. **Dashboard**: summary metrics and urgency overview
2. **Scan**: upload and analyse food images
3. **Inventory**: edit and confirm detected items
4. **Planner**: set household preferences and generate a plan
5. **Recipes**: AI-generated zero-waste recipe cards
6. **Preservation**: storage and preservation tips
7. **Shopping List**: items needed to fill gaps
8. **History**: past scans and plans

---

## 🚀 Deployment

1. Fork or clone this repository.
2. Go to [share.streamlit.io](https://share.streamlit.io) and create a new app from this repo with `app.py` as the main file.
3. In **Advanced settings → Secrets**, add:
```toml
GEMINI_API_KEY = "your-gemini-api-key"
GEMINI_MODEL = "gemini-flash-latest"
```
4. Click **Deploy**.

Get a free Gemini API key from [Google AI Studio](https://aistudio.google.com).

---

## 📂 Project Structure

```
├── app.py             # Complete application
├── requirements.txt   # Python dependencies
└── README.md
```

---

## ⚠️ Disclaimer

Freshness and shelf-life estimates are AI-generated from visible cues only and may not be accurate. Always check food by smell, texture and expiry date before eating. Discard anything that looks or smells spoiled.

> On Streamlit Cloud, local SQLite storage resets when the app restarts. Plans can be downloaded as JSON from the History page.
