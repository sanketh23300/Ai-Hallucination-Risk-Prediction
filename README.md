# AI Hallucination Risk Predictor

> **B.E. AIML Final Year Project** — A full-stack web application that predicts the hallucination risk of AI-generated responses using pre-trained ML models and multi-method analysis.

## Overview

This system takes a user prompt, sends it to Google Gemini, and analyzes the AI-generated response for hallucination risk using **5 different detection methods** (including 2 pre-trained ML models). It produces a risk score from **0 to 100** with a detailed breakdown.

## Architecture

```
┌──────────────────────────────────────────────────┐
│                Frontend (HTML/CSS/JS)             │
│   Prompt Input → Response Display → Score Gauge   │
└────────────────────┬─────────────────────────────┘
                     │ REST API (POST /analyze)
┌────────────────────▼─────────────────────────────┐
│              Backend (Python FastAPI)              │
│                                                   │
│   ┌─────────────────────────────────────────────┐ │
│   │       Hallucination Detection Engine        │ │
│   │                                             │ │
│   │   1. Vectara DeBERTa Model (35%)     [ML]   │ │
│   │   2. NLI Contradiction Model (15%)   [ML]   │ │
│   │   3. Self-Consistency Check  (20%)          │ │
│   │   4. LLM-as-Judge           (20%)          │ │
│   │   5. Linguistic Analysis    (10%)          │ │
│   │                                             │ │
│   │   → Weighted Aggregation → Score (0-100)    │ │
│   └─────────────────────────────────────────────┘ │
└───────────────────────────────────────────────────┘
```

## Scoring Methods

| Method | Weight | Type | Description |
|--------|--------|------|-------------|
| **Vectara Hallucination Model** | 35% | ML (Pre-trained) | DeBERTa cross-encoder scoring factual consistency between prompt and response |
| **NLI Contradiction Detection** | 15% | ML (Pre-trained) | DeBERTa-v3 NLI model detecting internal contradictions between response sentences |
| **Self-Consistency Check** | 20% | Algorithmic | Generates 3+ responses to same prompt, measures semantic similarity |
| **LLM-as-Judge** | 20% | API-based | Uses Gemini to critically evaluate the response for hallucination indicators |
| **Linguistic Analysis** | 10% | Heuristic | Detects hedge words, overconfidence markers, vague references, fabrication patterns |

## Tech Stack

- **Frontend**: HTML5, CSS3 (Dark mode + Glassmorphism), Vanilla JavaScript
- **Backend**: Python 3.10+, FastAPI, Uvicorn
- **ML Models**: HuggingFace Transformers, Sentence-Transformers
- **AI API**: Google Gemini 2.0 Flash
- **NLP**: Regular expressions, sentence tokenization

## Setup & Installation

### 1. Clone / navigate to the project

```bash
cd FINAL_PROJECT
```

### 2. Create a virtual environment

```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r backend/requirements.txt
```

### 4. Add your Gemini API key

Edit `backend/config.py` and replace `YOUR_GEMINI_API_KEY_HERE` with your actual API key:

```python
GEMINI_API_KEY = "your-actual-api-key"
```

### 5. Run the server

```bash
cd backend
python main.py
```

The server will start at `http://localhost:8000`.
The frontend is served automatically at `http://localhost:8000`.

> **Note**: The first run will download ~1.5GB of ML models from HuggingFace. This is a one-time download.

## API Endpoints

### `POST /analyze`

Analyze a prompt for hallucination risk.

**Request:**
```json
{ "prompt": "Who invented the internet?" }
```

**Response:**
```json
{
    "prompt": "Who invented the internet?",
    "response": "The internet was...",
    "hallucination_score": 32.5,
    "risk_level": "MODERATE",
    "breakdown": { ... }
}
```

### `GET /health`

Health check endpoint.

## Risk Levels

| Score Range | Risk Level | Meaning |
|-------------|-----------|---------|
| 0 - 19 | LOW | Response is likely factually consistent |
| 20 - 39 | MODERATE | Some hallucination indicators detected |
| 40 - 59 | ELEVATED | Significant hallucination risk |
| 60 - 79 | HIGH | Strong hallucination indicators present |
| 80 - 100 | CRITICAL | Response is very likely hallucinated |

## Project Structure

```
FINAL_PROJECT/
├── backend/
│   ├── main.py                     # FastAPI entry point
│   ├── config.py                   # Configuration & API keys
│   ├── requirements.txt            # Python dependencies
│   ├── models/
│   │   ├── hallucination_model.py  # Vectara DeBERTa model
│   │   ├── nli_model.py            # NLI contradiction detector
│   │   └── linguistic.py           # Linguistic heuristic analyzer
│   └── services/
│       ├── gemini_service.py       # Google Gemini API integration
│       └── scorer.py               # Main scoring orchestrator
├── frontend/
│   ├── index.html                  # Main UI page
│   ├── style.css                   # Premium dark-mode styles
│   └── script.js                   # Frontend logic
└── README.md
```

## License

This project is developed as part of a B.E. AIML final year academic project.
