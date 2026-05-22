# ============================================================
# AI Hallucination Risk Predictor - Configuration
# ============================================================

import os
from dotenv import load_dotenv

# Load environment variables from .env file (if present)
load_dotenv()

# ---- Gemini API Key ----
# Set GEMINI_API_KEY in your .env file or as an environment variable
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
if not GEMINI_API_KEY:
    raise ValueError(
        "GEMINI_API_KEY is not set. "
        "Create a .env file with GEMINI_API_KEY=your_key, "
        "or set the environment variable before running."
    )

# ---- Gemini Model ----
GEMINI_MODEL_NAME = "gemini-2.5-flash"

# ---- Scoring Weights (must sum to 1.0) ----
SCORING_WEIGHTS = {
    "hallucination_model": 0.35,   # Vectara DeBERTa cross-encoder
    "nli_model": 0.15,             # NLI contradiction detection
    "self_consistency": 0.20,      # Multi-response consistency
    "llm_judge": 0.20,             # Gemini self-evaluation
    "linguistic": 0.10,            # Linguistic heuristic analysis
}

# ---- HuggingFace Model Names ----
HALLUCINATION_MODEL_NAME = "vectara/hallucination_evaluation_model"
NLI_MODEL_NAME = "cross-encoder/nli-distilroberta-base"
SENTENCE_MODEL_NAME = "all-MiniLM-L6-v2"

# ---- Server Config ----
HOST = "0.0.0.0"
PORT = 8000
