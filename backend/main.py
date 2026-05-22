# ============================================================
# AI Hallucination Risk Predictor - FastAPI Backend
# ============================================================

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import uvicorn
import os

from services.scorer import HallucinationScorer
from config import HOST, PORT


# ---- App Setup ----
app = FastAPI(
    title="AI Hallucination Risk Predictor",
    description="Predicts hallucination risk in AI-generated responses using ML models",
    version="1.0.0",
)

# CORS - allow frontend to call the API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---- Global State ----
scorer: HallucinationScorer | None = None


# ---- Startup Event ----
@app.on_event("startup")
async def startup_event():
    """Load all ML models on server startup."""
    global scorer
    try:
        scorer = HallucinationScorer()
    except Exception as e:
        print(f"[ERROR] Failed to load models: {e}")
        raise


# ---- Request/Response Models ----
class AnalyzeRequest(BaseModel):
    prompt: str


class HealthResponse(BaseModel):
    status: str
    models_loaded: bool


# ---- API Endpoints ----
@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    return {
        "status": "ok",
        "models_loaded": scorer is not None,
    }


@app.post("/analyze")
async def analyze_prompt(request: AnalyzeRequest):
    """
    Main analysis endpoint.

    Accepts a user prompt, generates an AI response via Gemini,
    and runs the full hallucination detection pipeline.

    Returns:
        - prompt: The original prompt
        - response: AI-generated response
        - hallucination_score: 0-100 risk score
        - risk_level: LOW/MODERATE/ELEVATED/HIGH/CRITICAL
        - breakdown: Per-method scores and details
    """
    if scorer is None:
        raise HTTPException(
            status_code=503,
            detail="Models are still loading. Please try again in a moment.",
        )

    if not request.prompt.strip():
        raise HTTPException(
            status_code=400,
            detail="Prompt cannot be empty.",
        )

    try:
        result = await scorer.analyze(request.prompt)
        return result
    except Exception as e:
        print(f"[ERROR] Analysis failed: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Analysis failed: {str(e)}",
        )


# ---- Serve Frontend Static Files ----
frontend_dir = os.path.join(os.path.dirname(__file__), "..", "frontend")
if os.path.isdir(frontend_dir):
    app.mount("/", StaticFiles(directory=frontend_dir, html=True), name="frontend")


# ---- Run Server ----
if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host=HOST,
        port=PORT,
        reload=True,
    )
