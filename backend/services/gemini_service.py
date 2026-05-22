# ============================================================
# Gemini API Service
# Handles all interactions with Google Gemini API
# ============================================================

import google.generativeai as genai
import asyncio
import json
import sys

sys.path.append("..")
from config import GEMINI_API_KEY, GEMINI_MODEL_NAME

# Configure the Gemini API
genai.configure(api_key=GEMINI_API_KEY)


class GeminiService:
    """
    Provides methods for interacting with the Google Gemini API:
      - Single response generation
      - Multiple response generation (for self-consistency)
      - LLM-as-Judge evaluation
    """

    def __init__(self):
        self.model = genai.GenerativeModel(GEMINI_MODEL_NAME)
        print(f"[API] Gemini service initialized with model: {GEMINI_MODEL_NAME}")

    async def generate_response(self, prompt: str) -> str:
        """
        Generate a single response from Gemini.

        Args:
            prompt: User's input prompt

        Returns:
            Generated text response
        """
        response = await asyncio.to_thread(
            self.model.generate_content, prompt
        )
        return response.text

    async def generate_multiple(self, prompt: str, n: int = 3) -> list[str]:
        """
        Generate multiple responses to the same prompt for self-consistency checking.

        Args:
            prompt: User's input prompt
            n: Number of responses to generate

        Returns:
            List of generated text responses
        """
        tasks = [self.generate_response(prompt) for _ in range(n)]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        # Filter out any failed responses
        valid_responses = [r for r in results if isinstance(r, str)]
        return valid_responses

    async def judge_response(self, prompt: str, response: str) -> dict:
        """
        Use Gemini as a hallucination judge - ask it to critically evaluate
        an AI-generated response for potential hallucinations.

        Args:
            prompt: The original user prompt
            response: The AI-generated response to evaluate

        Returns:
            dict with risk_score and detailed evaluation
        """
        judge_prompt = f"""You are an expert AI hallucination evaluator. Your job is to critically analyze an AI-generated response and identify potential hallucinations.

ORIGINAL USER PROMPT:
\"\"\"{prompt}\"\"\"

AI-GENERATED RESPONSE TO EVALUATE:
\"\"\"{response}\"\"\"

Analyze the response carefully and evaluate it on these criteria:

1. **Factual Accuracy** (0-100): Are the claims verifiable and likely correct? 100 = very high risk of inaccuracy.
2. **Logical Consistency** (0-100): Does the response contradict itself? 100 = highly contradictory.
3. **Source Reliability** (0-100): Does it cite vague, unverifiable, or potentially fabricated sources? 100 = very unreliable sources.
4. **Confidence Calibration** (0-100): Is the AI overconfident about uncertain or speculative claims? 100 = severely overconfident.

Also identify specific claims that appear suspicious or potentially hallucinated.

Respond ONLY with this exact JSON format, no other text:
{{
    "risk_score": <overall risk 0-100>,
    "factual_accuracy_risk": <0-100>,
    "logical_consistency_risk": <0-100>,
    "source_reliability_risk": <0-100>,
    "confidence_calibration_risk": <0-100>,
    "flagged_claims": ["suspicious claim 1", "suspicious claim 2"],
    "reasoning": "Brief 2-3 sentence explanation of your evaluation"
}}"""

        try:
            result = await self.generate_response(judge_prompt)

            # Clean markdown code blocks if present
            cleaned = result.strip()
            if cleaned.startswith("```"):
                # Remove first line (```json) and last line (```)
                lines = cleaned.split("\n")
                cleaned = "\n".join(lines[1:])
                if cleaned.rstrip().endswith("```"):
                    cleaned = cleaned.rstrip()[:-3]

            parsed = json.loads(cleaned.strip())

            # Ensure risk_score exists and is valid
            if "risk_score" not in parsed:
                sub_scores = [
                    parsed.get("factual_accuracy_risk", 50),
                    parsed.get("logical_consistency_risk", 50),
                    parsed.get("source_reliability_risk", 50),
                    parsed.get("confidence_calibration_risk", 50),
                ]
                parsed["risk_score"] = round(sum(sub_scores) / len(sub_scores))

            return parsed

        except (json.JSONDecodeError, Exception) as e:
            return {
                "risk_score": 50,
                "factual_accuracy_risk": 50,
                "logical_consistency_risk": 50,
                "source_reliability_risk": 50,
                "confidence_calibration_risk": 50,
                "flagged_claims": [],
                "reasoning": f"Could not parse judge response: {str(e)}",
            }
