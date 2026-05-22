# ============================================================
# Hallucination Scoring Orchestrator
# Combines all 5 scoring methods into a unified risk score
# ============================================================

import asyncio
import numpy as np
from sentence_transformers import SentenceTransformer
from scipy.spatial.distance import cosine
import sys

sys.path.append("..")
from config import SCORING_WEIGHTS, SENTENCE_MODEL_NAME
from models.hallucination_model import HallucinationModel
from models.nli_model import NLIModel
from models.linguistic import LinguisticAnalyzer
from services.gemini_service import GeminiService


class HallucinationScorer:
    """
    Main orchestrator that runs all 5 hallucination detection methods
    and produces a weighted aggregate risk score (0-100).

    Scoring Methods:
        1. Vectara Hallucination Model (35%) - ML-based factual consistency
        2. NLI Contradiction Detection (15%) - ML-based internal contradictions
        3. Self-Consistency Check (20%)      - Multi-response agreement
        4. LLM-as-Judge (20%)                - Gemini self-evaluation
        5. Linguistic Analysis (10%)         - Heuristic pattern detection
    """

    def __init__(self):
        print("\n" + "=" * 60)
        print("  AI Hallucination Risk Predictor - Loading Models")
        print("=" * 60)

        # Initialize all scoring components
        self.gemini = GeminiService()
        self.hallucination_model = HallucinationModel()
        self.nli_model = NLIModel()
        self.linguistic = LinguisticAnalyzer()

        print("[ML] Loading Sentence Transformer for similarity...")
        self.sentence_model = SentenceTransformer(SENTENCE_MODEL_NAME)
        print("[ML] Sentence Transformer loaded.")

        print("=" * 60)
        print("  All models loaded successfully!")
        print("=" * 60 + "\n")

    async def analyze(self, prompt: str) -> dict:
        """
        Full hallucination analysis pipeline.

        1. Generate primary response from Gemini
        2. Run all 5 scoring methods
        3. Compute weighted aggregate score
        4. Return comprehensive results

        Args:
            prompt: User's input prompt

        Returns:
            dict with response, hallucination_score, risk_level, and breakdown
        """

        # Step 1: Get primary response from Gemini
        print(f"\n[ANALYZE] Processing prompt: {prompt[:80]}...")
        response = await self.gemini.generate_response(prompt)
        print(f"[ANALYZE] Got response ({len(response)} chars)")

        # Step 2: Run all scoring methods
        # ML models are CPU-bound, so run them in threads
        # API-based methods are I/O-bound, run them as async tasks
        print("[ANALYZE] Running hallucination detection pipeline...")

        # Run ML models in thread pool (CPU-bound)
        hallucination_task = asyncio.to_thread(
            self.hallucination_model.score, prompt, response
        )
        nli_task = asyncio.to_thread(
            self.nli_model.score, response
        )

        # Run API-based methods (I/O-bound)
        consistency_task = self._self_consistency_check(prompt, response)
        judge_task = self.gemini.judge_response(prompt, response)

        # Run linguistic analysis (fast, CPU-bound but trivial)
        linguistic_result = self.linguistic.score(response)

        # Await all concurrent tasks
        hallucination_result, nli_result, consistency_result, judge_result = (
            await asyncio.gather(
                hallucination_task,
                nli_task,
                consistency_task,
                judge_task,
            )
        )

        print("[ANALYZE] All scoring methods complete.")

        # Step 3: Aggregate weighted scores
        method_scores = {
            "hallucination_model": hallucination_result["risk_score"],
            "nli_model": nli_result["risk_score"],
            "self_consistency": consistency_result["risk_score"],
            "llm_judge": judge_result.get("risk_score", 50),
            "linguistic": linguistic_result["risk_score"],
        }

        # Compute final weighted score
        final_score = sum(
            method_scores[method] * weight
            for method, weight in SCORING_WEIGHTS.items()
        )
        final_score = round(max(0, min(100, final_score)), 1)

        risk_level = self._get_risk_level(final_score)
        print(f"[ANALYZE] Final score: {final_score}/100 ({risk_level})")

        # Step 4: Build comprehensive result
        return {
            "prompt": prompt,
            "response": response,
            "hallucination_score": final_score,
            "risk_level": risk_level,
            "breakdown": {
                "hallucination_model": {
                    "name": "ML: Factual Consistency (Vectara DeBERTa)",
                    "score": round(method_scores["hallucination_model"], 1),
                    "weight": SCORING_WEIGHTS["hallucination_model"],
                    "weighted_contribution": round(
                        method_scores["hallucination_model"] * SCORING_WEIGHTS["hallucination_model"], 1
                    ),
                    "details": hallucination_result,
                },
                "nli_contradiction": {
                    "name": "ML: Contradiction Detection (NLI DeBERTa)",
                    "score": round(method_scores["nli_model"], 1),
                    "weight": SCORING_WEIGHTS["nli_model"],
                    "weighted_contribution": round(
                        method_scores["nli_model"] * SCORING_WEIGHTS["nli_model"], 1
                    ),
                    "details": nli_result,
                },
                "self_consistency": {
                    "name": "Self-Consistency Analysis",
                    "score": round(method_scores["self_consistency"], 1),
                    "weight": SCORING_WEIGHTS["self_consistency"],
                    "weighted_contribution": round(
                        method_scores["self_consistency"] * SCORING_WEIGHTS["self_consistency"], 1
                    ),
                    "details": consistency_result,
                },
                "llm_judge": {
                    "name": "LLM-as-Judge (Gemini)",
                    "score": round(method_scores["llm_judge"], 1),
                    "weight": SCORING_WEIGHTS["llm_judge"],
                    "weighted_contribution": round(
                        method_scores["llm_judge"] * SCORING_WEIGHTS["llm_judge"], 1
                    ),
                    "details": judge_result,
                },
                "linguistic": {
                    "name": "Linguistic Pattern Analysis",
                    "score": round(method_scores["linguistic"], 1),
                    "weight": SCORING_WEIGHTS["linguistic"],
                    "weighted_contribution": round(
                        method_scores["linguistic"] * SCORING_WEIGHTS["linguistic"], 1
                    ),
                    "details": linguistic_result,
                },
            },
        }

    async def _self_consistency_check(
        self, prompt: str, original_response: str
    ) -> dict:
        """
        Self-consistency check: generate multiple responses to the same prompt
        and measure semantic similarity. Low agreement = high hallucination risk.

        Args:
            prompt: The original user prompt
            original_response: The primary AI response

        Returns:
            dict with risk_score and similarity metrics
        """
        print("[CONSISTENCY] Generating multiple responses...")

        try:
            additional_responses = await self.gemini.generate_multiple(prompt, n=3)
        except Exception as e:
            return {
                "risk_score": 50.0,
                "avg_similarity": 0.5,
                "num_responses": 1,
                "pairwise_similarities": [],
                "details": f"Failed to generate multiple responses: {str(e)}",
            }

        if len(additional_responses) < 2:
            return {
                "risk_score": 50.0,
                "avg_similarity": 0.5,
                "num_responses": len(additional_responses) + 1,
                "pairwise_similarities": [],
                "details": "Not enough responses for consistency check",
            }

        # Combine original + additional responses
        all_responses = [original_response] + additional_responses

        # Compute sentence embeddings
        embeddings = self.sentence_model.encode(all_responses)

        # Compute pairwise cosine similarities
        similarities = []
        for i in range(len(embeddings)):
            for j in range(i + 1, len(embeddings)):
                sim = 1 - cosine(embeddings[i], embeddings[j])
                similarities.append(round(float(sim), 3))

        avg_similarity = float(np.mean(similarities))

        # Low similarity = high hallucination risk
        # Scale: 1.0 similarity = 0 risk, 0.0 similarity = 100 risk
        risk_score = round((1 - avg_similarity) * 100, 2)
        risk_score = max(0, min(100, risk_score))

        print(
            f"[CONSISTENCY] Avg similarity: {avg_similarity:.3f}, "
            f"Risk: {risk_score}"
        )

        return {
            "risk_score": risk_score,
            "avg_similarity": round(avg_similarity, 3),
            "num_responses": len(all_responses),
            "pairwise_similarities": similarities,
        }

    @staticmethod
    def _get_risk_level(score: float) -> str:
        """Convert numeric score to human-readable risk level."""
        if score < 20:
            return "LOW"
        elif score < 40:
            return "MODERATE"
        elif score < 60:
            return "ELEVATED"
        elif score < 80:
            return "HIGH"
        else:
            return "CRITICAL"
