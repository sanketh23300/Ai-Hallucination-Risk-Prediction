# ============================================================
# Hallucination Evaluation Model
# Uses DeBERTa-v3 cross-encoder for factual consistency scoring
# ============================================================

from sentence_transformers import CrossEncoder
import numpy as np
import re
import sys

sys.path.append("..")


class HallucinationModel:
    """
    Uses a DeBERTa-v3 cross-encoder model to score factual consistency
    between a prompt and an AI-generated response.

    We use 'cross-encoder/qnli-distilroberta-base' which is trained on
    Natural Language Inference and can evaluate if a response is entailed
    by (consistent with) the given prompt.

    The model outputs a score between 0 and 1:
      - 1.0 = Fully factually consistent
      - 0.0 = Likely hallucinated / not entailed

    We convert this to a risk score (0-100) where 100 = highest hallucination risk.
    """

    MODEL_NAME = "cross-encoder/nli-deberta-v3-small"

    def __init__(self):
        print("[ML] Loading Hallucination Evaluation Model (DeBERTa-v3 NLI)...")
        self.model = CrossEncoder(self.MODEL_NAME)
        self.label_mapping = ["contradiction", "entailment", "neutral"]
        print("[ML] Hallucination evaluation model loaded successfully.")

    def _split_into_sentences(self, text: str) -> list[str]:
        """Split text into meaningful sentences for granular analysis."""
        raw_sentences = re.split(r'(?<=[.!?])\s+', text)
        sentences = [s.strip() for s in raw_sentences if len(s.strip()) > 15]
        return sentences

    def _get_consistency_score(self, prompt: str, sentence: str) -> float:
        """
        Get consistency score for a single sentence against the prompt.
        Returns 0-1 where 1 = consistent, 0 = inconsistent.
        """
        scores = self.model.predict([(prompt, sentence)])
        score_vec = scores[0]

        if isinstance(score_vec, (float, np.floating)):
            return float(score_vec)

        # Multi-class output: [contradiction, entailment, neutral]
        scores_list = score_vec.tolist() if isinstance(score_vec, np.ndarray) else list(score_vec)

        # Softmax to get probabilities
        exp_scores = np.exp(scores_list - np.max(scores_list))
        probs = exp_scores / exp_scores.sum()

        # Consistency = entailment prob, Risk = contradiction prob
        # Score: high entailment = consistent, high contradiction = inconsistent
        entailment_prob = float(probs[1])  # entailment
        contradiction_prob = float(probs[0])  # contradiction

        # Weighted consistency score
        consistency = entailment_prob - contradiction_prob
        # Normalize to 0-1 range
        consistency = (consistency + 1) / 2

        return consistency

    def score(self, prompt: str, response: str) -> dict:
        """
        Score the AI response for hallucination risk against the original prompt.

        Args:
            prompt: The original user prompt
            response: The AI-generated response

        Returns:
            dict with risk_score (0-100), details, and flagged sentences
        """
        sentences = self._split_into_sentences(response)

        if not sentences:
            return {
                "risk_score": 50.0,
                "avg_consistency": 0.5,
                "flagged_sentences": [],
                "sentences_analyzed": 0,
                "details": "Response too short for sentence-level analysis"
            }

        # Score each sentence against the prompt
        consistency_scores = []
        for sent in sentences:
            cs = self._get_consistency_score(prompt, sent)
            consistency_scores.append(cs)

        avg_consistency = float(np.mean(consistency_scores))

        # Convert to risk score: low consistency = high risk
        risk_score = round((1 - avg_consistency) * 100, 2)
        risk_score = max(0, min(100, risk_score))

        # Flag sentences with low consistency (< 0.5)
        flagged_sentences = []
        for sent, cons_score in zip(sentences, consistency_scores):
            if cons_score < 0.5:
                flagged_sentences.append({
                    "sentence": sent,
                    "consistency_score": round(cons_score, 3),
                    "risk": "HIGH" if cons_score < 0.3 else "MODERATE"
                })

        flagged_sentences.sort(key=lambda x: x["consistency_score"])

        return {
            "risk_score": risk_score,
            "avg_consistency": round(avg_consistency, 3),
            "flagged_sentences": flagged_sentences[:10],
            "sentences_analyzed": len(sentences),
        }
