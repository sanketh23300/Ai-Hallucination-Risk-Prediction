# ============================================================
# NLI Contradiction Detection Model
# Pre-trained DistilRoBERTa for Natural Language Inference
# ============================================================

from transformers import AutoModelForSequenceClassification, AutoTokenizer
import torch
import numpy as np
import itertools
import re
import sys

sys.path.append("..")
from config import NLI_MODEL_NAME


class NLIModel:
    """
    Uses a pre-trained NLI (Natural Language Inference) model
    to detect internal contradictions within an AI-generated response.

    The model classifies sentence pairs as:
      - Contradiction (sentences contradict each other)
      - Entailment (sentences support each other)
      - Neutral (sentences are unrelated)

    High contradiction ratio = high hallucination risk.
    """

    def __init__(self):
        print("[ML] Loading NLI Contradiction Detection Model...")
        self.tokenizer = AutoTokenizer.from_pretrained(NLI_MODEL_NAME, use_fast=False)
        self.model = AutoModelForSequenceClassification.from_pretrained(NLI_MODEL_NAME)
        self.model.eval()
        self.label_mapping = ["contradiction", "entailment", "neutral"]
        print("[ML] NLI model loaded successfully.")

    def _split_into_sentences(self, text: str) -> list[str]:
        """Split text into meaningful sentences."""
        raw_sentences = re.split(r'(?<=[.!?])\s+', text)
        sentences = [s.strip() for s in raw_sentences if len(s.strip()) > 15]
        return sentences

    def _predict_pair(self, sent1: str, sent2: str) -> dict:
        """Predict NLI label for a sentence pair."""
        inputs = self.tokenizer(
            sent1, sent2,
            return_tensors="pt",
            truncation=True,
            max_length=512,
            padding=True,
        )
        with torch.no_grad():
            outputs = self.model(**inputs)
            logits = outputs.logits
            probs = torch.softmax(logits, dim=-1).squeeze()

        probs_list = probs.tolist()
        predicted_idx = int(np.argmax(probs_list))
        predicted_label = self.label_mapping[predicted_idx]
        confidence = float(probs_list[predicted_idx])

        return {
            "label": predicted_label,
            "confidence": confidence,
            "probs": {
                "contradiction": float(probs_list[0]),
                "entailment": float(probs_list[1]),
                "neutral": float(probs_list[2]),
            }
        }

    def score(self, response: str) -> dict:
        """
        Check for internal contradictions within the AI response.

        Args:
            response: The AI-generated response text

        Returns:
            dict with risk_score (0-100), contradictions found, and details
        """
        sentences = self._split_into_sentences(response)

        if len(sentences) < 2:
            return {
                "risk_score": 0.0,
                "contradictions_found": 0,
                "pairs_checked": 0,
                "contradictions": [],
                "details": "Not enough sentences to check for contradictions"
            }

        # Generate all sentence pairs for comparison
        pairs = list(itertools.combinations(sentences, 2))

        # Limit to 20 pairs for performance
        if len(pairs) > 20:
            pairs = pairs[:20]

        # Check each pair for contradictions
        contradictions = []
        for s1, s2 in pairs:
            result = self._predict_pair(s1, s2)

            if result["label"] == "contradiction" and result["confidence"] > 0.5:
                contradictions.append({
                    "sentence_1": s1[:150],
                    "sentence_2": s2[:150],
                    "confidence": round(result["confidence"], 3),
                })

        # Calculate risk score based on contradiction ratio
        contradiction_ratio = len(contradictions) / len(pairs) if pairs else 0

        # Scale: even 1-2 contradictions is concerning
        risk_score = min(round(contradiction_ratio * 150, 2), 100)

        # Sort by confidence (most confident contradictions first)
        contradictions.sort(key=lambda x: x["confidence"], reverse=True)

        return {
            "risk_score": risk_score,
            "contradictions_found": len(contradictions),
            "pairs_checked": len(pairs),
            "contradictions": contradictions[:5],
        }
