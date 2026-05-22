# ============================================================
# Linguistic Heuristic Analyzer
# Rule-based NLP analysis for hallucination indicators
# ============================================================

import re


class LinguisticAnalyzer:
    """
    Analyzes AI-generated text for linguistic patterns commonly associated
    with hallucination, including:
      - Hedge words (uncertainty markers)
      - Overconfidence markers (false certainty)
      - Vague references (unverifiable sources)
      - Fabrication patterns (fake citations, dates, statistics)
    """

    # Uncertainty / hedging language
    HEDGE_WORDS = [
        "might", "possibly", "perhaps", "maybe", "could be",
        "i think", "i believe", "it seems", "apparently",
        "probably", "likely", "unlikely", "presumably",
        "to some extent", "in some cases", "it is possible",
        "not entirely clear", "may or may not",
    ]

    # False certainty markers (overconfidence without evidence)
    OVERCONFIDENCE_MARKERS = [
        "definitely", "certainly", "absolutely", "undoubtedly",
        "always", "never", "everyone knows", "it is clear that",
        "without a doubt", "obviously", "clearly", "unquestionably",
        "there is no question", "it is well established",
        "it is a fact that", "proven beyond doubt",
    ]

    # Vague or unverifiable source references
    VAGUE_REFERENCES = [
        "some studies", "research shows", "experts say",
        "many people believe", "it is known", "according to sources",
        "studies suggest", "some argue", "it has been shown",
        "research indicates", "scientists believe", "data shows",
        "numerous studies", "a recent study", "leading experts",
    ]

    # Regex patterns for potential fabrication
    FABRICATION_PATTERNS = [
        r"in \d{4},\s.*?(?:discovered|invented|published|found|created|developed)",
        r"according to (?:Dr\.|Professor|the renowned) [A-Z][a-z]+",
        r"published in (?:the )?[A-Z][a-z]+ (?:Journal|Review|Quarterly|Magazine)",
        r"\d{1,3}(?:\.\d+)?%\s+of\s+(?:people|users|studies|participants|respondents)",
        r"(?:University|Institute) of [A-Z][a-z]+(?:\s[A-Z][a-z]+)?",
        r"founded in \d{4}",
    ]

    def score(self, response: str) -> dict:
        """
        Analyze the response text for linguistic hallucination indicators.

        Args:
            response: The AI-generated response text

        Returns:
            dict with risk_score (0-100) and breakdown of detected patterns
        """
        response_lower = response.lower()
        words = response.split()
        word_count = len(words)

        if word_count == 0:
            return {
                "risk_score": 0.0,
                "hedge_words": 0,
                "overconfidence_markers": 0,
                "vague_references": 0,
                "fabrication_patterns": 0,
                "word_count": 0,
                "details": "Empty response",
            }

        # Count pattern occurrences
        hedge_count = sum(
            1 for phrase in self.HEDGE_WORDS
            if phrase in response_lower
        )

        overconfidence_count = sum(
            1 for phrase in self.OVERCONFIDENCE_MARKERS
            if phrase in response_lower
        )

        vague_count = sum(
            1 for phrase in self.VAGUE_REFERENCES
            if phrase in response_lower
        )

        fabrication_count = sum(
            1 for pattern in self.FABRICATION_PATTERNS
            if re.search(pattern, response, re.IGNORECASE)
        )

        # Weighted density calculation (per 100 words)
        # Fabrication patterns are weighted highest as they're strongest signals
        raw_density = (
            hedge_count * 1.0 +
            overconfidence_count * 1.5 +
            vague_count * 2.0 +
            fabrication_count * 3.0
        )

        # Normalize by text length (per 100 words)
        words_factor = max(word_count / 100, 1)
        normalized_density = raw_density / words_factor

        # Convert to 0-100 score with diminishing returns
        risk_score = min(round(normalized_density * 12, 2), 100)

        # Build list of detected patterns for UI display
        detected_patterns = []
        for phrase in self.HEDGE_WORDS:
            if phrase in response_lower:
                detected_patterns.append({"type": "hedge", "pattern": phrase})
        for phrase in self.OVERCONFIDENCE_MARKERS:
            if phrase in response_lower:
                detected_patterns.append({"type": "overconfidence", "pattern": phrase})
        for phrase in self.VAGUE_REFERENCES:
            if phrase in response_lower:
                detected_patterns.append({"type": "vague_reference", "pattern": phrase})
        for pattern in self.FABRICATION_PATTERNS:
            matches = re.findall(pattern, response, re.IGNORECASE)
            for match in matches:
                detected_patterns.append({"type": "fabrication", "pattern": match})

        return {
            "risk_score": risk_score,
            "hedge_words": hedge_count,
            "overconfidence_markers": overconfidence_count,
            "vague_references": vague_count,
            "fabrication_patterns": fabrication_count,
            "word_count": word_count,
            "detected_patterns": detected_patterns[:20],  # Limit for display
        }
