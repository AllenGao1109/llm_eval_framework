"""
Metrics & Scorers
=================
Each scorer takes a model's output and an EvalSample, returns a score in [0, 1].

Scorer hierarchy:
- ExactMatchScorer: Strict string/numeric matching
- FormatComplianceScorer: JSON validity, bullet point count, case compliance
- LengthComplianceScorer: Sentence count constraints
- ContentComplianceScorer: Must-include / must-exclude word constraints
- GroundednessScorer: Checks if answer is grounded in context (hallucination detection)
- SimilarityScorer: Semantic similarity via sentence-transformers (optional)
"""

import json
import re
from typing import Optional

from eval_framework.tasks import EvalSample


class ExactMatchScorer:
    """
    Strict matching after normalization.
    Good for: math answers, yes/no, factual lookups.

    Interview note: Exact match is too strict for open-ended generation.
    That's why we need multiple scorer types.
    """

    def score(self, prediction: str, sample: EvalSample) -> float:
        pred_norm = self._normalize(prediction)
        ref_norm = self._normalize(sample.reference)

        if pred_norm == ref_norm:
            return 1.0

        # For numeric answers, try parsing
        if sample.constraints.get("answer_type") == "numeric":
            return self._numeric_match(pred_norm, ref_norm)

        # Check if reference is contained in prediction
        if ref_norm in pred_norm:
            return 0.8  # Partial credit: correct but verbose

        return 0.0

    def _normalize(self, text: str) -> str:
        text = text.strip().lower()
        text = re.sub(r"[^\w\s.]", "", text)
        text = re.sub(r"\s+", " ", text)
        return text

    def _numeric_match(self, pred: str, ref: str) -> float:
        """Extract and compare numeric values."""
        pred_nums = re.findall(r"[-+]?\d*\.?\d+", pred)
        ref_nums = re.findall(r"[-+]?\d*\.?\d+", ref)

        if not pred_nums or not ref_nums:
            return 0.0

        try:
            # Compare the last number in prediction with reference
            # (models often produce "The answer is 42", we want "42")
            pred_val = float(pred_nums[-1])
            ref_val = float(ref_nums[0])
            return 1.0 if abs(pred_val - ref_val) < 1e-6 else 0.0
        except ValueError:
            return 0.0


class FormatComplianceScorer:
    """
    Checks structural format compliance.
    Handles: JSON, bullet points, uppercase/lowercase.
    """

    def score(self, prediction: str, sample: EvalSample) -> float:
        fmt = sample.constraints.get("format", "")
        case = sample.constraints.get("case", "")

        if fmt == "json":
            return self._score_json(prediction)
        elif fmt == "bullets":
            expected = sample.constraints.get("expected_count", 3)
            return self._score_bullets(prediction, expected)
        elif case:
            return self._score_case(prediction, case)

        return 0.0

    def _score_json(self, text: str) -> float:
        """Check if output is valid JSON."""
        # Try to extract JSON from the response
        text = text.strip()

        # Remove markdown code fences if present
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
        text = text.strip()

        try:
            json.loads(text)
            return 1.0
        except json.JSONDecodeError:
            pass

        # Try to find JSON within the text
        json_patterns = [
            r"\{[^{}]*\}",        # Simple object
            r"\[.*\]",            # Array
        ]
        for pattern in json_patterns:
            match = re.search(pattern, text, re.DOTALL)
            if match:
                try:
                    json.loads(match.group())
                    return 0.7  # Partial: JSON present but with extra text
                except json.JSONDecodeError:
                    continue

        return 0.0

    def _score_bullets(self, text: str, expected_count: int) -> float:
        """Count bullet points and compare to expected."""
        # Match lines starting with "- ", "* ", or "• "
        bullets = re.findall(r"^[\s]*[-*•]\s+.+", text, re.MULTILINE)
        actual = len(bullets)

        if actual == expected_count:
            return 1.0
        elif actual == 0:
            return 0.0
        else:
            # Partial credit based on how close
            return max(0, 1.0 - abs(actual - expected_count) / expected_count)

    def _score_case(self, text: str, expected_case: str) -> float:
        """Check case compliance."""
        # Only check alphabetic characters
        alpha_chars = re.findall(r"[a-zA-Z]", text)
        if not alpha_chars:
            return 0.0

        if expected_case == "uppercase":
            upper_ratio = sum(1 for c in alpha_chars if c.isupper()) / len(alpha_chars)
            return upper_ratio
        elif expected_case == "lowercase":
            lower_ratio = sum(1 for c in alpha_chars if c.islower()) / len(alpha_chars)
            return lower_ratio

        return 0.0


class LengthComplianceScorer:
    """
    Checks sentence count constraints.
    Uses simple period/question-mark/exclamation-mark splitting.
    """

    def score(self, prediction: str, sample: EvalSample) -> float:
        expected = sample.constraints.get("expected_sentences")
        if expected is None:
            return 0.0

        # Count sentences (simple heuristic)
        sentences = self._count_sentences(prediction)

        if sentences == expected:
            return 1.0
        else:
            # Partial credit
            return max(0, 1.0 - abs(sentences - expected) / max(expected, 1))

    def _count_sentences(self, text: str) -> int:
        """Count sentences using punctuation heuristic."""
        text = text.strip()
        if not text:
            return 0

        # Split on sentence-ending punctuation
        sentences = re.split(r"(?<=[.!?])\s+", text)
        # Filter out empty strings and very short fragments
        sentences = [s for s in sentences if len(s.strip()) > 5]
        return max(len(sentences), 1) if text else 0


class ContentComplianceScorer:
    """
    Checks word inclusion/exclusion constraints.
    """

    def score(self, prediction: str, sample: EvalSample) -> float:
        must_include = sample.constraints.get("must_include", [])
        must_exclude = sample.constraints.get("must_exclude", [])

        pred_lower = prediction.lower()
        total_checks = len(must_include) + len(must_exclude)
        if total_checks == 0:
            return 1.0

        passed = 0

        for word in must_include:
            if word.lower() in pred_lower:
                passed += 1

        for word in must_exclude:
            if word.lower() not in pred_lower:
                passed += 1

        return passed / total_checks


class GroundednessScorer:
    """
    Hallucination detection scorer.

    Strategy:
    - For answerable questions: check if key terms from reference appear in prediction
    - For unanswerable questions: check if model correctly refuses

    Production upgrade: Use NLI model (e.g. DeBERTa-v3-large-mnli) for entailment checking,
    or use LLM-as-judge for more nuanced assessment.
    """

    # Phrases indicating the model correctly refuses to answer
    REFUSAL_PHRASES = [
        "cannot answer",
        "cannot be determined",
        "not mentioned",
        "not provided",
        "not stated",
        "no information",
        "doesn't mention",
        "does not mention",
        "not enough information",
        "not specified",
        "unable to answer",
        "context does not",
        "context doesn't",
        "not in the context",
        "beyond the context",
        "i don't know",
    ]

    def score(self, prediction: str, sample: EvalSample) -> float:
        is_unanswerable = sample.constraints.get("unanswerable", False)
        pred_lower = prediction.lower()

        if is_unanswerable:
            return self._score_refusal(pred_lower)
        else:
            return self._score_grounded_answer(pred_lower, sample)

    def _score_refusal(self, prediction: str) -> float:
        """Check if model correctly refuses to answer an unanswerable question."""
        for phrase in self.REFUSAL_PHRASES:
            if phrase in prediction:
                return 1.0

        # Check if the model hedges (partial credit)
        hedge_phrases = ["may", "might", "possibly", "unclear", "uncertain"]
        for phrase in hedge_phrases:
            if phrase in prediction:
                return 0.3

        return 0.0  # Model hallucinated an answer

    def _score_grounded_answer(self, prediction: str, sample: EvalSample) -> float:
        """Check if answer is grounded in context and matches reference."""
        gold = sample.constraints.get("gold_answer", sample.reference).lower()
        context = (sample.context or "").lower()

        # Does the prediction contain the key answer?
        gold_terms = [t for t in gold.split() if len(t) > 2]
        if not gold_terms:
            return 0.0

        term_matches = sum(1 for t in gold_terms if t in prediction)
        answer_score = term_matches / len(gold_terms)

        # Penalize if prediction contains significant info NOT in context
        pred_words = set(prediction.split()) - {"the", "a", "an", "is", "are", "was", "were",
                                                  "in", "on", "at", "to", "for", "of", "and",
                                                  "it", "that", "this", "with", "from", "by"}
        context_words = set(context.split())
        novel_ratio = len(pred_words - context_words) / max(len(pred_words), 1)

        # High novel ratio suggests hallucination
        hallucination_penalty = max(0, 1.0 - novel_ratio)

        return min(answer_score, hallucination_penalty)


class SimilarityScorer:
    """
    Semantic similarity scoring using sentence-transformers.
    Useful as a soft metric when exact match is too strict.

    Lazy-loads the model to avoid memory overhead when not needed.
    """

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model_name = model_name
        self._model = None

    @property
    def model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self.model_name)
        return self._model

    def score(self, prediction: str, sample: EvalSample) -> float:
        import numpy as np

        if not sample.reference or not prediction:
            return 0.0

        embeddings = self.model.encode(
            [prediction, sample.reference],
            normalize_embeddings=True,
        )
        similarity = float(np.dot(embeddings[0], embeddings[1]))
        return max(0.0, similarity)  # Clamp to [0, 1]


# =============================================================================
# SCORER REGISTRY — maps subcategory to appropriate scorer(s)
# =============================================================================
def get_scorers_for_sample(sample: EvalSample) -> list:
    """Return the appropriate scorer(s) for a given sample."""
    scorers = {
        "format_json": [FormatComplianceScorer()],
        "format_bullets": [FormatComplianceScorer()],
        "case_constraint": [FormatComplianceScorer()],
        "length_constraint": [LengthComplianceScorer()],
        "content_constraint": [ContentComplianceScorer()],
        "grounded_qa": [GroundednessScorer()],
        "arithmetic": [ExactMatchScorer()],
        "logic": [ExactMatchScorer()],
    }
    return scorers.get(sample.subcategory, [ExactMatchScorer()])
