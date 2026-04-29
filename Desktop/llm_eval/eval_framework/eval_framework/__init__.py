"""
LLM Evaluation Framework
=========================
A modular, production-oriented framework for evaluating language models
across instruction following, hallucination, latency, and reasoning dimensions.

Designed for HuggingFace models. Runs on Apple Silicon (MPS) or CPU.
"""

from eval_framework.models import HFModelProvider
from eval_framework.tasks import TaskSuite, EvalSample
from eval_framework.metrics import (
    ExactMatchScorer,
    FormatComplianceScorer,
    LengthComplianceScorer,
    GroundednessScorer,
    SimilarityScorer,
)
from eval_framework.runner import EvalRunner
from eval_framework.stats import compute_bootstrap_ci, paired_bootstrap_test
from eval_framework.report import generate_report

__version__ = "0.1.0"
