"""Evaluation helpers for Surya OCR datasets and adapters."""

from .handwrittenwords import (
    calculate_metrics,
    evaluate_adapter,
    evaluate_predictions,
    normalize_text,
)

__all__ = [
    "calculate_metrics",
    "evaluate_adapter",
    "evaluate_predictions",
    "normalize_text",
]
