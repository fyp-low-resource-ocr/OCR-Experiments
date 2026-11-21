"""Evaluation utilities for document-level OCR datasets."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Optional, Union

try:
    from .handwrittenwords import (
        DEFAULT_INSTRUCTION,
        DEFAULT_MODEL,
        calculate_metrics,
        evaluate_predictions,
        find_image,
        normalize_text,
        resolve_evaluation_dataset,
        resize_image,
    )
except ImportError:
    from evaluate.handwrittenwords import (  # type: ignore
        DEFAULT_INSTRUCTION,
        DEFAULT_MODEL,
        calculate_metrics,
        evaluate_predictions,
        find_image,
        normalize_text,
        resolve_evaluation_dataset,
        resize_image,
    )


def evaluate_document_predictions(
    dataset: Any,
    predict: Callable[[Union[str, Path]], str],
    split: str = "test",
    limit: Optional[int] = None,
    output_dir: Optional[Union[str, Path]] = None,
    **kwargs: Any,
) -> tuple["object", dict[str, Any]]:
    """Evaluate arbitrary document predictions."""
    return evaluate_predictions(
        dataset=dataset,
        predict=predict,
        split=split,
        limit=limit,
        output_dir=output_dir,
        dataset_name="documents",
        **kwargs,
    )


def evaluate_document_adapter(
    dataset: Any,
    adapter_dir: Optional[Union[str, Path]],
    base_model_name: str = DEFAULT_MODEL,
    output_dir: Optional[Union[str, Path]] = None,
    split: str = "test",
    **kwargs: Any,
) -> tuple["object", dict[str, Any]]:
    """Load a PEFT adapter and evaluate document OCR."""
    from .handwrittenwords import evaluate_adapter
    results, summary = evaluate_adapter(
        dataset=dataset,
        adapter_dir=adapter_dir,
        base_model_name=base_model_name,
        output_dir=output_dir,
        split=split,
        **kwargs,
    )
    summary["dataset"] = "documents"
    return results, summary
