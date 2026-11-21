"""Training helpers for Surya OCR datasets and adapters."""

from .handwrittenwords import (
    build_dataset,
    create_training_split,
    normalize_text,
    train_adapter,
)

__all__ = [
    "build_dataset",
    "create_training_split",
    "normalize_text",
    "train_adapter",
]
