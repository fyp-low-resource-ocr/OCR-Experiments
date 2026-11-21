"""Training utilities for document-level OCR datasets."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional, Union

try:
    from .handwrittenwords import (
        DEFAULT_INSTRUCTION,
        DEFAULT_MODEL,
        build_record,
        detect_filename_column,
        detect_text_column,
        find_image,
        normalize_text,
        resize_image,
    )
except ImportError:
    from training.handwrittenwords import (  # type: ignore
        DEFAULT_INSTRUCTION,
        DEFAULT_MODEL,
        build_record,
        detect_filename_column,
        detect_text_column,
        find_image,
        normalize_text,
        resize_image,
    )


def resolve_document_dataset(source: Any, split: Optional[str] = None) -> tuple[Path, "object", str, str]:
    from .handwrittenwords import resolve_dataset
    return resolve_dataset(source, split)


def build_document_dataset(
    source: Any,
    split: str = "train",
    max_image_side: int = 768,
    instruction: str = DEFAULT_INSTRUCTION,
    image_dir: Optional[Union[str, Path]] = None,
) -> "object":
    """Convert a document CSV/directory to a Hugging Face chat Dataset."""
    from datasets import Dataset

    root, df, filename_column, text_column = resolve_document_dataset(source, split)
    if image_dir is None:
        image_dir = root / "images"
        if not Path(image_dir).is_dir():
            image_dir = root
    records = [
        build_record(
            row,
            image_dir,
            filename_column,
            text_column,
            instruction,
            max_image_side,
        )
        for _, row in df.iterrows()
    ]
    return Dataset.from_list(records)


def create_document_training_split(
    source: Any,
    validation_fraction: float = 0.10,
    seed: int = 3407,
    **dataset_kwargs: Any,
) -> tuple["object", "object"]:
    dataset = build_document_dataset(source, split="train", **dataset_kwargs)
    split = dataset.train_test_split(test_size=validation_fraction, seed=seed)
    return split["train"], split["test"]


def train_document_adapter(
    dataset: Any,
    adapter_dir: Union[str, Path],
    output_dir: Optional[Union[str, Path]] = None,
    starting_adapter: Optional[Union[str, Path]] = None,
    eval_dataset: Optional[Any] = None,
    base_model_name: str = DEFAULT_MODEL,
    **trainer_kwargs: Any,
) -> tuple["object", "object"]:
    """Train or continue a document OCR adapter."""
    from .handwrittenwords import train_adapter
    return train_adapter(
        dataset=dataset,
        adapter_dir=adapter_dir,
        output_dir=output_dir,
        starting_adapter=starting_adapter,
        eval_dataset=eval_dataset,
        base_model_name=base_model_name,
        **trainer_kwargs,
    )