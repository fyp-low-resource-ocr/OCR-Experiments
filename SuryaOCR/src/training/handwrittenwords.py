"""Training utilities for Sinhala handwritten-word OCR."""

from __future__ import annotations

import unicodedata
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Sequence, Union


DEFAULT_INSTRUCTION = (
    "Read all Sinhala text in this image and transcribe it exactly. "
    "Preserve Sinhala characters, words, spacing, punctuation, and numbers. "
    "Return only the transcription."
)
DEFAULT_MODEL = "datalab-to/surya-ocr-2"
IMAGE_SUFFIXES = ("", ".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff")


def normalize_text(value: Any) -> str:
    """Normalize OCR text and convert missing values to an empty string."""
    if value is None:
        return ""
    try:
        import pandas as pd
        if pd.isna(value):
            return ""
    except (ImportError, TypeError, ValueError):
        pass
    return unicodedata.normalize("NFC", str(value)).strip()


def find_image(folder: Union[str, Path], name: Any) -> Path:
    folder = Path(folder)
    name = str(name)
    for suffix in IMAGE_SUFFIXES:
        path = folder / (name + suffix)
        if path.is_file():
            return path
    raise FileNotFoundError(f"No image found for {name!r} in {folder}")


def resolve_dataset(source: Any, split: Optional[str] = None) -> tuple[Path, "object", str, str]:
    """Resolve a dataset directory, CSV, or dataframe.

    Returns (dataset_root, dataframe, filename_column, text_column).
    """
    import pandas as pd

    if isinstance(source, pd.DataFrame):
        return Path("."), source, detect_filename_column(source), detect_text_column(source)

    path = Path(source)
    if path.is_file():
        df = pd.read_csv(path)
        return path.parent, df, detect_filename_column(df), detect_text_column(df)

    if (path / "data.csv").is_file() or (path / "gt.csv").is_file():
        root = path
    else:
        root = path if split is None else path / split
    csv_path = root / "data.csv"
    if not csv_path.is_file():
        csv_path = root / "gt.csv"
    if not csv_path.is_file():
        raise FileNotFoundError(f"Ground-truth CSV not found in {root}")

    df = pd.read_csv(csv_path)
    return root, df, detect_filename_column(df), detect_text_column(df)


def detect_filename_column(df: "object") -> str:
    for name in ("file_name", "filename", "image", "image_name", "img", "path"):
        if name in df.columns:
            return name
    raise ValueError(f"No filename column found. Columns: {list(df.columns)}")


def detect_text_column(df: "object") -> str:
    for name in ("text", "label", "ground_truth", "transcription", "gt"):
        if name in df.columns:
            return name
    raise ValueError(f"No text column found. Columns: {list(df.columns)}")


def resize_image(image: "object", max_image_side: int = 768) -> "object":
    image = image.convert("RGB")
    if max(image.size) <= max_image_side:
        return image.copy()
    scale = max_image_side / max(image.size)
    size = (
        max(1, round(image.width * scale)),
        max(1, round(image.height * scale)),
    )
    return image.resize(size)


def build_record(
    row: Mapping[str, Any],
    image_dir: Union[str, Path],
    filename_column: str = "file_name",
    text_column: str = "text",
    instruction: str = DEFAULT_INSTRUCTION,
    max_image_side: int = 768,
) -> dict[str, Any]:
    from PIL import Image

    path = find_image(image_dir, row[filename_column])
    with Image.open(path) as source:
        image = resize_image(source, max_image_side)
    return {
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": instruction},
                ],
            },
            {
                "role": "assistant",
                "content": [{"type": "text", "text": normalize_text(row[text_column])}],
            },
        ]
    }


def build_dataset(
    source: Any,
    split: str = "train",
    max_image_side: int = 768,
    instruction: str = DEFAULT_INSTRUCTION,
    image_dir: Optional[Union[str, Path]] = None,
) -> "object":
    """Convert a CSV/dataset directory into a Hugging Face chat Dataset."""
    from datasets import Dataset

    root, df, filename_column, text_column = resolve_dataset(source, split)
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


def create_training_split(
    source: Any,
    validation_fraction: float = 0.10,
    seed: int = 3407,
    **dataset_kwargs: Any,
) -> tuple["object", "object"]:
    dataset = build_dataset(source, split="train", **dataset_kwargs)
    split = dataset.train_test_split(test_size=validation_fraction, seed=seed)
    return split["train"], split["test"]


def train_adapter(
    dataset: Any,
    adapter_dir: Union[str, Path],
    output_dir: Optional[Union[str, Path]] = None,
    starting_adapter: Optional[Union[str, Path]] = None,
    eval_dataset: Optional[Any] = None,
    base_model_name: str = DEFAULT_MODEL,
    **trainer_kwargs: Any,
) -> tuple["object", "object"]:
    """Train a LoRA/QLoRA adapter from a dataset and optionally continue an adapter.

    The dataset may be a Hugging Face Dataset or a dataset directory/CSV passed
    through ``build_dataset``. ``starting_adapter`` is useful for printed-to-
    handwritten continuation training.
    """
    if not isinstance(dataset, (list, tuple)) and not hasattr(dataset, "__getitem__"):
        raise TypeError("dataset must be a Hugging Face Dataset, list, or tuple")

    adapter_dir = Path(adapter_dir)
    output_dir = Path(output_dir or adapter_dir.parent)
    adapter_dir.parent.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    import torch
    from peft import PeftModel
    from unsloth import FastVisionModel
    from unsloth.trainer import UnslothVisionDataCollator
    from trl import SFTConfig, SFTTrainer

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for QLoRA training.")

    use_bf16 = torch.cuda.is_bf16_supported()
    compute_dtype = torch.bfloat16 if use_bf16 else torch.float16
    model, tokenizer = FastVisionModel.from_pretrained(
        model_name=base_model_name,
        load_in_4bit=True,
        dtype=compute_dtype,
        max_seq_length=trainer_kwargs.pop("max_seq_length", 2048),
        use_gradient_checkpointing="unsloth",
    )

    if starting_adapter:
        model = PeftModel.from_pretrained(model, str(starting_adapter), is_trainable=True)
        model.set_adapter("default")
    else:
        model = FastVisionModel.get_peft_model(
            model,
            finetune_vision_layers=trainer_kwargs.pop("finetune_vision_layers", True),
            finetune_language_layers=trainer_kwargs.pop("finetune_language_layers", True),
            finetune_attention_modules=trainer_kwargs.pop("finetune_attention_modules", True),
            finetune_mlp_modules=trainer_kwargs.pop("finetune_mlp_modules", True),
            r=trainer_kwargs.pop("r", 8),
            lora_alpha=trainer_kwargs.pop("lora_alpha", 16),
            lora_dropout=trainer_kwargs.pop("lora_dropout", 0.05),
            bias="none",
            random_state=trainer_kwargs.pop("seed", 3407),
            target_modules="all-linear",
        )

    instruction = trainer_kwargs.pop("instruction", DEFAULT_INSTRUCTION)
    collator = UnslothVisionDataCollator(
        model,
        tokenizer,
        resize="max",
        train_on_responses_only=True,
        instruction_part="<|im_start|>user\n",
        response_part="<|im_start|>assistant\n",
        completion_only_loss=True,
    )

    config_kwargs = {
        "output_dir": str(output_dir),
        "per_device_train_batch_size": trainer_kwargs.pop("per_device_train_batch_size", 1),
        "per_device_eval_batch_size": trainer_kwargs.pop("per_device_eval_batch_size", 1),
        "gradient_accumulation_steps": trainer_kwargs.pop("gradient_accumulation_steps", 16),
        "num_train_epochs": trainer_kwargs.pop("num_train_epochs", 3),
        "learning_rate": trainer_kwargs.pop("learning_rate", 2e-4),
        "lr_scheduler_type": trainer_kwargs.pop("lr_scheduler_type", "cosine"),
        "warmup_ratio": trainer_kwargs.pop("warmup_ratio", 0.05),
        "optim": trainer_kwargs.pop("optim", "adamw_8bit"),
        "logging_steps": trainer_kwargs.pop("logging_steps", 1),
        "save_steps": trainer_kwargs.pop("save_steps", 100),
        "save_total_limit": trainer_kwargs.pop("save_total_limit", 2),
        "eval_steps": trainer_kwargs.pop("eval_steps", 100),
        "fp16": trainer_kwargs.pop("fp16", not use_bf16),
        "bf16": trainer_kwargs.pop("bf16", use_bf16),
        "tf32": trainer_kwargs.pop("tf32", True),
        "gradient_checkpointing": trainer_kwargs.pop("gradient_checkpointing", True),
        "gradient_checkpointing_kwargs": trainer_kwargs.pop(
            "gradient_checkpointing_kwargs", {"use_reentrant": False}
        ),
        "remove_unused_columns": trainer_kwargs.pop("remove_unused_columns", False),
        "report_to": trainer_kwargs.pop("report_to", "none"),
        "seed": trainer_kwargs.pop("seed", 3407),
    }
    config_kwargs.update(trainer_kwargs)
    args = SFTConfig(**config_kwargs)

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=dataset,
        eval_dataset=eval_dataset,
        data_collator=collator,
        args=args,
    )
    trainer.train()
    trainer.save_model(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))
    return trainer, model
