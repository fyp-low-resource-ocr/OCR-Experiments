"""Evaluation utilities for Sinhala handwritten-word OCR adapters."""

from __future__ import annotations

import unicodedata
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Optional, Union


DEFAULT_INSTRUCTION = (
    "Read all Sinhala text in this image and transcribe it exactly. "
    "Preserve Sinhala characters, words, spacing, punctuation, and numbers. "
    "Return only the transcription."
)
DEFAULT_MODEL = "datalab-to/surya-ocr-2"
IMAGE_SUFFIXES = ("", ".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff")


def normalize_text(value: Any) -> str:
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


def resolve_evaluation_dataset(
    source: Any,
    split: str = "test",
) -> tuple[Path, "object", str, str]:
    """Resolve a dataframe, CSV file, or dataset directory."""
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
    for csv_name in ("data.csv", "gt.csv"):
        csv_path = root / csv_name
        if csv_path.is_file():
            df = pd.read_csv(csv_path)
            return root, df, detect_filename_column(df), detect_text_column(df)
    raise FileNotFoundError(f"Ground-truth CSV not found in {root}")


def calculate_metrics(references: Iterable[str], hypotheses: Iterable[str]) -> dict[str, float]:
    """Calculate character error rate, word error rate, and exact-match accuracy."""
    refs = [normalize_text(value) for value in references]
    hyps = [normalize_text(value) for value in hypotheses]
    if len(refs) != len(hyps):
        raise ValueError("Reference and hypothesis counts do not match")

    try:
        from jiwer import cer, wer
        cer_value = float(cer(refs, hyps))
        wer_value = float(wer(refs, hyps))
    except ImportError:
        cer_value = sum(
            _levenshtein_distance(list(ref), list(hyp)) / max(1, len(ref))
            for ref, hyp in zip(refs, hyps)
        ) / max(1, len(refs))
        wer_value = sum(
            _levenshtein_distance(ref.split(), hyp.split()) / max(1, len(ref.split()))
            for ref, hyp in zip(refs, hyps)
        ) / max(1, len(refs))

    exact = sum(ref == hyp for ref, hyp in zip(refs, hyps)) / max(1, len(refs))
    return {"CER": cer_value, "WER": wer_value, "exact_match_accuracy": exact}


def _levenshtein_distance(reference: list[Any], hypothesis: list[Any]) -> int:
    previous = list(range(len(hypothesis) + 1))
    for i, ref_item in enumerate(reference, 1):
        current = [i]
        for j, hyp_item in enumerate(hypothesis, 1):
            current.append(
                min(
                    current[-1] + 1,
                    previous[j] + 1,
                    previous[j - 1] + (ref_item != hyp_item),
                )
            )
        previous = current
    return previous[-1]


def evaluate_predictions(
    dataset: Any,
    predict: Callable[[Union[str, Path]], str],
    split: str = "test",
    max_image_side: int = 768,
    limit: Optional[int] = None,
    output_dir: Optional[Union[str, Path]] = None,
    dataset_name: str = "handwritten",
    image_dir: Optional[Union[str, Path]] = None,
) -> tuple["object", dict[str, Any]]:
    """Run predictions and return a results dataframe and summary dictionary."""
    import pandas as pd

    root, df, filename_column, text_column = resolve_evaluation_dataset(dataset, split)
    if image_dir is None:
        image_dir = root / "images"
        if not Path(image_dir).is_dir():
            image_dir = root

    if limit is not None:
        df = df.head(limit).copy()

    rows = []
    for _, row in df.iterrows():
        image_path = find_image(image_dir, row[filename_column])
        truth = normalize_text(row[text_column])
        prediction = normalize_text(predict(image_path))
        rows.append(
            {
                "file_name": str(row[filename_column]),
                "ground_truth": truth,
                "prediction": prediction,
                "exact_match": int(truth == prediction),
                "image_path": str(image_path),
            }
        )

    results = pd.DataFrame(rows)
    if rows:
        try:
            from jiwer import cer, wer
            results["cer"] = [
                float(cer(row["ground_truth"], row["prediction"]))
                for row in rows
            ]
            results["wer"] = [
                float(wer([row["ground_truth"]], [row["prediction"]]))
                for row in rows
            ]
        except ImportError:
            results["cer"] = [
                _levenshtein_distance(list(row["ground_truth"]), list(row["prediction"]))
                / max(1, len(row["ground_truth"]))
                for row in rows
            ]
            results["wer"] = [
                _levenshtein_distance(
                    row["ground_truth"].split(),
                    row["prediction"].split(),
                )
                / max(1, len(row["ground_truth"].split()))
                for row in rows
            ]

    metrics = calculate_metrics(
        results["ground_truth"].tolist(),
        results["prediction"].tolist(),
    )
    summary = {
        "dataset": dataset_name,
        "samples": len(results),
        **metrics,
    }

    if output_dir is not None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        results.to_csv(output_dir / "predictions.csv", index=False, encoding="utf-8-sig")
        pd.DataFrame([summary]).to_csv(output_dir / "summary.csv", index=False)

    return results, summary


def evaluate_adapter(
    dataset: Any,
    adapter_dir: Optional[Union[str, Path]],
    base_model_name: str = DEFAULT_MODEL,
    output_dir: Optional[Union[str, Path]] = None,
    split: str = "test",
    max_image_side: int = 768,
    limit: Optional[int] = None,
    instruction: str = DEFAULT_INSTRUCTION,
    image_dir: Optional[Union[str, Path]] = None,
    **generation_kwargs: Any,
) -> tuple["object", dict[str, Any]]:
    """Load a base model plus PEFT adapter and evaluate it on a dataset."""
    import torch
    from peft import PeftModel
    from PIL import Image
    from unsloth import FastVisionModel

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for adapter evaluation.")

    use_bf16 = torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if use_bf16 else torch.float16
    model, tokenizer = FastVisionModel.from_pretrained(
        model_name=base_model_name,
        load_in_4bit=True,
        dtype=dtype,
        max_seq_length=generation_kwargs.pop("max_seq_length", 2048),
    )
    if adapter_dir:
        model = PeftModel.from_pretrained(model, str(adapter_dir))
    FastVisionModel.for_inference(model)

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": instruction},
            ],
        }
    ]
    input_text = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
    )

    def predict(image_path: Union[str, Path]) -> str:
        with Image.open(image_path) as source:
            image = resize_image(source, max_image_side)
        inputs = tokenizer(
            image,
            input_text,
            add_special_tokens=False,
            return_tensors="pt",
        ).to("cuda")
        max_new_tokens = generation_kwargs.pop("max_new_tokens", 256)
        with torch.inference_mode():
            output = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=generation_kwargs.pop("do_sample", False),
                use_cache=generation_kwargs.pop("use_cache", True),
            )
        prompt_length = inputs["input_ids"].shape[-1]
        return tokenizer.batch_decode(
            output[:, prompt_length:],
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0].strip()

    return evaluate_predictions(
        dataset=dataset,
        predict=predict,
        split=split,
        max_image_side=max_image_side,
        limit=limit,
        output_dir=output_dir,
        dataset_name="handwritten",
        image_dir=image_dir,
    )


# Notebook-friendly aliases
evaluate_handwritten_adapter = evaluate_adapter
run_evaluation = evaluate_predictions
