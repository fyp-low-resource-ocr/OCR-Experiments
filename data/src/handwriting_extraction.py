#!/usr/bin/env python3
"""
Extract handwritten text regions from annotated PDF documents.

Expected input layout:
    administrative_documents/docs/*.pdf
    administrative_documents/gt/*.json

Each JSON contains:
    metadata.source
    metadata.id
    metadata.pages
    metadata.coordinateSystem
    metadata.sourceRender.page1Pixels / page2Pixels / ...
    annotations[] with id, page, label, bbox, text, and optional metadata

Output:
    handwritten_text/images/*.png
    handwritten_text/gt/*.txt
    handwritten_text/gt/manifest.jsonl

Install:
    pip install pymupdf pillow

Run from repository root:
    python src/handwriting_extraction.py

For a clean rebuild of generated output folders:
    python src/handwriting_extraction.py --clean-output
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import hashlib
from pathlib import Path
from typing import Any

import fitz  # PyMuPDF
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_DOCS_DIR = PROJECT_ROOT / "administrative_documents/docs"
DEFAULT_JSON_DIR = PROJECT_ROOT / "administrative_documents/gt"
DEFAULT_IMAGES_DIR = PROJECT_ROOT / "handwritten_text/images"
DEFAULT_GT_DIR = PROJECT_ROOT / "handwritten_text/gt"

HANDWRITTEN_LABEL = "Handwritten text"
COORDINATE_MAX = 1000.0


def log(message: str) -> None:
    print(message, flush=True)


def compact_name(value: str) -> str:
    """Normalize a filename for a cautious fallback match."""
    return re.sub(r"[^a-z0-9]", "", value.casefold())


def resolve_pdf(metadata: dict[str, Any], json_path: Path,
                docs_dir: Path) -> Path:
    """
    Resolve the PDF using metadata.source first.
    If that exact name is not present, compare normalized filenames.
    """
    source = metadata.get("source")

    if isinstance(source, str) and source.strip():
        source_path = Path(source.strip())

        # Do not allow metadata paths to escape docs_dir.
        candidate = docs_dir / source_path.name
        if candidate.is_file():
            return candidate

        wanted = compact_name(source_path.name)
        matches = [
            path for path in docs_dir.rglob("*.pdf")
            if compact_name(path.name) == wanted
        ]
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            raise ValueError(
                f"More than one PDF matches metadata.source={source!r}: "
                + ", ".join(str(p) for p in matches)
            )

    # Fallback: JSON filename and metadata.id may match the PDF filename.
    possible_stems = [json_path.stem]
    document_id = metadata.get("id")
    if isinstance(document_id, str) and document_id.strip():
        possible_stems.append(document_id.strip())

    pdfs = list(docs_dir.rglob("*.pdf"))
    for stem in possible_stems:
        wanted = compact_name(stem)
        matches = [p for p in pdfs if compact_name(p.stem) == wanted]
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            raise ValueError(
                f"Ambiguous PDF match for {stem!r}: "
                + ", ".join(str(p) for p in matches)
            )

    raise FileNotFoundError(
        f"Could not find the PDF for annotation file '{json_path.name}'. "
        f"metadata.source was {source!r}. Check the PDF filename and JSON."
    )


def get_page_dimensions(metadata: dict[str, Any], page_number: int,
                        page: fitz.Page) -> tuple[int, int]:
    """
    Read the rendered dimensions from sourceRender.page{N}Pixels.
    Fall back to the PDF's native page dimensions if unavailable.
    """
    source_render = metadata.get("sourceRender", {})
    key = f"page{page_number}Pixels"
    dimensions = source_render.get(key) if isinstance(source_render, dict) else None

    if (
        isinstance(dimensions, list)
        and len(dimensions) == 2
        and all(isinstance(v, (int, float)) and v > 0 for v in dimensions)
    ):
        return int(round(dimensions[0])), int(round(dimensions[1]))

    # PyMuPDF page dimensions are in points. 2x is a reasonable fallback
    # when the annotation JSON does not record its original render size.
    return int(round(page.rect.width * 2)), int(round(page.rect.height * 2))


def render_page(page: fitz.Page, width: int, height: int) -> Image.Image:
    """Render a PDF page at the exact pixel dimensions used by the annotations."""
    scale_x = width / page.rect.width
    scale_y = height / page.rect.height

    pixmap = page.get_pixmap(
        matrix=fitz.Matrix(scale_x, scale_y),
        colorspace=fitz.csRGB,
        alpha=False,
    )
    image = Image.frombytes("RGB", (pixmap.width, pixmap.height), pixmap.samples)

    # Guard against a one-pixel rounding difference in the PDF renderer.
    if image.size != (width, height):
        image = image.resize((width, height), Image.Resampling.LANCZOS)

    return image


def bbox_to_pixels(bbox: Any, image_width: int,
                   image_height: int) -> tuple[int, int, int, int]:
    """Convert [x1,y1,x2,y2] normalized coordinates (0..1000) to pixels."""
    if (
        not isinstance(bbox, list)
        or len(bbox) != 4
        or not all(isinstance(v, (int, float)) for v in bbox)
    ):
        raise ValueError(f"Invalid bbox; expected four numeric values, got {bbox!r}")

    x1, y1, x2, y2 = [float(v) for v in bbox]

    if x2 <= x1 or y2 <= y1:
        raise ValueError(f"Invalid bbox ordering: {bbox!r}")

    # Clamp small annotation overflows to the page boundaries.
    x1 = min(max(x1, 0.0), COORDINATE_MAX)
    y1 = min(max(y1, 0.0), COORDINATE_MAX)
    x2 = min(max(x2, 0.0), COORDINATE_MAX)
    y2 = min(max(y2, 0.0), COORDINATE_MAX)

    left = int(round(x1 / COORDINATE_MAX * image_width))
    top = int(round(y1 / COORDINATE_MAX * image_height))
    right = int(round(x2 / COORDINATE_MAX * image_width))
    bottom = int(round(y2 / COORDINATE_MAX * image_height))

    # Ensure a non-empty crop after rounding.
    left = min(max(left, 0), image_width - 1)
    top = min(max(top, 0), image_height - 1)
    right = min(max(right, left + 1), image_width)
    bottom = min(max(bottom, top + 1), image_height)

    return left, top, right, bottom


def safe_filename_part(value: Any, fallback: str) -> str:
    value = str(value or fallback)
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", value).strip("_")
    return cleaned or fallback


def prepare_output_dirs(images_dir: Path, gt_dir: Path,
                        clean_output: bool) -> None:
    images_dir.mkdir(parents=True, exist_ok=True)
    gt_dir.mkdir(parents=True, exist_ok=True)

    if clean_output:
        # This option is intentionally explicit because it deletes generated
        # files from these two output directories.
        for folder in (images_dir, gt_dir):
            for child in folder.iterdir():
                if child.is_dir():
                    shutil.rmtree(child)
                else:
                    child.unlink()


def extract_from_json(
    json_path: Path,
    docs_dir: Path,
    images_dir: Path,
    gt_dir: Path,
) -> tuple[list[dict[str, Any]], int, int]:
    with json_path.open("r", encoding="utf-8") as file:
        document_data = json.load(file)

    if not isinstance(document_data, dict):
        raise ValueError("The JSON root must be an object.")

    metadata = document_data.get("metadata")
    annotations = document_data.get("annotations")

    if not isinstance(metadata, dict):
        raise ValueError("Missing or invalid top-level 'metadata' object.")
    if not isinstance(annotations, list):
        raise ValueError("Missing or invalid top-level 'annotations' array.")

    coordinate_system = metadata.get("coordinateSystem", {})
    if (
        isinstance(coordinate_system, dict)
        and coordinate_system.get("type") not in (None, "normalized")
    ):
        raise ValueError(
            "This script expects coordinateSystem.type='normalized'; "
            f"received {coordinate_system.get('type')!r}."
        )

    coordinate_range = (
        coordinate_system.get("range")
        if isinstance(coordinate_system, dict)
        else None
    )
    if coordinate_range not in (None, [0, 1000], (0, 1000)):
        raise ValueError(
            f"Expected normalized coordinate range [0, 1000], got {coordinate_range!r}."
        )

    pdf_path = resolve_pdf(metadata, json_path, docs_dir)
    document_id = safe_filename_part(json_path.stem, "document")

    log(f"\nDocument: {pdf_path.name}")
    log(f"Annotation JSON: {json_path.name}")

    records: list[dict[str, Any]] = []
    extracted_count = 0
    skipped_count = 0
    rendered_pages: dict[int, Image.Image] = {}

    with fitz.open(pdf_path) as pdf:
        declared_pages = metadata.get("pages")
        if isinstance(declared_pages, int) and declared_pages != pdf.page_count:
            log(
                f"WARNING: metadata.pages={declared_pages}, "
                f"but PDF contains {pdf.page_count} pages."
            )

        for annotation_index, annotation in enumerate(annotations):
            if not isinstance(annotation, dict):
                skipped_count += 1
                log(f"WARNING: annotation #{annotation_index} is not an object; skipped.")
                continue

            if annotation.get("label") != HANDWRITTEN_LABEL:
                continue

            # Placeholder boxes are not actual handwritten ground-truth samples.
            if annotation.get("placeholder") is True:
                skipped_count += 1
                continue

            text = annotation.get("text")
            if not isinstance(text, str) or not text.strip():
                skipped_count += 1
                log(
                    f"WARNING: handwritten annotation {annotation.get('id')!r} "
                    "has empty/missing text; skipped."
                )
                continue

            page_number = annotation.get("page")
            if not isinstance(page_number, int) or page_number < 1:
                skipped_count += 1
                log(
                    f"WARNING: invalid page number for annotation "
                    f"{annotation.get('id')!r}; skipped."
                )
                continue

            if page_number > pdf.page_count:
                skipped_count += 1
                log(
                    f"WARNING: annotation {annotation.get('id')!r} references "
                    f"page {page_number}, but PDF has {pdf.page_count} pages."
                )
                continue

            try:
                if page_number not in rendered_pages:
                    page = pdf.load_page(page_number - 1)
                    width, height = get_page_dimensions(metadata, page_number, page)
                    rendered_pages[page_number] = render_page(page, width, height)

                page_image = rendered_pages[page_number]
                crop_box = bbox_to_pixels(
                    annotation.get("bbox"),
                    page_image.width,
                    page_image.height,
                )
                crop = page_image.crop(crop_box)

                annotation_id = safe_filename_part(
                    annotation.get("id"), f"annotation_{annotation_index:05d}"
                )
                base_name = f"{document_id}_p{page_number:03d}_{annotation_id}"

                image_path = images_dir / f"{base_name}.png"
                text_path = gt_dir / f"{base_name}.txt"

                crop.save(image_path, format="PNG")
                # Preserve the original transcription exactly (apart from
                # trailing newline handling by write_text).
                text_path.write_text(text, encoding="utf-8")

                record = {
                    "image": str(image_path.relative_to(PROJECT_ROOT)),
                    "ground_truth": str(text_path.relative_to(PROJECT_ROOT)),
                    "document_id": metadata.get("id"),
                    "source_pdf": pdf_path.name,
                    "annotation_json": json_path.name,
                    "annotation_id": annotation.get("id"),
                    "page": page_number,
                    "reading_order": annotation.get("readingOrder"),
                    "text": text,
                    "language": annotation.get("language"),
                    "field_key": annotation.get("fieldKey"),
                    "question_id": annotation.get("questionId"),
                    "group_id": annotation.get("groupId"),
                    "parent_id": annotation.get("parentId"),
                    "row_index": annotation.get("rowIndex"),
                    "column_key": annotation.get("columnKey"),
                    "review_required": annotation.get("reviewRequired", False),
                    "bbox_normalized": annotation.get("bbox"),
                    "bbox_pixels": list(crop_box),
                    "placeholder": annotation.get("placeholder", False),
                }
                records.append(record)
                extracted_count += 1

            except Exception as error:
                skipped_count += 1
                log(
                    f"WARNING: failed annotation {annotation.get('id')!r}: {error}"
                )

    return records, extracted_count, skipped_count
def file_hash(path: Path) -> str:
    """Return SHA256 fingerprint of a file."""
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def document_fingerprint(json_path: Path, pdf_path: Path) -> str:
    """Fingerprint both the annotation JSON and its source PDF."""
    combined = f"{file_hash(json_path)}:{file_hash(pdf_path)}"
    return hashlib.sha256(combined.encode("utf-8")).hexdigest()


def load_manifest(manifest_path: Path) -> list[dict[str, Any]]:
    """Load previously extracted records."""
    records = []

    if not manifest_path.exists():
        return records

    with manifest_path.open("r", encoding="utf-8") as file:
        for line in file:
            if line.strip():
                records.append(json.loads(line))

    return records


def output_files_exist(records: list[dict[str, Any]]) -> bool:
    """Check whether all files belonging to a document still exist."""
    for record in records:
        image_path = PROJECT_ROOT / record["image"]
        gt_path = PROJECT_ROOT / record["ground_truth"]

        if not image_path.is_file() or not gt_path.is_file():
            return False

    return True


def remove_document_outputs(records: list[dict[str, Any]]) -> None:
    """Remove old crops belonging to a document being reprocessed."""
    for record in records:
        for key in ("image", "ground_truth"):
            path = PROJECT_ROOT / record[key]

            if path.is_file():
                path.unlink()

def main() -> int:
    parser = argparse.ArgumentParser(
        description="Incrementally extract handwritten text from annotated PDFs."
    )
    parser.add_argument("--docs-dir", type=Path, default=DEFAULT_DOCS_DIR)
    parser.add_argument("--json-dir", type=Path, default=DEFAULT_JSON_DIR)
    parser.add_argument("--images-dir", type=Path, default=DEFAULT_IMAGES_DIR)
    parser.add_argument("--gt-dir", type=Path, default=DEFAULT_GT_DIR)
    parser.add_argument(
        "--clean-output",
        action="store_true",
        help="Delete existing generated outputs and rebuild everything.",
    )
    args = parser.parse_args()

    for required_dir, label in (
        (args.docs_dir, "PDF documents directory"),
        (args.json_dir, "Annotation JSON directory"),
    ):
        if not required_dir.is_dir():
            log(f"ERROR: {label} does not exist: {required_dir}")
            return 1

    json_files = sorted(args.json_dir.glob("*.json"))

    if not json_files:
        log(f"ERROR: no JSON files found in {args.json_dir}")
        return 1

    args.images_dir.mkdir(parents=True, exist_ok=True)
    args.gt_dir.mkdir(parents=True, exist_ok=True)

    prepare_output_dirs(args.images_dir, args.gt_dir, args.clean_output)

    manifest_path = args.gt_dir / "manifest.jsonl"
    state_path = args.gt_dir / ".extraction_state.json"

    old_records = load_manifest(manifest_path)

    # Group previous manifest records by their source annotation JSON.
    records_by_json: dict[str, list[dict[str, Any]]] = {}

    for record in old_records:
        source_json = record.get("annotation_json")
        if source_json:
            records_by_json.setdefault(source_json, []).append(record)

    # Load previous processing state.
    if state_path.exists():
        state = json.loads(state_path.read_text(encoding="utf-8"))
    else:
        state = {"documents": {}}

    state.setdefault("documents", {})

    current_json_names = {path.name for path in json_files}

    # Remove outputs belonging to annotation JSONs that no longer exist.
    for old_json_name in list(records_by_json):
        if old_json_name not in current_json_names:
            log(f"Removing outputs for deleted document: {old_json_name}")
            remove_document_outputs(records_by_json[old_json_name])
            records_by_json.pop(old_json_name)

    all_records: list[dict[str, Any]] = []
    total_extracted = 0
    total_skipped = 0
    processed_documents = 0
    unchanged_documents = 0
    failed_documents = 0

    for json_path in json_files:
        try:
            with json_path.open("r", encoding="utf-8") as file:
                document_data = json.load(file)

            metadata = document_data.get("metadata", {})

            if not isinstance(metadata, dict):
                raise ValueError("Invalid metadata object.")

            pdf_path = resolve_pdf(metadata, json_path, args.docs_dir)

            fingerprint = document_fingerprint(json_path, pdf_path)
            previous_records = records_by_json.get(json_path.name, [])

            previous_state = state["documents"].get(json_path.name, {})

            # Bootstrap existing outputs from the old manifest.
            # This avoids extracting existing documents again on migration.
            if (
                not previous_state
                and previous_records
                and output_files_exist(previous_records)
            ):
                previous_state = {"fingerprint": fingerprint}
                state["documents"][json_path.name] = previous_state
                log(f"Registering existing document: {json_path.name}")

            # Skip documents whose inputs and outputs are unchanged.
            if (
                previous_state.get("fingerprint") == fingerprint
                and (
                    not previous_records
                    or output_files_exist(previous_records)
                )
            ):
                log(f"SKIPPED (unchanged): {json_path.name}")
                all_records.extend(previous_records)
                unchanged_documents += 1
                continue

            log(f"\nProcessing new/modified document: {json_path.name}")

            # Remove only this document's old crops before re-extracting it.
            remove_document_outputs(previous_records)

            records, extracted, skipped = extract_from_json(
                json_path=json_path,
                docs_dir=args.docs_dir,
                images_dir=args.images_dir,
                gt_dir=args.gt_dir,
            )

            all_records.extend(records)
            total_extracted += extracted
            total_skipped += skipped
            processed_documents += 1

            state["documents"][json_path.name] = {
                "fingerprint": fingerprint
            }

            log(f"  Extracted: {extracted}; skipped: {skipped}")

        except Exception as error:
            failed_documents += 1
            log(f"ERROR processing {json_path.name}: {error}")

    # Rebuild the complete manifest, including unchanged documents.
    with manifest_path.open("w", encoding="utf-8") as manifest:
        for record in all_records:
            manifest.write(json.dumps(record, ensure_ascii=False) + "\n")

    # Save processing fingerprints for the next run.
    state_path.write_text(
        json.dumps(state, indent=2),
        encoding="utf-8",
    )

    log("\n========== Incremental extraction summary ==========")
    log(f"Total annotation JSON files: {len(json_files)}")
    log(f"New/modified documents processed: {processed_documents}")
    log(f"Unchanged documents skipped: {unchanged_documents}")
    log(f"New crops extracted: {total_extracted}")
    log(f"Skipped annotations: {total_skipped}")
    log(f"Failed documents: {failed_documents}")
    log(f"Total manifest records: {len(all_records)}")
    log(f"Manifest: {manifest_path}")
    log(f"Processing state: {state_path}")

    return 1 if failed_documents else 0


if __name__ == "__main__":
    sys.exit(main())