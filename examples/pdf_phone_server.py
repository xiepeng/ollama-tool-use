"""MCP server exposing PDF phone-number extraction tools.

Tools:
  1. pdf_to_images      - Convert PDF pages to PNG images
  2. ocr_extract_text   - Run PaddleOCR on an image
  3. detect_layout      - Classify layout regions with LayoutLMv3
  4. find_phone_numbers  - Find phone numbers in OCR text
  5. extract_phones_from_pdf - All-in-one convenience tool

Run standalone:  python examples/pdf_phone_server.py
Typically launched automatically via mcp_servers.json config.
"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pymupdf
from mcp.server.fastmcp import FastMCP

mcp = FastMCP("pdf_phone")

# ---------------------------------------------------------------------------
# Lazy-loaded singletons
# ---------------------------------------------------------------------------
_ocr_engine = None
_layout_processor = None
_layout_model = None

LAYOUT_MODEL_NAME = "microsoft/layoutlmv3-base"
# Base model has num_labels=2 (no fine-tuned head). Labels are approximate.
LAYOUT_LABELS = ["O", "B-CONTENT"]


def _get_ocr_engine():
    global _ocr_engine
    if _ocr_engine is None:
        from paddleocr import PaddleOCR
        _ocr_engine = PaddleOCR(use_angle_cls=True, lang="en")
    return _ocr_engine


def _get_layout_model():
    global _layout_processor, _layout_model
    if _layout_processor is None:
        from transformers import AutoProcessor, AutoModelForTokenClassification
        _layout_processor = AutoProcessor.from_pretrained(
            LAYOUT_MODEL_NAME, apply_ocr=False,
        )
        _layout_model = AutoModelForTokenClassification.from_pretrained(
            LAYOUT_MODEL_NAME,
        )
        _layout_model.eval()
    return _layout_processor, _layout_model


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _polygon_to_rect(points: list[list[float]]) -> list[float]:
    """Convert a 4-point polygon to axis-aligned [x_min, y_min, x_max, y_max]."""
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    return [min(xs), min(ys), max(xs), max(ys)]


def _normalize_bbox(bbox: list[float], img_w: int, img_h: int) -> list[int]:
    """Normalize pixel bbox to 0-1000 scale for LayoutLMv3."""
    x_min, y_min, x_max, y_max = bbox
    return [
        int(x_min * 1000 / img_w),
        int(y_min * 1000 / img_h),
        int(x_max * 1000 / img_w),
        int(y_max * 1000 / img_h),
    ]


# ---------------------------------------------------------------------------
# Internal pipeline functions (shared by individual tools and the all-in-one)
# ---------------------------------------------------------------------------

def _pdf_to_images(pdf_path: str) -> dict:
    doc = pymupdf.open(pdf_path)
    tmp_dir = tempfile.mkdtemp(prefix="pdf_pages_")
    images = []
    for page_num in range(doc.page_count):
        page = doc[page_num]
        pix = page.get_pixmap(matrix=pymupdf.Matrix(300 / 72, 300 / 72))
        img_path = str(Path(tmp_dir) / f"page_{page_num + 1}.png")
        pix.save(img_path)
        images.append({"page_number": page_num + 1, "image_path": img_path})
    page_count = doc.page_count
    doc.close()
    return {"image_dir": tmp_dir, "images": images, "page_count": page_count}


def _ocr_extract_text(image_path: str) -> dict:
    ocr = _get_ocr_engine()
    # PaddleOCR 3.x: predict() returns a generator of OCRResult objects
    result = ocr.predict(image_path)

    ocr_results = []
    lines: list[str] = []
    for page_res in result:
        texts = page_res["rec_texts"]
        scores = page_res["rec_scores"]
        boxes = page_res["rec_boxes"]  # (N, 4) array: [x_min, y_min, x_max, y_max]

        for i, text in enumerate(texts):
            confidence = float(scores[i]) if i < len(scores) else 0.0
            b = boxes[i]
            bbox = [int(b[0]), int(b[1]), int(b[2]), int(b[3])]
            ocr_results.append({
                "text": text,
                "confidence": confidence,
                "bbox": bbox,
            })
            lines.append(text)

    return {
        "image_path": image_path,
        "ocr_results": ocr_results,
        "full_text": "\n".join(lines),
    }


def _detect_layout(image_path: str, ocr_results: list[dict]) -> dict:
    import torch
    from PIL import Image

    processor, model = _get_layout_model()
    image = Image.open(image_path).convert("RGB")
    img_w, img_h = image.size

    words = [r["text"] for r in ocr_results]
    boxes = [_normalize_bbox(r["bbox"], img_w, img_h) for r in ocr_results]

    if not words:
        return {"layout_regions": [], "model": LAYOUT_MODEL_NAME}

    encoding = processor(
        images=image,
        text=words,
        boxes=boxes,
        return_tensors="pt",
        truncation=True,
        padding=True,
    )

    with torch.no_grad():
        outputs = model(**encoding)

    logits = outputs.logits
    predictions = logits.argmax(-1).squeeze().tolist()
    if isinstance(predictions, int):
        predictions = [predictions]

    # Map predictions back to original words.  The tokenizer may produce
    # more tokens than words (sub-word tokenization).  We use word_ids()
    # to align predictions back to the input words.
    word_ids = encoding.word_ids(batch_index=0)
    word_labels: dict[int, int] = {}
    for token_idx, word_idx in enumerate(word_ids):
        if word_idx is None:
            continue
        if word_idx not in word_labels and token_idx < len(predictions):
            word_labels[word_idx] = predictions[token_idx]

    layout_regions = []
    for i, entry in enumerate(ocr_results):
        label_id = word_labels.get(i, 0)
        label = LAYOUT_LABELS[label_id] if label_id < len(LAYOUT_LABELS) else "O"
        layout_regions.append({
            "text": entry["text"],
            "bbox": entry["bbox"],
            "label": label,
            "label_id": label_id,
        })

    return {"layout_regions": layout_regions, "model": LAYOUT_MODEL_NAME}


def _find_phone_numbers(ocr_results: list[dict], page_number: int) -> dict:
    import phonenumbers

    # Build full text with character-offset tracking to map matches back to
    # their originating OCR entry (and its bounding box).
    char_to_entry: list[int] = []
    full_parts: list[str] = []
    for idx, entry in enumerate(ocr_results):
        text = entry["text"]
        full_parts.append(text)
        char_to_entry.extend([idx] * len(text))
        # separator between entries
        full_parts.append(" ")
        char_to_entry.append(idx)

    full_text = " ".join(e["text"] for e in ocr_results)

    phone_numbers: list[dict] = []
    for match in phonenumbers.PhoneNumberMatcher(full_text, "US"):
        start, end = match.start, match.end
        # Determine which OCR entries contribute to this match
        entry_indices = set()
        for ci in range(start, min(end, len(char_to_entry))):
            entry_indices.add(char_to_entry[ci])

        # Merge bounding boxes of contributing entries
        bboxes = [ocr_results[i]["bbox"] for i in entry_indices if i < len(ocr_results)]
        if bboxes:
            merged_bbox = [
                min(b[0] for b in bboxes),
                min(b[1] for b in bboxes),
                max(b[2] for b in bboxes),
                max(b[3] for b in bboxes),
            ]
        else:
            merged_bbox = [0, 0, 0, 0]

        formatted_e164 = phonenumbers.format_number(
            match.number, phonenumbers.PhoneNumberFormat.E164,
        )
        formatted_national = phonenumbers.format_number(
            match.number, phonenumbers.PhoneNumberFormat.NATIONAL,
        )

        phone_numbers.append({
            "raw": match.raw_string,
            "formatted_e164": formatted_e164,
            "formatted_national": formatted_national,
            "country_code": match.number.country_code,
            "bbox": merged_bbox,
            "page_number": page_number,
        })

    return {
        "phone_numbers": phone_numbers,
        "page_number": page_number,
        "count": len(phone_numbers),
    }


# ---------------------------------------------------------------------------
# MCP Tools
# ---------------------------------------------------------------------------

@mcp.tool()
def pdf_to_images(pdf_path: str) -> str:
    """Convert each page of a PDF file to a PNG image at 300 DPI.

    Args:
        pdf_path: Absolute path to the PDF file.

    Returns:
        JSON with image_dir, images list (page_number + image_path), page_count.
    """
    result = _pdf_to_images(pdf_path)
    return json.dumps(result, indent=2)


@mcp.tool()
def ocr_extract_text(image_path: str) -> str:
    """Run PaddleOCR on a page image to extract text with bounding boxes.

    Args:
        image_path: Absolute path to a PNG image of a PDF page.

    Returns:
        JSON with ocr_results list ({text, confidence, bbox}), full_text.
    """
    result = _ocr_extract_text(image_path)
    return json.dumps(result, indent=2)


@mcp.tool()
def detect_layout(image_path: str, ocr_results_json: str) -> str:
    """Detect document layout regions using LayoutLMv3.

    Args:
        image_path: Absolute path to the page image.
        ocr_results_json: JSON string from ocr_extract_text (the full output).

    Returns:
        JSON with layout_regions ({text, bbox, label, label_id}), model name.
    """
    parsed = json.loads(ocr_results_json)
    ocr_results = parsed.get("ocr_results", parsed) if isinstance(parsed, dict) else parsed
    result = _detect_layout(image_path, ocr_results)
    return json.dumps(result, indent=2)


@mcp.tool()
def find_phone_numbers(ocr_results_json: str, page_number: int) -> str:
    """Find phone numbers in OCR text and map them to bounding boxes.

    Args:
        ocr_results_json: JSON string from ocr_extract_text (the full output).
        page_number: 1-based page number this OCR data came from.

    Returns:
        JSON with phone_numbers list ({raw, formatted_e164, formatted_national,
        country_code, bbox, page_number}), count.
    """
    parsed = json.loads(ocr_results_json)
    ocr_results = parsed.get("ocr_results", parsed) if isinstance(parsed, dict) else parsed
    result = _find_phone_numbers(ocr_results, page_number)
    return json.dumps(result, indent=2)


@mcp.tool()
def extract_phones_from_pdf(pdf_path: str) -> str:
    """Extract all phone numbers from a PDF in one step.

    Chains pdf_to_images -> ocr_extract_text -> detect_layout ->
    find_phone_numbers for every page internally.

    Args:
        pdf_path: Absolute path to the PDF file.

    Returns:
        JSON with pdf_path, total_pages, per_page_results (OCR + layout +
        phone numbers per page), all_phone_numbers, total_count.
    """
    images_result = _pdf_to_images(pdf_path)
    all_phones: list[dict] = []
    per_page: list[dict] = []

    for img_info in images_result["images"]:
        page_num = img_info["page_number"]
        img_path = img_info["image_path"]

        ocr_result = _ocr_extract_text(img_path)
        layout_result = _detect_layout(img_path, ocr_result["ocr_results"])
        phone_result = _find_phone_numbers(ocr_result["ocr_results"], page_num)

        all_phones.extend(phone_result["phone_numbers"])
        per_page.append({
            "page_number": page_num,
            "image_path": img_path,
            "ocr_line_count": len(ocr_result["ocr_results"]),
            "layout_region_count": len(layout_result["layout_regions"]),
            "phone_numbers": phone_result["phone_numbers"],
        })

    return json.dumps({
        "pdf_path": pdf_path,
        "total_pages": images_result["page_count"],
        "per_page_results": per_page,
        "all_phone_numbers": all_phones,
        "total_count": len(all_phones),
    }, indent=2)


if __name__ == "__main__":
    mcp.run(transport="stdio")
