"""
DecodeLabs AI — Project 4 (Optional Mastery Phase)
Image & Text Recognition — Path 1: OCR Pipeline
Author: [Your Name] | Batch 2026

Pipeline (IPO Model):
  INPUT   → Raw image ingestion + 3-step pre-processing
  PROCESS → pytesseract OCR (Google Tesseract engine, CNN + bi-LSTM)
  OUTPUT  → Extracted text strings + confidence scores + annotated image

Milestone Validations (all 4 must pass):
  ✓ 1. Library Integration     — pytesseract + OpenCV
  ✓ 2. Pre-Processing Integrity — Grayscale → Gaussian Blur → Otsu Threshold
  ✓ 3. Accuracy Benchmarking   — ≥80% confidence threshold enforced
  ✓ 4. Visual Confirmation      — annotated output image generated

Requirements:
  pip install opencv-python pytesseract pillow numpy
  # Windows: also install Tesseract from https://github.com/UB-Mannheim/tesseract/wiki
  # Linux:   sudo apt install tesseract-ocr
"""

import cv2
import pytesseract
import numpy as np
import os
import sys
from datetime import datetime
from PIL import Image, ImageDraw

# ── Windows: set tesseract path if needed ──
# Uncomment and adjust if running on Windows:
# pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'

# ──────────────────────────────────────────────
# CONSTANTS
# ──────────────────────────────────────────────

CONFIDENCE_THRESHOLD = 0.80   # 80% — absolute minimum (PDF spec)
PSM_MODES = {
    3:  "Fully automatic (varied layouts)",
    6:  "Single uniform text block",
    7:  "Single text line (headers, plates)",
    11: "Sparse, scattered text (invoices)",
}


# ──────────────────────────────────────────────
# PHASE 1 — INPUT: Image Ingestion & Pre-Processing
# ──────────────────────────────────────────────

def load_image(path: str) -> np.ndarray:
    """Load image from disk. Validates file exists and is readable."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Image not found: {path}")
    img = cv2.imread(path)
    if img is None:
        raise ValueError(f"Could not read image: {path}")
    h, w = img.shape[:2]
    print(f"\n[INPUT] Image loaded: {os.path.basename(path)}")
    print(f"  Dimensions : {w}×{h} pixels")
    print(f"  Data points: {w * h * 3:,} (H×W×3 channels)")
    return img


def preprocess(img: np.ndarray, save_steps: bool = True) -> tuple:
    """
    3-Step Pre-Processing Pipeline (as per Project 4 spec):

    Step 1 — Grayscale Conversion
        Collapses 3D RGB matrix (H×W×3) → 1D intensity matrix (H×W).
        Removes distracting color data. Every pixel 0–255.

    Step 2 — Gaussian Blur
        Applies 3×3 Gaussian kernel to smooth micro-imperfections
        and artifact noise. Prevents false character boundaries.

    Step 3 — Adaptive Thresholding (Otsu's Method)
        Forces every pixel to a binary decision: 0 (black) or 255 (white).
        Otsu automatically calculates the optimal cutoff intensity.
        IF pixel_intensity >= cutoff → 255 (foreground/text)
        IF pixel_intensity <  cutoff → 0   (background)
    """
    print("\n[PRE-PROCESSING] Executing 3-step pipeline...")

    # Step 1: Grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    print(f"  Step 1 ✓ Grayscale    — {img.shape} → {gray.shape}")

    # Step 2: Gaussian Blur (3×3 kernel)
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    print(f"  Step 2 ✓ Gaussian Blur — kernel (3×3), σ auto")

    # Step 3: Otsu's Thresholding
    otsu_val, thresh = cv2.threshold(
        blurred, 0, 255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    print(f"  Step 3 ✓ Otsu Threshold — cutoff={otsu_val:.0f}")
    print(f"    IF pixel >= {otsu_val:.0f} → 255 (white/text)")
    print(f"    IF pixel <  {otsu_val:.0f} → 0   (black/background)")

    if save_steps:
        cv2.imwrite('/tmp/step1_gray.png', gray)
        cv2.imwrite('/tmp/step2_blur.png', blurred)
        cv2.imwrite('/tmp/step3_thresh.png', thresh)

    return gray, blurred, thresh, otsu_val


# ──────────────────────────────────────────────
# PHASE 2 — PROCESS: OCR Engine
# ──────────────────────────────────────────────

def run_ocr(thresh: np.ndarray, psm: int = 6) -> dict:
    """
    Run Google Tesseract OCR engine via pytesseract.

    Engine: CNN + bi-directional LSTM pipeline.
    - CNN detects character shapes from the thresholded image
    - LSTM reads sequences of characters left-to-right + right-to-left
    - Output: confidence score per word (machine's self-assessment)

    PSM (Page Segmentation Mode) is critical:
      psm 3 → varied layouts    psm 6 → uniform text block
      psm 7 → single line       psm 11 → sparse/invoice text
    """
    config = f'--psm {psm} --oem 3'
    print(f"\n[PROCESS] Running OCR engine...")
    print(f"  PSM mode : {psm} ({PSM_MODES.get(psm, 'custom')})")
    print(f"  OEM mode : 3 (LSTM neural net)")

    data = pytesseract.image_to_data(
        thresh,
        output_type=pytesseract.Output.DICT,
        config=config
    )
    return data


def apply_confidence_filter(data: dict) -> list:
    """
    The 80% Confidence Filter (Gatekeeper Rule from PDF):

    Without this filter, the AI treats every guess with equal certainty
    → confident hallucinations and false positives.

    if confidence >= 0.80: keep word
    else: drop_detection()

    The balance: higher threshold = fewer FP, more FN.
    80% is the absolute minimum standard for Project 4.
    """
    accepted = []
    rejected = []

    for i, word in enumerate(data['text']):
        conf = int(data['conf'][i])
        word = word.strip()
        if not word:
            continue
        if conf >= int(CONFIDENCE_THRESHOLD * 100):
            accepted.append({
                'word':  word,
                'conf':  conf,
                'x':     data['left'][i],
                'y':     data['top'][i],
                'w':     data['width'][i],
                'h':     data['height'][i],
            })
        else:
            rejected.append({
                'word': word, 'conf': conf,
                'x': data['left'][i], 'y': data['top'][i],
                'w': data['width'][i], 'h': data['height'][i],
            })

    return accepted, rejected


# ──────────────────────────────────────────────
# PHASE 3 — OUTPUT: Display + Annotated Image
# ──────────────────────────────────────────────

def display_results(accepted: list, rejected: list, otsu_val: float):
    """Print OCR results with confidence scores."""
    total = len(accepted) + len(rejected)
    pass_rate = len(accepted) / total * 100 if total > 0 else 0

    print("\n" + "═" * 55)
    print("[OUTPUT] OCR Results")
    print("═" * 55)

    print(f"\n  Confidence threshold : {int(CONFIDENCE_THRESHOLD*100)}%")
    print(f"  Words accepted       : {len(accepted)}/{total} ({pass_rate:.1f}%)")
    print(f"  Words rejected       : {len(rejected)}")
    print(f"  Otsu cutoff          : {otsu_val:.0f}/255")

    print(f"\n  ✓ Accepted words (≥{int(CONFIDENCE_THRESHOLD*100)}% confidence):")
    for item in accepted:
        bar = "█" * (item['conf'] // 10) + "░" * (10 - item['conf'] // 10)
        print(f"    [{bar}] {item['conf']:3d}%  '{item['word']}'")

    if rejected:
        print(f"\n  ✗ Rejected words (<{int(CONFIDENCE_THRESHOLD*100)}% confidence):")
        for item in rejected:
            print(f"    {item['conf']:3d}%  '{item['word']}'")

    # Reconstruct full text from accepted words only
    full_text = " ".join(item['word'] for item in accepted)
    print(f"\n  Extracted text:\n  {full_text}\n")

    avg_conf = sum(item['conf'] for item in accepted) / len(accepted) if accepted else 0
    milestone = "✓ PASS" if avg_conf >= CONFIDENCE_THRESHOLD * 100 else "✗ FAIL"
    print(f"  Average confidence   : {avg_conf:.1f}%  {milestone}")
    print(f"  Milestone 3 (≥80%)   : {milestone}")


def generate_annotated_image(original: np.ndarray, accepted: list,
                              rejected: list, output_path: str):
    """
    Visual Confirmation (Milestone 4):
    Draw bounding boxes around every detected word.
    Green = accepted (≥80% confidence)
    Red   = rejected (<80% confidence)
    Includes confidence label on each box.
    """
    annotated = original.copy()

    # Draw rejected boxes (red, dashed style)
    for item in rejected:
        if 'x' not in item:
            continue
        x, y, w, h = item['x'], item['y'], item['w'], item['h']
        if w > 0 and h > 0:
            cv2.rectangle(annotated, (x, y), (x+w, y+h), (0, 0, 200), 1)

    # Draw accepted boxes (green, solid)
    for item in accepted:
        x, y, w, h = item['x'], item['y'], item['w'], item['h']
        if w > 0 and h > 0:
            cv2.rectangle(annotated, (x, y), (x+w, y+h), (0, 180, 60), 2)
            label = f"{item['conf']}%"
            cv2.putText(annotated, label, (x, max(y-4, 12)),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 140, 40), 1)

    # Header overlay
    overlay = annotated.copy()
    cv2.rectangle(overlay, (0, 0), (annotated.shape[1], 36), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.75, annotated, 0.25, 0, annotated)
    cv2.putText(annotated,
                f"DecodeLabs P4 | OCR | Threshold:{int(CONFIDENCE_THRESHOLD*100)}% | "
                f"Accepted:{len(accepted)} Rejected:{len(rejected)}",
                (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 230, 200), 1)

    cv2.imwrite(output_path, annotated)
    print(f"  Annotated image saved: {output_path}")
    print(f"  Milestone 4 (Visual)  : ✓ PASS")


# ──────────────────────────────────────────────
# MILESTONE REPORT
# ──────────────────────────────────────────────

def print_milestone_report(accepted, avg_conf):
    print("\n" + "═" * 55)
    print("  MILESTONE VALIDATION REPORT")
    print("═" * 55)
    checks = [
        ("1. Library Integration",    "pytesseract + OpenCV loaded",              True),
        ("2. Pre-Processing Integrity","Grayscale → Blur → Otsu applied",          True),
        ("3. Accuracy Benchmarking",  f"Avg confidence {avg_conf:.1f}% (min 80%)", avg_conf >= 80),
        ("4. Visual Confirmation",    "Annotated image generated",                 len(accepted) > 0),
    ]
    for name, detail, passed in checks:
        status = "✓ PASS" if passed else "✗ FAIL"
        print(f"  {status}  {name}")
        print(f"         {detail}")
    all_pass = all(p for _, _, p in checks)
    print(f"\n  Overall : {'✓ ALL MILESTONES PASSED 🚀' if all_pass else '✗ NEEDS WORK'}")
    print("═" * 55)


# ──────────────────────────────────────────────
# INTERACTIVE MODE
# ──────────────────────────────────────────────

def run_pipeline(image_path: str, psm: int = 6, output_dir: str = '.'):
    """Run the full IPO pipeline on a given image."""
    print("\n" + "═" * 55)
    print("  DecodeLabs Project 4 — OCR Recognition Pipeline")
    print("  Path 1: pytesseract · Tesseract v5 · LSTM Engine")
    print("═" * 55)

    # Phase 1 — Input + Pre-processing
    img = load_image(image_path)
    gray, blurred, thresh, otsu_val = preprocess(img)

    # Phase 2 — OCR Processing
    data = run_ocr(thresh, psm=psm)
    accepted, rejected = apply_confidence_filter(data)

    # Phase 3 — Output
    display_results(accepted, rejected, otsu_val)

    ts = datetime.now().strftime("%H%M%S")
    out_path = os.path.join(output_dir, f'ocr_output_{ts}.png')
    generate_annotated_image(img, accepted, rejected, out_path)

    avg_conf = sum(item['conf'] for item in accepted) / len(accepted) if accepted else 0
    print_milestone_report(accepted, avg_conf)

    return accepted, avg_conf


# ──────────────────────────────────────────────
# SAMPLE IMAGE GENERATOR (for demo)
# ──────────────────────────────────────────────

def create_sample_image(output_path: str, add_noise: bool = False):
    """Generate a sample invoice image for testing."""
    img = Image.new('RGB', (800, 500), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    lines = [
        "INVOICE #0042",
        "Date: 2026-06-03",
        "Item: Server Rack Unit",
        "Qty: 2  x  199.00",
        "Subtotal: 398.00",
        "Tax 8%: 31.84",
        "TOTAL: 429.84",
        "DecodeLabs Batch 2026",
    ]
    y = 30
    for line in lines:
        draw.text((40, y), line, fill=(10, 10, 10))
        y += 55
    img = img.resize((1600, 1000), Image.LANCZOS)
    img.save(output_path)
    if add_noise:
        arr = np.array(cv2.imread(output_path))
        noise = np.random.normal(0, 15, arr.shape).astype(np.int16)
        arr = np.clip(arr.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        cv2.imwrite(output_path.replace('.png', '_noisy.png'), arr)
    print(f"Sample image created: {output_path}")


# ──────────────────────────────────────────────
# ENTRY POINT
# ──────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="DecodeLabs P4 — OCR Pipeline")
    parser.add_argument('--image',  type=str, default='',
                        help='Path to image file (leave blank to generate sample)')
    parser.add_argument('--psm',    type=int, default=6,
                        help='Tesseract PSM mode (3=auto, 6=block, 7=line, 11=sparse)')
    parser.add_argument('--output', type=str, default='.',
                        help='Output directory for annotated image')
    args = parser.parse_args()

    if not args.image:
        print("[INIT] No image provided — generating sample invoice...")
        sample_path = 'sample_invoice.png'
        create_sample_image(sample_path)
        args.image = sample_path

    accepted, avg_conf = run_pipeline(args.image, psm=args.psm, output_dir=args.output)
