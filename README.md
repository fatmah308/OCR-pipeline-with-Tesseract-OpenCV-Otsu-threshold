## OCR Recognition Pipeline *(Optional Mastery)*
`ocr_pipeline.py` · `ocr_ui.html`
pytesseract · OpenCV · Grayscale → Gaussian Blur → Otsu Threshold · 80% confidence gate · All 4 milestones pass

### Install
```bash
pip install opencv-python pytesseract pillow numpy

# Linux
sudo apt install tesseract-ocr

# Windows — download installer from:
# https://github.com/UB-Mannheim/tesseract/wiki
# Then uncomment the path line in ocr_pipeline.py:
# pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'
```

### Run
```bash
# With your own image:
python ocr_pipeline.py --image your_image.png

# Auto-generates a sample invoice if no image given:
python ocr_pipeline.py

# PSM modes: 3=auto, 6=text block, 7=single line, 11=sparse/invoice
python ocr_pipeline.py --image invoice.png --psm 11
```

### Milestone Validation Results
```
✓ PASS  1. Library Integration     pytesseract + OpenCV loaded
✓ PASS  2. Pre-Processing Integrity Grayscale → Blur → Otsu applied
✓ PASS  3. Accuracy Benchmarking   Avg confidence 91.1% (min 80%)
✓ PASS  4. Visual Confirmation     Annotated image generated

Overall: ✓ ALL MILESTONES PASSED
```

### Key concepts
- **Images as 3D arrays** — a 512×512 image = 786,432 data points (H×W×3 RGB channels)
- **Transfer Learning** — Tesseract pre-trained on millions of images; we inherit knowledge via API
- **Otsu's Thresholding** — automatically finds optimal pixel cutoff to binarize the image
- **80% Confidence Gate** — `if confidence >= 0.80: keep word` else `drop_detection()`
- **PSM modes** — controls how Tesseract segments the page (critical for accuracy)

