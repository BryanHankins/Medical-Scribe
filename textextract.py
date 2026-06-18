# import cv2
# import pytesseract
# import time
# import os
# import hashlib
# import numpy as np

# pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'

# # ==================== CONFIG ====================
# SAVE_FOLDER = "screenshots"
# SAVE_NAME = "obs_screenshot.png"
# SAVE_PATH = os.path.join(SAVE_FOLDER, SAVE_NAME)
# TXT_NAME = "questions.txt"
# TXT_PATH = os.path.join(SAVE_FOLDER, TXT_NAME)
# CHECK_INTERVAL = 1
# PADDING = 20          # generous padding so text at edges is never cut
# BLACK_THRESHOLD = 8   # catches near-black OBS borders without eating content
# UPSCALE_FACTOR = 3    # 3x Lanczos gives Tesseract much more pixel data
# # ================================================


# def get_file_hash(file_path):
#     if not os.path.exists(file_path):
#         return None
#     h = hashlib.md5()
#     with open(file_path, "rb") as f:
#         for chunk in iter(lambda: f.read(4096), b""):
#             h.update(chunk)
#     return h.hexdigest()


# def detect_content_bbox(img):
#     """Finds bounding box of non-black content to crop OBS letterbox borders."""
#     gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
#     _, binary = cv2.threshold(gray, BLACK_THRESHOLD, 255, cv2.THRESH_BINARY)
#     kernel = np.ones((5, 5), np.uint8)
#     binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
#     coords = cv2.findNonZero(binary)
#     if coords is None or len(coords) == 0:
#         return None
#     x, y, w, h = cv2.boundingRect(coords)
#     height, width = img.shape[:2]
#     return {
#         "left":   max(0, x - PADDING),
#         "top":    max(0, y - PADDING),
#         "right":  min(width, x + w + PADDING),
#         "bottom": min(height, y + h + PADDING),
#     }


# def preprocess_for_ocr(img):
#     """
#     Preprocessing pipeline for clean digital screenshots:
#       1. Upscale 3x with Lanczos4     — gives Tesseract far more pixel data
#       2. Content-aware crop            — removes black OBS borders
#       3. Grayscale
#       4. Auto-invert if dark bg        — CRITICAL: white-on-dark fails OCR without this
#       5. Bilateral filter              — edge-preserving denoise (strips compression
#                                          artifacts without blurring text edges)
#       6. CLAHE contrast boost          — mild, evens out brightness across the image
#       7. Unsharp mask                  — crisps up character edges before OCR
#       8. Otsu binarization             — clean B&W image; Tesseract performs best on binary
#     """
#     # 1. Upscale with Lanczos (highest quality for text edges)
#     h, w = img.shape[:2]
#     img = cv2.resize(
#         img,
#         (w * UPSCALE_FACTOR, h * UPSCALE_FACTOR),
#         interpolation=cv2.INTER_LANCZOS4,
#     )

#     # 2. Content-aware crop
#     bbox = detect_content_bbox(img)
#     if bbox:
#         img = img[bbox["top"]:bbox["bottom"], bbox["left"]:bbox["right"]]

#     # 3. Grayscale
#     gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

#     # 4. Auto-invert dark backgrounds (white text on dark UI = very common)
#     if cv2.mean(gray)[0] < 128:
#         gray = cv2.bitwise_not(gray)

#     # 5. Bilateral filter — removes subtle noise while keeping text edges razor-sharp
#     denoised = cv2.bilateralFilter(gray, d=5, sigmaColor=30, sigmaSpace=30)

#     # 6. CLAHE — evens out contrast across the whole image
#     clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
#     enhanced = clahe.apply(denoised)

#     # 7. Unsharp mask — makes character edges crisper, especially helps thin fonts
#     blurred = cv2.GaussianBlur(enhanced, (0, 0), sigmaX=1.5)
#     sharpened = cv2.addWeighted(enhanced, 1.5, blurred, -0.5, 0)

#     # 8. Otsu threshold — clean binary image; Tesseract was designed for B&W input
#     _, binary = cv2.threshold(sharpened, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

#     return binary


# def clean_text(text):
#     """Strip OCR noise: lone symbols, excess blank lines, trailing spaces."""
#     lines = text.splitlines()
#     cleaned = []
#     blank_count = 0
#     for line in lines:
#         stripped = line.rstrip()
#         if not stripped:
#             blank_count += 1
#             if blank_count <= 2:
#                 cleaned.append("")
#         else:
#             blank_count = 0
#             # Drop single stray non-alphanumeric characters (OCR noise)
#             if len(stripped) == 1 and not stripped.isalnum():
#                 continue
#             cleaned.append(stripped)
#     return "\n".join(cleaned).strip()


# def extract_text_from_image(image_path):
#     if not os.path.exists(image_path):
#         print(f"Image not found: {image_path}")
#         return ""

#     img = cv2.imread(image_path)
#     if img is None:
#         print(f"Failed to load image: {image_path}")
#         return ""

#     processed = preprocess_for_ocr(img)

#     # Run two PSM modes — different modes catch different text layouts:
#     #   PSM 6  = single uniform block of text (linear quiz question + choices)
#     #   PSM 11 = sparse text (catches any stray text regions missed by PSM 6)
#     # OEM 3 = LSTM neural net (most accurate Tesseract engine)
#     base = "--oem 3 -l eng"
#     result_6  = clean_text(pytesseract.image_to_string(processed, config=f"--psm 6  {base}"))
#     result_11 = clean_text(pytesseract.image_to_string(processed, config=f"--psm 11 {base}"))

#     # Keep whichever PSM produced more text content
#     return result_6 if len(result_6) >= len(result_11) else result_11


# def main():
#     if not os.path.exists(SAVE_FOLDER):
#         os.makedirs(SAVE_FOLDER)
#         print(f"Created folder: {os.path.abspath(SAVE_FOLDER)}")

#     last_hash = None
#     print(f"Watching {SAVE_PATH} for changes...")

#     try:
#         while True:
#             current_hash = get_file_hash(SAVE_PATH)
#             if current_hash and current_hash != last_hash:
#                 print("Change detected. Extracting text...")
#                 start = time.time()
#                 text = extract_text_from_image(SAVE_PATH)
#                 if text:
#                     if os.path.exists(TXT_PATH):
#                         os.remove(TXT_PATH)
#                     with open(TXT_PATH, "w", encoding="utf-8") as f:
#                         f.write(text)
#                     print(f"Updated {TXT_NAME} ({len(text)} chars) in {time.time()-start:.2f}s")
#                     print(f"   Preview: {text[:160].replace(chr(10), ' ')}...")
#                 else:
#                     print("No text extracted")
#                 last_hash = current_hash
#             time.sleep(CHECK_INTERVAL)
#     except KeyboardInterrupt:
#         print("\nStopped by user")
#     except Exception as e:
#         print(f"Error: {e}")


# if __name__ == "__main__":
#     main()
# import cv2
# import time
# import os
# import hashlib
# import numpy as np
# from pathlib import Path

# # Docling imports
# from docling.document_converter import DocumentConverter, ImageFormatOption
# from docling.datamodel.pipeline_options import PdfPipelineOptions
# from docling.datamodel.base_models import InputFormat

# # ==================== CONFIG ====================
# SAVE_FOLDER = "screenshots"
# SAVE_NAME = "obs_screenshot.png"
# SAVE_PATH = os.path.join(SAVE_FOLDER, SAVE_NAME)
# TXT_NAME = "questions.txt"
# TXT_PATH = os.path.join(SAVE_FOLDER, TXT_NAME)
# CHECK_INTERVAL = 1
# PADDING = 20          # More generous padding preserves context at edges
# BLACK_THRESHOLD = 8   # Slightly higher threshold catches near-black borders
# UPSCALE_FACTOR = 3    # 3x gives Docling more pixel data without being too slow
# # ===============================================

# print("Initializing Docling for image OCR...")

# pipeline_options = PdfPipelineOptions()
# pipeline_options.do_ocr = True
# pipeline_options.do_table_structure = False
# pipeline_options.images_scale = 3.0   # Higher internal scale = more detail for OCR

# converter = DocumentConverter(
#     allowed_formats=[InputFormat.IMAGE],
#     format_options={
#         InputFormat.IMAGE: ImageFormatOption(
#             pipeline_options=pipeline_options
#         )
#     }
# )
# print("Docling initialized successfully with OCR enabled")


# def get_file_hash(file_path):
#     """Compute MD5 hash of a file to detect changes."""
#     if not os.path.exists(file_path):
#         return None
#     hash_md5 = hashlib.md5()
#     with open(file_path, "rb") as f:
#         for chunk in iter(lambda: f.read(4096), b""):
#             hash_md5.update(chunk)
#     return hash_md5.hexdigest()


# def detect_content_bbox(img):
#     """Content-aware crop: finds the bounding box of non-black content."""
#     gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
#     _, binary = cv2.threshold(gray, BLACK_THRESHOLD, 255, cv2.THRESH_BINARY)
#     kernel = np.ones((5, 5), np.uint8)
#     binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

#     coords = cv2.findNonZero(binary)
#     if coords is None or len(coords) == 0:
#         return None

#     x, y, w, h = cv2.boundingRect(coords)
#     height, width = img.shape[:2]
#     left   = max(0, x - PADDING)
#     top    = max(0, y - PADDING)
#     right  = min(width,  x + w + PADDING)
#     bottom = min(height, y + h + PADDING)

#     return {"left": left, "top": top, "right": right, "bottom": bottom}


# def deskew(img):
#     """Detect and correct small rotation angles that hurt OCR accuracy."""
#     gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
#     _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

#     coords = np.column_stack(np.where(binary > 0))
#     if len(coords) < 200:
#         return img  # not enough content to reliably detect angle

#     angle = cv2.minAreaRect(coords)[-1]
#     # minAreaRect returns angles in [-90, 0); normalize to a small correction
#     if angle < -45:
#         angle = -(90 + angle)
#     else:
#         angle = -angle

#     # Only correct meaningful skew; ignore extreme values (likely mis-detection)
#     if abs(angle) < 0.4 or abs(angle) > 15:
#         return img

#     (h, w) = img.shape[:2]
#     center = (w // 2, h // 2)
#     M = cv2.getRotationMatrix2D(center, angle, 1.0)
#     rotated = cv2.warpAffine(
#         img, M, (w, h),
#         flags=cv2.INTER_CUBIC,
#         borderMode=cv2.BORDER_REPLICATE
#     )
#     return rotated


# def sharpen(img):
#     """Unsharp mask sharpening — makes text edges crisper for OCR."""
#     blurred = cv2.GaussianBlur(img, (0, 0), sigmaX=2)
#     sharpened = cv2.addWeighted(img, 1.5, blurred, -0.5, 0)
#     return sharpened


# def enhance_contrast(img):
#     """CLAHE contrast enhancement on the luminance channel (LAB colorspace)."""
#     lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
#     l, a, b = cv2.split(lab)
#     clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
#     l = clahe.apply(l)
#     lab = cv2.merge((l, a, b))
#     return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


# def preprocess_for_ocr(img):
#     """
#     Full preprocessing pipeline optimized for text in quiz screenshots:
#       1. Denoise (bilateral filter — preserves sharp text edges)
#       2. Upscale 3x with Lanczos (best quality for text)
#       3. Content-aware crop
#       4. Deskew
#       5. CLAHE contrast enhancement
#       6. Unsharp mask sharpening
#     """
#     # 1. Denoise: bilateral preserves text edges better than Gaussian
#     img = cv2.bilateralFilter(img, d=5, sigmaColor=40, sigmaSpace=40)

#     # 2. Upscale with Lanczos (highest quality interpolation for text)
#     h, w = img.shape[:2]
#     img = cv2.resize(
#         img,
#         (w * UPSCALE_FACTOR, h * UPSCALE_FACTOR),
#         interpolation=cv2.INTER_LANCZOS4
#     )

#     # 3. Content-aware crop
#     bbox = detect_content_bbox(img)
#     if bbox:
#         img = img[bbox['top']:bbox['bottom'], bbox['left']:bbox['right']]

#     # 4. Deskew
#     img = deskew(img)

#     # 5. CLAHE contrast enhancement
#     img = enhance_contrast(img)

#     # 6. Sharpen
#     img = sharpen(img)

#     return img


# def clean_text(text):
#     """
#     Post-process OCR output to remove common artifacts:
#     - Collapse 3+ blank lines into 2
#     - Strip trailing whitespace per line
#     - Remove lone punctuation-only lines (OCR noise)
#     """
#     lines = text.splitlines()
#     cleaned = []
#     blank_count = 0
#     for line in lines:
#         stripped = line.rstrip()
#         if stripped == "":
#             blank_count += 1
#             if blank_count <= 2:
#                 cleaned.append("")
#         else:
#             blank_count = 0
#             # Drop lines that are purely noise (single stray characters/symbols)
#             if len(stripped) == 1 and not stripped.isalnum():
#                 continue
#             cleaned.append(stripped)
#     return "\n".join(cleaned).strip()


# def extract_text_from_image(image_path):
#     """Preprocess image then use Docling for OCR + layout analysis."""
#     if not os.path.exists(image_path):
#         print(f"Image not found: {image_path}")
#         return ""

#     img = cv2.imread(image_path)
#     if img is None:
#         print(f"Failed to load image: {image_path}")
#         return ""

#     processed = preprocess_for_ocr(img)

#     temp_path = Path(SAVE_FOLDER) / "temp_docling_input.png"
#     # imwrite with PNG compression 1 (fast, minimal loss) for best fidelity
#     cv2.imwrite(str(temp_path), processed, [cv2.IMWRITE_PNG_COMPRESSION, 1])

#     try:
#         result = converter.convert(str(temp_path))

#         # Markdown preserves answer-choice structure (A. B. C. D. as list items)
#         text = result.document.export_to_markdown()

#         # Fall back to plain text if markdown is empty
#         if not text or not text.strip():
#             text = result.document.export_to_text()

#         return clean_text(text)

#     except Exception as e:
#         print(f"Docling processing error: {e}")
#         return ""
#     finally:
#         if temp_path.exists():
#             try:
#                 temp_path.unlink()
#             except Exception:
#                 pass


# def main():
#     if not os.path.exists(SAVE_FOLDER):
#         os.makedirs(SAVE_FOLDER)
#         print(f"Created folder: {os.path.abspath(SAVE_FOLDER)}")

#     last_hash = None
#     print(f"Watching {SAVE_PATH} for changes...")

#     try:
#         while True:
#             current_hash = get_file_hash(SAVE_PATH)
#             if current_hash and current_hash != last_hash:
#                 print(f"Change detected. Processing with Docling...")
#                 start = time.time()
#                 extracted_text = extract_text_from_image(SAVE_PATH)

#                 if extracted_text:
#                     if os.path.exists(TXT_PATH):
#                         os.remove(TXT_PATH)
#                     with open(TXT_PATH, "w", encoding="utf-8") as f:
#                         f.write(extracted_text)
#                     duration = time.time() - start
#                     print(f"Updated {TXT_NAME} ({len(extracted_text)} chars) in {duration:.2f}s")
#                     print(f"   Preview: {extracted_text[:160].replace(chr(10), ' ')}...")
#                 else:
#                     print("No text extracted")

#                 last_hash = current_hash

#             time.sleep(CHECK_INTERVAL)

#     except KeyboardInterrupt:
#         print("\nStopped by user")
#     except Exception as e:
#         print(f"Runtime error: {e}")


# if __name__ == "__main__":
#     main()

# import cv2
# import pytesseract
# import time
# import os
# import hashlib
# import numpy as np
# import re

# pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'
# os.environ['TESSDATA_PREFIX'] = r'C:\Program Files\Tesseract-OCR\tessdata'

# # ==================== CONFIG ====================
# SAVE_FOLDER = "screenshots"            # Folder where screenshots are saved
# SAVE_NAME = "obs_screenshot.png"       # Screenshot file name
# SAVE_PATH = os.path.join(SAVE_FOLDER, SAVE_NAME)  # Full path to screenshot
# TXT_NAME = "questions.txt"             # Output text file name
# TXT_PATH = os.path.join(SAVE_FOLDER, TXT_NAME)    # Full path to text file
# FORMATTED_NAME = "questions_formatted.txt"  # New formatted text file name
# FORMATTED_PATH = os.path.join(SAVE_FOLDER, FORMATTED_NAME)  # Full path to formatted text file
# CHECK_INTERVAL = 5                     # Seconds to check for file changes (adjust as needed)
# PADDING = 10                           # Extra pixels margin so text isn't cut off (from crop script)
# BLACK_THRESHOLD = 30                   # Change to 20 or 40 if needed (from crop script)
# # ===============================================

# # Note: This script requires pytesseract and tesseract-OCR installed.
# # Install via: pip install pytesseract
# # Download tesseract from: https://github.com/tesseract-ocr/tesseract

# def get_file_hash(file_path):
#     """Compute MD5 hash of the file to detect changes."""
#     if not os.path.exists(file_path):
#         return None
#     hash_md5 = hashlib.md5()
#     with open(file_path, "rb") as f:
#         for chunk in iter(lambda: f.read(4096), b""):
#             hash_md5.update(chunk)
#     return hash_md5.hexdigest()

# def detect_content_bbox(img):
#     """
#     Detects the bounding box of non-whitespace content in the image.
#     Adapted from the crop script to work directly with cv2 image.
#     """
#     gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
#     # Find everything that is NOT black (black bars = whitespace)
#     _, binary = cv2.threshold(gray, BLACK_THRESHOLD, 255, cv2.THRESH_BINARY)
    
#     # Optional: clean up noise
#     kernel = np.ones((5,5), np.uint8)
#     binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
    
#     coords = cv2.findNonZero(binary)
#     if coords is None or len(coords) == 0:
#         print("⚠️ No content detected for cropping")
#         return None  # Return None if no content
    
#     x, y, w, h = cv2.boundingRect(coords)
    
#     # Add a little padding so we don't crop the edges of text
#     height, width = img.shape[:2]
#     left   = max(0, x - PADDING)
#     top    = max(0, y - PADDING)
#     right  = max(0, width - (x + w) - PADDING)
#     bottom = max(0, height - (y + h) - PADDING)
    
#     return {
#         "left": left,
#         "top": top,
#         "right": right,
#         "bottom": bottom,
#         "cx": width,
#         "cy": height
#     }

# def extract_text_from_image(image_path):
#     """Extract text from the image using OCR with enhanced preprocessing."""
#     if not os.path.exists(image_path):
#         print(f"❌ Image not found: {image_path}")
#         return ""
    
#     img = cv2.imread(image_path)
#     if img is None:
#         print(f"❌ Failed to load image: {image_path}")
#         return ""
    
#     # Upscale by 2x for better OCR resolution
#     height, width = img.shape[:2]
#     upscaled = cv2.resize(img, (width * 2, height * 2), interpolation=cv2.INTER_LINEAR)
    
#     # Detect and crop to content area
#     bbox = detect_content_bbox(upscaled)
#     if bbox:
#         cropped = upscaled[bbox['top']:bbox['cy'] - bbox['bottom'], bbox['left']:bbox['cx'] - bbox['right']]
#     else:
#         cropped = upscaled  # Fallback to full image if no bbox
    
#     # Denoise
#     denoised = cv2.GaussianBlur(cropped, (3, 3), 0)
    
#     # Grayscale
#     gray = cv2.cvtColor(denoised, cv2.COLOR_BGR2GRAY)
    
#     # Contrast enhancement (CLAHE)
#     clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
#     enhanced = clahe.apply(gray)
    
#     # Adaptive thresholding for varying light backgrounds
#     thresh = cv2.adaptiveThreshold(enhanced, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2)
    
#     # Extract text with custom Tesseract config
#     config = '--psm 6 --oem 3'  # PSM 6 for single block, OEM 3 for LSTM
#     text = pytesseract.image_to_string(thresh, config=config)
#     return text.strip()

# def format_extracted_text(raw_text):
#     """Format the raw OCR text to match the original image structure."""
#     # Step 1: Basic cleaning - remove noise, collapse spaces, normalize quotes
#     cleaned = re.sub(r'[_~"=|]+', ' ', raw_text)  # Remove special noise characters
#     cleaned = re.sub(r'\s+', ' ', cleaned)  # Collapse multiple spaces/newlines to single space
#     cleaned = re.sub(r'(ee|nn|oo|aaa|EEE|RRR|SSS|ggg|hhh|ooo|ppp|rrr|sss|ttt|uuu|vvv|www|xxx|yyy|zzz)+\b', '', cleaned)  # Remove repeated letter noise
#     cleaned = cleaned.replace('“', '"').replace('”', '"').replace('‘', "'").replace('’', "'")

#     # Step 2: Correct common OCR misreads (expand this dict as needed for new content)
#     corrections = {
#         'fallure': 'failure',
#         'UNKMOWN': 'UNKNOWN',
#         '1CD': 'ICD',
#         'Correet': 'Correct',
#         'Correetanswer': 'Correct Answer',
#         'Ratlonale': 'Rationale',
#         'Peedback': 'Feedback',
#         'Pulnfection': 'Infection',
#         'elOOK': 'look',
#         'shouid': 'should',
#         'preseni': 'present',
#         'R6S': 'R65',
#         'preseni': 'present',
#         'guidelings': 'guidelines',
#         'B64 81': 'D64.81',
#         '1056. 9': 'C56.9',
#         'TAS AXSAC': 'T45.1X5A',
#         'P64 81': 'D64.81',
#         'C569': 'C56.9',
#         'pdincorrectise': 'Incorrect',
#         'Tas. 1X80': 'T45.1X5A',
#         'D641': 'D64.81',
#         'CSE': 'C56',
#         'lCD': 'ICD',
#         '745.1X5': 'T45.1X5',
#         '064.81': 'D64.81',
#         'CS6': 'C56',
#         'Tobutar': 'Tabular',
#         'cade': 'code',
#         'firsts': 'first',
#         'Procrit®': 'Procrit',
#         'Procrit@': 'Procrit',
#         'oncologist': 'oncologist',
#         'antineoplastic': 'antineoplastic',
#         'anemla': 'anemia',
#         'neoplasm’': 'neoplasm',
#         'adverse effect': 'adverse effect',
#         'ilndex': 'Index',
#         'veith': 'with',
#         'snd': 'and',
#         'extenderAils': 'extender. A is',
#         'ROS.20': 'R65.20',
#         'ATO': 'A41.9',
#         # Add more generic corrections here if new errors appear in future extracts
#         'recieve': 'receive',
#         'guideline': 'guideline',  # Placeholder for common fixes
#     }
#     for wrong, right in corrections.items():
#         cleaned = re.sub(re.escape(wrong), right, cleaned, flags=re.IGNORECASE)

#     # Step 3: Structure into sections (adaptive to quiz format)
#     # Detect question starts (e.g., numbers in parentheses or "MULTIPLE CHOICE")
#     cleaned = re.sub(r'\((\d+)\)\s*MULTIPLE\s*CHOICE\s*(CORRECT|INCORRECT)?', lambda m: f'\n\n**Question {m.group(1)}: MULTIPLE CHOICE ({m.group(2) or ""})**\n', cleaned, flags=re.IGNORECASE)

#     # Add newlines for options (detect code-like patterns e.g., A41.9, R65.20)
#     cleaned = re.sub(r'([A-Z0-9]\.[0-9]+(?:,\s*[A-Z0-9]\.[0-9]+)*)', r'\n- \1', cleaned)

#     # Detect and format sections like Correct Answer, Rationale, Feedback, Incorrect
#     cleaned = re.sub(r'Correct Answer[:, ]*', '\n**Correct Answer:** ', cleaned, flags=re.IGNORECASE)
#     cleaned = re.sub(r'Rationale[:, ]*', '\n**Rationale:** ', cleaned, flags=re.IGNORECASE)
#     cleaned = re.sub(r'Feedback[:, ]*', '\n**Feedback:** ', cleaned, flags=re.IGNORECASE)
#     cleaned = re.sub(r'Incorrect[:, ]*', '\n**Your Answer (Incorrect):** ', cleaned, flags=re.IGNORECASE)

#     # Remove junk sections (adapt patterns to common noise)
#     junk_patterns = [
#         r'Attempt with highest result.*?(?=\(1\))',  # Header junk
#         r'RECEIPT:.*?',  # Receipt lines
#         r'Nour instructor.*?',  # Instructor notes
#         r'Gamma\).*?',  # Random words
#         r'CUNEATE.*?(?=A 4S)',  # More junk
#         r'GSMID.*?(?=Referencing)',  # End junk
#     ]
#     for pattern in junk_patterns:
#         cleaned = re.sub(pattern, '', cleaned, flags=re.IGNORECASE | re.DOTALL)

#     # Final trim: Split into lines, remove empty, join
#     lines = [line.strip() for line in cleaned.split('\n') if line.strip()]
#     formatted = '\n'.join(lines)
#     return formatted

# def main():
#     if not os.path.exists(SAVE_FOLDER):
#         os.makedirs(SAVE_FOLDER)
#         print(f"📁 Created folder: {os.path.abspath(SAVE_FOLDER)}")
    
#     last_hash = None
#     print(f"✅ Starting file watcher for {SAVE_PATH}. Checking every {CHECK_INTERVAL} seconds...")
    
#     try:
#         while True:
#             current_hash = get_file_hash(SAVE_PATH)
#             if current_hash and current_hash != last_hash:
#                 print(f"🔄 Detected change in {SAVE_NAME}. Extracting text...")
#                 extracted_text = extract_text_from_image(SAVE_PATH)
#                 if extracted_text:
#                     with open(TXT_PATH, "w", encoding="utf-8") as f:
#                         f.write(extracted_text)
#                     print(f"📝 Updated {TXT_NAME} with new text (length: {len(extracted_text)} chars)")
                    
#                     # Now format the extracted text
#                     formatted_text = format_extracted_text(extracted_text)
#                     with open(FORMATTED_PATH, "w", encoding="utf-8") as f:
#                         f.write(formatted_text)
#                     print(f"📄 Updated formatted {FORMATTED_NAME} (length: {len(formatted_text)} chars)")
#                 else:
#                     print("⚠️ No text extracted")
#                 last_hash = current_hash
#             time.sleep(CHECK_INTERVAL)
#     except KeyboardInterrupt:
#         print("\n🛑 Stopped by user")
#     except Exception as e:
#         print(f"❌ Error: {e}")

# if __name__ == "__main__":
#     main()

import cv2
import pytesseract
import time
import os
import hashlib
import numpy as np
import re

pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'
os.environ['TESSDATA_PREFIX'] = r'C:\Program Files\Tesseract-OCR\tessdata'

# ==================== CONFIG ====================
SAVE_FOLDER       = "screenshots"
SAVE_NAME         = "obs_screenshot.png"
SAVE_PATH         = os.path.join(SAVE_FOLDER, SAVE_NAME)
TXT_NAME          = "questions.txt"
TXT_PATH          = os.path.join(SAVE_FOLDER, TXT_NAME)
FORMATTED_NAME    = "questions_formatted.txt"
FORMATTED_PATH    = os.path.join(SAVE_FOLDER, FORMATTED_NAME)
CHECK_INTERVAL    = 5
PADDING           = 20   # generous — never clips edge text
BLACK_THRESHOLD   = 8    # catches near-black OBS borders without eating content
UPSCALE_FACTOR    = 3    # 3x Lanczos gives Tesseract much more pixel data
# ================================================


# ─────────────────────────────────────────────
#  UTILITIES
# ─────────────────────────────────────────────

def get_file_hash(path):
    if not os.path.exists(path):
        return None
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(4096), b""):
            h.update(chunk)
    return h.hexdigest()


# ─────────────────────────────────────────────
#  PREPROCESSING
# ─────────────────────────────────────────────

def detect_content_bbox(img):
    """
    Returns absolute pixel coordinates (left, top, right, bottom) of the
    non-black content region.  Adds PADDING on all sides.
    Bug-fixed vs previous version — uses absolute coords, not margins.
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray, BLACK_THRESHOLD, 255, cv2.THRESH_BINARY)
    kernel = np.ones((5, 5), np.uint8)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

    coords = cv2.findNonZero(binary)
    if coords is None or len(coords) == 0:
        return None

    x, y, w, h = cv2.boundingRect(coords)
    H, W = img.shape[:2]

    return {
        "left":   max(0, x - PADDING),
        "top":    max(0, y - PADDING),
        "right":  min(W, x + w + PADDING),   # ✅ absolute right edge
        "bottom": min(H, y + h + PADDING),   # ✅ absolute bottom edge
    }


def preprocess_for_ocr(img):
    """
    Pipeline tuned for clean digital quiz screenshots:

      1. Upscale 3x  — Lanczos4 preserves text edge sharpness
      2. Crop        — removes black OBS letterbox borders (fixed coords)
      3. Grayscale
      4. Auto-invert — white-on-dark fails OCR without this
      5. Bilateral   — edge-preserving denoise (kills JPEG artifacts)
      6. CLAHE       — evens brightness across the whole image
      7. Unsharp     — crisps character edges before binarization
      8. Otsu        — clean binary; far better than adaptive for digital src
    """
    # 1. Upscale
    h, w = img.shape[:2]
    img = cv2.resize(
        img,
        (w * UPSCALE_FACTOR, h * UPSCALE_FACTOR),
        interpolation=cv2.INTER_LANCZOS4,
    )

    # 2. Crop
    bbox = detect_content_bbox(img)
    if bbox:
        img = img[bbox["top"]:bbox["bottom"], bbox["left"]:bbox["right"]]

    # 3. Grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # 4. Auto-invert dark backgrounds
    if cv2.mean(gray)[0] < 128:
        gray = cv2.bitwise_not(gray)

    # 5. Bilateral filter — removes noise, keeps text edges sharp
    denoised = cv2.bilateralFilter(gray, d=5, sigmaColor=30, sigmaSpace=30)

    # 6. CLAHE contrast boost
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(denoised)

    # 7. Unsharp mask
    blurred = cv2.GaussianBlur(enhanced, (0, 0), sigmaX=1.5)
    sharpened = cv2.addWeighted(enhanced, 1.5, blurred, -0.5, 0)

    # 8. Otsu binarization — optimal for clean digital screenshots
    _, binary = cv2.threshold(sharpened, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    return binary


# ─────────────────────────────────────────────
#  OCR
# ─────────────────────────────────────────────

def clean_ocr_output(text):
    """Strip OCR noise: lone symbols, excess blank lines, trailing spaces."""
    lines = text.splitlines()
    cleaned = []
    blank_count = 0
    for line in lines:
        stripped = line.rstrip()
        if not stripped:
            blank_count += 1
            if blank_count <= 2:
                cleaned.append("")
        else:
            blank_count = 0
            if len(stripped) == 1 and not stripped.isalnum():
                continue  # drop stray punctuation noise
            cleaned.append(stripped)
    return "\n".join(cleaned).strip()


# ─── Replace your extract_text_from_image function ───

def extract_text_from_image(image_path):
    if not os.path.exists(image_path):
        print(f"❌ Image not found: {image_path}")
        return ""

    img = cv2.imread(image_path)
    if img is None:
        print(f"❌ Failed to load image: {image_path}")
        return ""

    processed = preprocess_for_ocr(img)

    # Also run a softened version — mild blur before Otsu preserves digit bowls/tails
    blurred_soft = cv2.GaussianBlur(processed, (3, 3), 0)
    _, processed_soft = cv2.threshold(blurred_soft, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    base_cfg = "--oem 3 -l eng"

    raw_6   = pytesseract.image_to_string(processed,      config=f"--psm 6  {base_cfg}")
    raw_11  = pytesseract.image_to_string(processed,      config=f"--psm 11 {base_cfg}")
    raw_4   = pytesseract.image_to_string(processed_soft, config=f"--psm 4  {base_cfg}")  # ← new: single column, soft binarize

    result_6  = clean_ocr_output(raw_6)
    result_11 = clean_ocr_output(raw_11)
    result_4  = clean_ocr_output(raw_4)

    # Pick the longest result — most content captured wins
    best = max([result_6, result_11, result_4], key=len)
    return best


# ─── Add this function and call it inside format_extracted_text ───

def fix_digit_ocr_errors(text):
    """
    Tesseract commonly misreads '9' as 'q' or 'g' inside ICD/medical codes.
    These patterns are unambiguous in context — safe to correct globally.
    """
    fixes = [
        # ICD code digit fixes — 9 misread as q or g
        (r'\bC5([qg])\b',          r'C59'),       # C5q → C59, C5g → C59
        (r'\bC56\.([qg])\b',       r'C56.9'),     # C56.q → C56.9
        (r'\bA4([qg])\.([qg])\b',  r'A49.9'),     # A4q.q → A49.9
        (r'\bR65\.2([qg])\b',      r'R65.20'),    # R65.2q → R65.20
        (r'\bD64\.8([qg])\b',      r'D64.81'),    # D64.8q → D64.81 (1 not 9 but catches g/q)
        (r'\bT45\.1X([qg])A\b',    r'T45.1X9A'),  # T45.1XqA → T45.1X9A
        # Generic: lone 'q' or 'g' between digits in code-like strings is almost always '9'
        (r'(?<=\d)([qg])(?=\d)',   r'9'),          # e.g. 1q3 → 193
        (r'(?<=\d)([qg])\b',       r'9'),          # e.g. R659 trailing
        (r'\b([qg])(?=\d)',        r'9'),          # e.g. leading q56 → 956
    ]
    for pattern, replacement in fixes:
        text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)
    return text
# ─────────────────────────────────────────────
#  POST-PROCESSING / FORMATTING
# ─────────────────────────────────────────────

CORRECTIONS = {
    'fallure':         'failure',
    'UNKMOWN':         'UNKNOWN',
    '1CD':             'ICD',
    'lCD':             'ICD',
    'ilndex':          'Index',
    'Correet':         'Correct',
    'Correetanswer':   'Correct Answer',
    'Ratlonale':       'Rationale',
    'Peedback':        'Feedback',
    'Pulnfection':     'Infection',
    'elOOK':           'look',
    'shouid':          'should',
    'preseni':         'present',
    'guidelings':      'guidelines',
    'anemla':          'anemia',
    'veith':           'with',
    'snd':             'and',
    'recieve':         'receive',
    'Tobutar':         'Tabular',
    'cade':            'code',
    'firsts':          'first',
    'pdincorrectise':  'Incorrect',
    # ICD codes
    'B64 81':  'D64.81',
    'P64 81':  'D64.81',
    'D641':    'D64.81',
    '064.81':  'D64.81',
    '1056. 9': 'C56.9',
    'C569':    'C56.9',
    'CSE':     'C56',
    'CS6':     'C56',
    'R6S':     'R65',
    'ROS.20':  'R65.20',
    'ATO':     'A41.9',
    'TAS AXSAC': 'T45.1X5A',
    'Tas. 1X80': 'T45.1X5A',
    '745.1X5':   'T45.1X5',
}


def format_extracted_text(raw_text):
    """Structure raw OCR output into readable quiz format."""
    cleaned = re.sub(r'[_~"=|]+', ' ', raw_text)
    cleaned = re.sub(r'\s+', ' ', cleaned)
    # Remove repeated-letter OCR noise (eee, RRR, sss …)
    cleaned = re.sub(r'([a-zA-Z])\1{2,}', '', cleaned)
    cleaned = cleaned.replace('\u201c', '"').replace('\u201d', '"') \
                     .replace('\u2018', "'").replace('\u2019', "'")

    for wrong, right in CORRECTIONS.items():
        cleaned = re.sub(re.escape(wrong), right, cleaned, flags=re.IGNORECASE)

    # Structure question headers
    cleaned = re.sub(
        r'\((\d+)\)\s*MULTIPLE\s*CHOICE\s*(CORRECT|INCORRECT)?',
        lambda m: f'\n\n**Question {m.group(1)}: MULTIPLE CHOICE ({m.group(2) or ""})**\n',
        cleaned, flags=re.IGNORECASE
    )

    # Format ICD code answer options as list items
    cleaned = re.sub(r'([A-Z0-9]\.[0-9]+(?:,\s*[A-Z0-9]\.[0-9]+)*)', r'\n- \1', cleaned)

    # Section labels
    cleaned = re.sub(r'Correct Answer[:, ]*',        '\n**Correct Answer:** ',         cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r'Rationale[:, ]*',             '\n**Rationale:** ',              cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r'Feedback[:, ]*',              '\n**Feedback:** ',               cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r'Incorrect[:, ]*',             '\n**Your Answer (Incorrect):** ', cleaned, flags=re.IGNORECASE)

    lines = [line.strip() for line in cleaned.split('\n') if line.strip()]
    return '\n'.join(lines)



# ─────────────────────────────────────────────
#  MAIN LOOP
# ─────────────────────────────────────────────

def main():
    os.makedirs(SAVE_FOLDER, exist_ok=True)
    last_hash = None
    print(f"👁  Watching {SAVE_PATH} — checking every {CHECK_INTERVAL}s")

    try:
        while True:
            current_hash = get_file_hash(SAVE_PATH)
            if current_hash and current_hash != last_hash:
                print("🔄 Change detected — extracting...")
                start = time.time()

                text = extract_text_from_image(SAVE_PATH)

                if text:
                    with open(TXT_PATH, "w", encoding="utf-8") as f:
                        f.write(text)
                    print(f"📝 {TXT_NAME}: {len(text)} chars in {time.time()-start:.2f}s")
                    print(f"   Preview: {text[:160].replace(chr(10), ' ')}...")

                    formatted = format_extracted_text(text)
                    with open(FORMATTED_PATH, "w", encoding="utf-8") as f:
                        f.write(formatted)
                    print(f"📄 {FORMATTED_NAME}: {len(formatted)} chars")
                else:
                    print("⚠️  No text extracted")

                last_hash = current_hash

            time.sleep(CHECK_INTERVAL)

    except KeyboardInterrupt:
        print("\n🛑 Stopped")
    except Exception as e:
        print(f"❌ Error: {e}")


if __name__ == "__main__":
    main()