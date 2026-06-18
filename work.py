import base64
import cv2
import numpy as np
import time
import os
import hashlib
import gc
import psutil
from obswebsocket import obsws, requests
import easyocr
import torch  # for GPU cache clearing if needed

# ==================== CONFIG ====================
HOST = "localhost"
PORT = 4451
PASSWORD = os.getenv("OBS_PASSWORD", "")
SOURCE_NAME = "Video Capture Device"
FILTER_NAME = "CropFilter"

SAVE_FOLDER = "screenshots"
SAVE_NAME = "obs_screenshot.png"
SAVE_PATH = os.path.join(SAVE_FOLDER, SAVE_NAME)
TXT_NAME = "questions.txt"
TXT_PATH = os.path.join(SAVE_FOLDER, TXT_NAME)

CHECK_INTERVAL = 20          # Increased a bit to reduce frequency (was 15)
PADDING = 10
BLACK_THRESHOLD = 30

OCR_GPU = False              # Set to True only if you have CUDA and want GPU

# NEW: Resource Limits
MAX_CPU_PERCENT = 30
MAX_MEMORY_PERCENT = 30      # of total system memory

# ===============================================

def limit_resources():
    """Apply CPU priority, affinity, and monitor memory."""
    p = psutil.Process(os.getpid())
    
    # Lower priority so other apps get preference
    try:
        p.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
        print("✅ Set process priority to BELOW_NORMAL")
    except:
        print("⚠️ Could not set priority")

    # Limit to fewer cores to cap CPU usage (~40% on typical 4-8 core laptops)
    try:
        cores = psutil.cpu_count(logical=True)
        allowed_cores = max(1, int(cores * (MAX_CPU_PERCENT / 100)) + 1)
        p.cpu_affinity(list(range(allowed_cores)))
        print(f"✅ Limited CPU affinity to first {allowed_cores} cores (~{MAX_CPU_PERCENT}% target)")
    except Exception as e:
        print(f"⚠️ Could not set CPU affinity: {e}")

def monitor_memory():
    """Soft memory limit - warn and force cleanup if approaching limit."""
    mem = psutil.virtual_memory()
    used_percent = mem.percent
    if used_percent > MAX_MEMORY_PERCENT:
        print(f"⚠️ Memory usage high ({used_percent:.1f}%) - forcing cleanup")
        gc.collect()
        if OCR_GPU and torch.cuda.is_available():
            torch.cuda.empty_cache()
        # Optional: try to trim working set (Windows only)
        try:
            p = psutil.Process(os.getpid())
            p.memory_info()  # trigger refresh
        except:
            pass
    return used_percent

# Global OCR reader (load once - big performance win)
print("🔄 Loading EasyOCR reader (this may take a moment)...")
reader = easyocr.Reader(['en'], gpu=OCR_GPU, verbose=False)
print("✅ EasyOCR reader loaded")

def connect_obs():
    ws = obsws(HOST, PORT, PASSWORD)
    ws.connect()
    return ws

def get_source_screenshot(ws, source_name):
    response = ws.call(requests.GetSourceScreenshot(
        sourceName=source_name, imageFormat="png", imageCompressionQuality=-1
    ))
    image_data = response.datain["imageData"]
    if image_data.startswith("data:image/png;base64,"):
        image_data = image_data.split(",", 1)[1]
    return base64.b64decode(image_data)

def detect_content_bbox(image_bytes_or_img, is_bytes=True):
    if is_bytes:
        nparr = np.frombuffer(image_bytes_or_img, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    else:
        img = image_bytes_or_img
    
    if img is None:
        raise Exception("Failed to decode image")

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray, BLACK_THRESHOLD, 255, cv2.THRESH_BINARY)
    kernel = np.ones((5,5), np.uint8)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

    coords = cv2.findNonZero(binary)
    if coords is None or len(coords) == 0:
        raise Exception("No content detected")

    x, y, w, h = cv2.boundingRect(coords)
    height, width = img.shape[:2]

    return {
        "left": max(0, x - PADDING),
        "top": max(0, y - PADDING),
        "right": max(0, width - (x + w) - PADDING),
        "bottom": max(0, height - (y + h) - PADDING),
        "relative": False, "cx": width, "cy": height
    }

def apply_crop_filter(ws, source_name, filter_name, crop_settings):
    try:
        filters = ws.call(requests.GetSourceFilterList(sourceName=source_name)).datain["filters"]
        if not any(f["filterName"] == filter_name for f in filters):
            ws.call(requests.CreateSourceFilter(
                sourceName=source_name, filterName=filter_name,
                filterKind="crop_filter", filterSettings={}
            ))
    except:
        pass

    ws.call(requests.SetSourceFilterSettings(
        sourceName=source_name, filterName=filter_name, filterSettings=crop_settings
    ))

def deskew_image(gray):
    edges = cv2.Canny(gray, 50, 150, apertureSize=3)
    lines = cv2.HoughLinesP(edges, 1, np.pi/180, 100, minLineLength=100, maxLineGap=10)
    if lines is not None:
        angles = [np.arctan2(y2-y1, x2-x1) * 180 / np.pi for line in lines for x1,y1,x2,y2 in [line[0]]]
        median_angle = np.median(angles)
        if abs(median_angle) > 0.5:
            (h, w) = gray.shape[:2]
            M = cv2.getRotationMatrix2D((w//2, h//2), median_angle, 1.0)
            return cv2.warpAffine(gray, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return gray

def extract_text_from_image(image_path):
    img = cv2.imread(image_path)
    if img is None:
        return ""

    # Lighter upscale to reduce memory/CPU
    h, w = img.shape[:2]
    upscaled = cv2.resize(img, (int(w*1.5), int(h*1.5)), interpolation=cv2.INTER_LINEAR)

    try:
        bbox = detect_content_bbox(upscaled, is_bytes=False)
        cropped = upscaled[bbox['top']:bbox['cy']-bbox['bottom'], 
                          bbox['left']:bbox['cx']-bbox['right']]
    except:
        cropped = upscaled

    gray = cv2.cvtColor(cropped, cv2.COLOR_BGR2GRAY)
    denoised = cv2.bilateralFilter(gray, 5, 75, 75)   # lighter filter
    deskewed = deskew_image(denoised)

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    enhanced = clahe.apply(deskewed)

    thresh = cv2.adaptiveThreshold(enhanced, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                   cv2.THRESH_BINARY, 11, 2)

    # Use the global reader
    results = reader.readtext(thresh, detail=0, paragraph=True, workers=2)
    return '\n'.join(results).strip()

def main():
    if not os.path.exists(SAVE_FOLDER):
        os.makedirs(SAVE_FOLDER)

    limit_resources()   # Apply CPU limits at start

    ws = connect_obs()
    print("✅ Connected to OBS! Auto-crop + OCR running with resource limits...")

    last_hash = None

    try:
        while True:
            image_bytes = get_source_screenshot(ws, SOURCE_NAME)

            with open(SAVE_PATH, "wb") as f:
                f.write(image_bytes)

            # Always apply crop
            try:
                crop_settings = detect_content_bbox(image_bytes)
                apply_crop_filter(ws, SOURCE_NAME, FILTER_NAME, crop_settings)
                print(f"✂️ Crop applied")
            except Exception as e:
                print(f"⚠️ Crop failed: {e}")

            # OCR only when changed
            current_hash = hashlib.md5(image_bytes).hexdigest()
            if current_hash != last_hash:
                print("🔍 Running OCR...")
                text = extract_text_from_image(SAVE_PATH)
                
                if text:
                    with open(TXT_PATH, "w", encoding="utf-8") as f:
                        f.write(text)
                    print(f"📝 Saved {len(text)} characters to {TXT_NAME}")
                
                # Cleanup after OCR
                gc.collect()
                if OCR_GPU and torch.cuda.is_available():
                    torch.cuda.empty_cache()
                
                last_hash = current_hash
            else:
                print("🔄 No change - skipping OCR")

            # Monitor memory
            monitor_memory()

            time.sleep(CHECK_INTERVAL)

    except KeyboardInterrupt:
        print("\n🛑 Stopped")
    except Exception as e:
        print(f"❌ Error: {e}")
    finally:
        ws.disconnect()
        print("✅ OBS connection closed")

if __name__ == "__main__":
    main()