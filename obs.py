import base64
import cv2
import numpy as np
from obswebsocket import obsws, requests
import time
import os  # Added for path handling

# ==================== CONFIG ====================
HOST = "localhost"
PORT = 4451
PASSWORD = os.getenv("OBS_PASSWORD", "")
SOURCE_NAME = "Video Capture Device"   # This one is working
FILTER_NAME = "CropFilter"
CHECK_INTERVAL = 10                    # Updated to 30 seconds
PADDING = 10                           # Extra pixels margin so text isn't cut off
BLACK_THRESHOLD = 10                  # Change to 20 or 40 if needed
SAVE_FOLDER = "screenshots"            # Folder to save in
SAVE_NAME = "obs_screenshot.png"       # File name
SAVE_PATH = os.path.join(SAVE_FOLDER, SAVE_NAME)  # Full path
# ===============================================

def connect_obs():
    ws = obsws(HOST, PORT, PASSWORD)
    ws.connect()
    return ws

def get_source_screenshot(ws, source_name):
    response = ws.call(requests.GetSourceScreenshot(
        sourceName=source_name,
        imageFormat="png",
        imageCompressionQuality=-1
    ))
    if not response.status:
        print(f"OBS Error: {response.datain.get('message', 'Unknown')}")
        raise Exception("Failed to get screenshot")
    
    image_data = response.datain["imageData"]
    if image_data.startswith("data:image/png;base64,"):
        image_data = image_data.split(",", 1)[1]
    return base64.b64decode(image_data)

def detect_content_bbox(image_bytes):
    nparr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img is None:
        raise Exception("Failed to decode image")
    
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Find everything that is NOT black (black bars = whitespace)
    _, binary = cv2.threshold(gray, BLACK_THRESHOLD, 255, cv2.THRESH_BINARY)
    
    # Optional: clean up noise
    kernel = np.ones((5,5), np.uint8)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
    
    coords = cv2.findNonZero(binary)
    if coords is None or len(coords) == 0:
        raise Exception("No content detected")
    
    x, y, w, h = cv2.boundingRect(coords)
    
    # Add a little padding so we don't crop the edges of text
    height, width = img.shape[:2]
    left   = max(0, x - PADDING)
    top    = max(0, y - PADDING)
    right  = max(0, width - (x + w) - PADDING)
    bottom = max(0, height - (y + h) - PADDING)
    
    return {
        "left": left,
        "top": top,
        "right": right,
        "bottom": bottom,
        "relative": False,
        "cx": width,
        "cy": height
    }

def apply_crop_filter(ws, source_name, filter_name, crop_settings):
    # Create filter if it doesn't exist
    try:
        filters = ws.call(requests.GetSourceFilterList(sourceName=source_name)).datain["filters"]
        if not any(f["filterName"] == filter_name for f in filters):
            ws.call(requests.CreateSourceFilter(
                sourceName=source_name,
                filterName=filter_name,
                filterKind="crop_filter",
                filterSettings={}
            ))
    except:
        pass  # filter already exists or minor error
    
    ws.call(requests.SetSourceFilterSettings(
        sourceName=source_name,
        filterName=filter_name,
        filterSettings=crop_settings
    ))

def main():
    ws = connect_obs()
    print("✅ Connected to OBS! Starting auto-crop every", CHECK_INTERVAL, "seconds...")
    
    # NEW: Create the screenshots folder if it doesn't exist
    if not os.path.exists(SAVE_FOLDER):
        os.makedirs(SAVE_FOLDER)
        print(f"📁 Created folder: {os.path.abspath(SAVE_FOLDER)}")
    
    try:
        while True:
            print("Checking for whitespace...")
            image_bytes = get_source_screenshot(ws, SOURCE_NAME)
            
            # Save the screenshot to the specified folder and name (overwrites previous)
            with open(SAVE_PATH, "wb") as f:
                f.write(image_bytes)
            print(f"📸 Saved screenshot to: {os.path.abspath(SAVE_PATH)}")
            
            crop_settings = detect_content_bbox(image_bytes)
            
            apply_crop_filter(ws, SOURCE_NAME, FILTER_NAME, crop_settings)
            print(f"✅ Applied crop → left:{crop_settings['left']} top:{crop_settings['top']} "
                  f"right:{crop_settings['right']} bottom:{crop_settings['bottom']}")
            
            time.sleep(CHECK_INTERVAL)
    except KeyboardInterrupt:
        print("\n🛑 Stopped by user")
    except Exception as e:
        print(f"❌ Error: {e}")
    finally:
        ws.disconnect()

if __name__ == "__main__":
    main()