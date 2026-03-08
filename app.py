import os
import cv2
import numpy as np
from flask import Flask, render_template, request, jsonify, send_file
from werkzeug.utils import secure_filename
from pathlib import Path
from ultralytics import YOLO
import base64
from io import BytesIO
from PIL import Image

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['OUTPUT_FOLDER'] = 'outputs'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max

# Create directories
Path(app.config['UPLOAD_FOLDER']).mkdir(exist_ok=True)
Path(app.config['OUTPUT_FOLDER']).mkdir(exist_ok=True)

# Load YOLO model
model = YOLO("yolov8n.pt")

ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

# ============================================================
# ENHANCED IMAGE PROCESSING FUNCTIONS
# ============================================================

def enhance_fog(image):
    """Advanced fog removal using Dark Channel Prior"""
    img = image.astype(np.float32) / 255.0
    dark = np.min(img, axis=2)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
    dark = cv2.erode(dark, kernel)
    A = np.max(img)
    t = 1 - 0.95 * dark
    t = np.clip(t, 0.1, 1)
    J = (img - A) / t[:, :, None] + A
    J = np.clip(J, 0, 1)
    return (J * 255).astype(np.uint8)

def enhance_sandstorm(image):
    """Enhanced sandstorm/dust removal"""
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=4.0, tileGridSize=(8, 8))
    cl = clahe.apply(l)
    merged = cv2.merge((cl, a, b))
    enhanced = cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)
    kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
    sharpened = cv2.filter2D(enhanced, -1, kernel)
    return sharpened

def enhance_rain(image):
    """Rain removal with bilateral filtering"""
    median = cv2.medianBlur(image, 5)
    bilateral = cv2.bilateralFilter(median, 9, 75, 75)
    return bilateral

def enhance_snow(image):
    """Snow enhancement with histogram equalization"""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    v = cv2.equalizeHist(v)
    merged = cv2.merge((h, s, v))
    return cv2.cvtColor(merged, cv2.COLOR_HSV2BGR)

def enhance_lowlight(image):
    """Advanced low-light enhancement"""
    gamma = 1.5
    table = np.array([(i / 255.0) ** (1 / gamma) * 255 for i in range(256)]).astype("uint8")
    bright = cv2.LUT(image, table)
    lab = cv2.cvtColor(bright, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    cl = clahe.apply(l)
    merged = cv2.merge((cl, a, b))
    enhanced = cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)
    # Additional sharpening
    kernel = np.array([[-1, -1, -1], [-1, 9, -1], [-1, -1, -1]])
    sharpened = cv2.filter2D(enhanced, -1, kernel)
    return sharpened

def detect_weather_condition(image):
    """Auto-detect weather condition from image"""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # Calculate metrics
    brightness = np.mean(gray)
    contrast = np.std(gray)
    saturation = np.mean(hsv[:, :, 1])
    
    # Low light detection
    if brightness < 80:
        return 'lowlight'
    
    # Fog/haze detection (low contrast, high brightness)
    if contrast < 40 and brightness > 120:
        return 'fog'
    
    # Snow detection (high brightness, low saturation)
    if brightness > 180 and saturation < 50:
        return 'snow'
    
    # Rain detection (medium contrast, bluish tint)
    if contrast < 50 and np.mean(hsv[:, :, 0]) > 90:
        return 'rain'
    
    # Sandstorm detection (yellowish, low contrast)
    if saturation < 60 and np.mean(hsv[:, :, 0]) < 40:
        return 'sandstorm'
    
    return 'normal'

def enhance_by_weather(image, weather_type):
    """Apply appropriate enhancement based on weather"""
    weather_type = weather_type.lower()
    
    if "fog" in weather_type or "haze" in weather_type:
        return enhance_fog(image)
    elif "sand" in weather_type or "dust" in weather_type:
        return enhance_sandstorm(image)
    elif "rain" in weather_type:
        return enhance_rain(image)
    elif "snow" in weather_type:
        return enhance_snow(image)
    elif "light" in weather_type or "low" in weather_type or "dark" in weather_type:
        return enhance_lowlight(image)
    else:
        return image

def image_to_base64(image):
    """Convert OpenCV image to base64 string"""
    _, buffer = cv2.imencode('.jpg', image)
    return base64.b64encode(buffer).decode('utf-8')

# ============================================================
# ROUTES
# ============================================================

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/process', methods=['POST'])
def process_image():
    if 'image' not in request.files:
        return jsonify({'error': 'No image uploaded'}), 400
    
    file = request.files['image']
    weather_type = request.form.get('weather', 'auto')
    
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    
    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        # Read image
        image = cv2.imread(filepath)
        
        # Auto-detect weather if needed
        if weather_type == 'auto':
            weather_type = detect_weather_condition(image)
        
        # Enhance image
        enhanced = enhance_by_weather(image, weather_type)
        
        # Run object detection on ORIGINAL image
        results_original = model(image, conf=0.25)[0]
        detected_original = results_original.plot()
        
        # Get detection info from original
        boxes_original = results_original.boxes
        detections_original = []
        for box in boxes_original:
            cls = int(box.cls[0])
            conf = float(box.conf[0])
            detections_original.append({
                'class': results_original.names[cls],
                'confidence': round(conf * 100, 2)
            })
        
        # Run object detection on ENHANCED image
        results_enhanced = model(enhanced, conf=0.25)[0]
        detected_enhanced = results_enhanced.plot()
        
        # Get detection info from enhanced
        boxes_enhanced = results_enhanced.boxes
        detections_enhanced = []
        for box in boxes_enhanced:
            cls = int(box.cls[0])
            conf = float(box.conf[0])
            detections_enhanced.append({
                'class': results_enhanced.names[cls],
                'confidence': round(conf * 100, 2)
            })
        
        # Save outputs
        output_original = f"detected_original_{filename}"
        output_enhanced = f"detected_enhanced_{filename}"
        cv2.imwrite(os.path.join(app.config['OUTPUT_FOLDER'], output_original), detected_original)
        cv2.imwrite(os.path.join(app.config['OUTPUT_FOLDER'], output_enhanced), detected_enhanced)
        
        # Convert images to base64
        original_b64 = image_to_base64(image)
        detected_original_b64 = image_to_base64(detected_original)
        enhanced_b64 = image_to_base64(enhanced)
        detected_enhanced_b64 = image_to_base64(detected_enhanced)
        
        return jsonify({
            'success': True,
            'weather_detected': weather_type,
            'original_image': original_b64,
            'detected_original_image': detected_original_b64,
            'enhanced_image': enhanced_b64,
            'detected_enhanced_image': detected_enhanced_b64,
            'detections_original': detections_original,
            'detections_enhanced': detections_enhanced,
            'num_objects_original': len(detections_original),
            'num_objects_enhanced': len(detections_enhanced)
        })
    
    return jsonify({'error': 'Invalid file type'}), 400

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=8080)
