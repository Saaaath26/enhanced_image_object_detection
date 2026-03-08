import cv2
import numpy as np
from pathlib import Path
import sys
from ultralytics import YOLO
import matplotlib.pyplot as plt

# Load YOLO model
print("Loading YOLOv8 model...")
model = YOLO("yolov8n.pt")

# ============================================================
# ADVANCED IMAGE ENHANCEMENT FUNCTIONS
# ============================================================

def remove_fog(image):
    """Advanced fog removal using Dark Channel Prior"""
    print("Removing fog/haze...")
    img = image.astype(np.float32) / 255.0
    
    # Dark channel prior
    dark = np.min(img, axis=2)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
    dark = cv2.erode(dark, kernel)
    
    # Atmospheric light
    A = np.max(img)
    
    # Transmission map
    t = 1 - 0.95 * dark
    t = np.clip(t, 0.1, 1)
    
    # Recover scene radiance
    J = (img - A) / t[:, :, None] + A
    J = np.clip(J, 0, 1)
    
    return (J * 255).astype(np.uint8)

def remove_rain(image):
    """Rain removal with bilateral filtering"""
    print("Removing rain...")
    median = cv2.medianBlur(image, 5)
    bilateral = cv2.bilateralFilter(median, 9, 75, 75)
    return bilateral

def remove_dust_sandstorm(image):
    """Enhanced dust/sandstorm removal"""
    print("Removing dust/sandstorm...")
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    
    clahe = cv2.createCLAHE(clipLimit=4.0, tileGridSize=(8, 8))
    cl = clahe.apply(l)
    
    merged = cv2.merge((cl, a, b))
    enhanced = cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)
    
    kernel = np.array([[0, -1, 0], 
                       [-1, 5, -1], 
                       [0, -1, 0]])
    sharpened = cv2.filter2D(enhanced, -1, kernel)
    
    return sharpened

def remove_snow(image):
    """Snow enhancement with histogram equalization"""
    print("Enhancing snowy image...")
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    
    v = cv2.equalizeHist(v)
    
    merged = cv2.merge((h, s, v))
    enhanced = cv2.cvtColor(merged, cv2.COLOR_HSV2BGR)
    
    return enhanced

def enhance_lowlight(image):
    """Advanced low-light enhancement"""
    print("Enhancing low-light image...")
    
    gamma = 1.8
    table = np.array([(i / 255.0) ** (1 / gamma) * 255 for i in range(256)]).astype("uint8")
    bright = cv2.LUT(image, table)
    
    lab = cv2.cvtColor(bright, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    cl = clahe.apply(l)
    
    merged = cv2.merge((cl, a, b))
    enhanced = cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)
    
    kernel = np.array([[-1, -1, -1], 
                       [-1, 9, -1], 
                       [-1, -1, -1]])
    sharpened = cv2.filter2D(enhanced, -1, kernel)
    
    return sharpened

def detect_weather_condition(image):
    """Auto-detect weather condition from image"""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    brightness = np.mean(gray)
    contrast = np.std(gray)
    saturation = np.mean(hsv[:, :, 1])
    
    print(f"Image Analysis - Brightness: {brightness:.1f}, Contrast: {contrast:.1f}, Saturation: {saturation:.1f}")
    
    if brightness < 80:
        return 'lowlight'
    
    if contrast < 40 and brightness > 120:
        return 'fog'
    
    if brightness > 180 and saturation < 50:
        return 'snow'
    
    if contrast < 50 and np.mean(hsv[:, :, 0]) > 90:
        return 'rain'
    
    if saturation < 60 and np.mean(hsv[:, :, 0]) < 40:
        return 'sandstorm'
    
    return 'normal'

def enhance_image(image, weather_type='auto'):
    """Main enhancement function"""
    
    if weather_type == 'auto':
        weather_type = detect_weather_condition(image)
        print(f"Detected weather condition: {weather_type.upper()}")
    else:
        print(f"Using manual weather type: {weather_type.upper()}")
    
    weather_type = weather_type.lower()
    
    if "fog" in weather_type or "haze" in weather_type:
        return remove_fog(image), weather_type
    elif "sand" in weather_type or "dust" in weather_type:
        return remove_dust_sandstorm(image), weather_type
    elif "rain" in weather_type:
        return remove_rain(image), weather_type
    elif "snow" in weather_type:
        return remove_snow(image), weather_type
    elif "light" in weather_type or "low" in weather_type or "dark" in weather_type:
        return enhance_lowlight(image), weather_type
    else:
        print("No enhancement needed - image is clear")
        return image, weather_type

# ============================================================
# OBJECT DETECTION
# ============================================================

def detect_objects(image, confidence_threshold=0.25):
    """Detect objects using YOLOv8"""
    print(f"\nRunning object detection (confidence >= {confidence_threshold})...")
    
    results = model(image, conf=confidence_threshold, verbose=False)[0]
    
    # Get detections
    boxes = results.boxes
    detections = []
    
    for box in boxes:
        cls = int(box.cls[0])
        conf = float(box.conf[0])
        class_name = results.names[cls]
        
        detections.append({
            'class': class_name,
            'confidence': conf * 100
        })
    
    # Draw bounding boxes
    detected_image = results.plot()
    
    return detected_image, detections

# ============================================================
# MAIN FUNCTION
# ============================================================

def process_image(input_path, weather_type='auto', confidence=0.25):
    """Process image: enhance + detect objects"""
    
    print("=" * 60)
    print("WEATHER-ROBUST OBJECT DETECTION")
    print("=" * 60)
    
    # Read image
    print(f"\nReading image: {input_path}")
    image = cv2.imread(input_path)
    
    if image is None:
        print(f"Error: Could not read image from {input_path}")
        return False
    
    print(f"Image size: {image.shape[1]}x{image.shape[0]}")
    
    # Enhance image
    print("\n" + "=" * 60)
    print("STEP 1: IMAGE ENHANCEMENT")
    print("=" * 60)
    enhanced, detected_weather = enhance_image(image, weather_type)
    
    # Save enhanced image
    input_file = Path(input_path)
    enhanced_path = f"{input_file.stem}_enhanced.jpg"
    cv2.imwrite(enhanced_path, enhanced)
    print(f"✅ Enhanced image saved: {enhanced_path}")
    
    # Detect objects on ORIGINAL image
    print("\n" + "=" * 60)
    print("STEP 2: OBJECT DETECTION ON ORIGINAL IMAGE")
    print("=" * 60)
    detected_original, detections_original = detect_objects(image, confidence)
    
    # Save detected original image
    detected_original_path = f"{input_file.stem}_detected_original.jpg"
    cv2.imwrite(detected_original_path, detected_original)
    
    # Print results for original
    print(f"\n{'='*60}")
    print("DETECTION RESULTS (ORIGINAL IMAGE)")
    print(f"{'='*60}")
    print(f"Total objects found: {len(detections_original)}")
    
    if detections_original:
        print("\nDetected objects in original:")
        class_counts_orig = {}
        for det in detections_original:
            cls = det['class']
            if cls not in class_counts_orig:
                class_counts_orig[cls] = []
            class_counts_orig[cls].append(det['confidence'])
        
        for cls, confs in sorted(class_counts_orig.items()):
            avg_conf = sum(confs) / len(confs)
            print(f"  • {cls}: {len(confs)} found (avg confidence: {avg_conf:.1f}%)")
    else:
        print("\nNo objects detected in original image.")
    
    print(f"\n✅ Detected original saved: {detected_original_path}")
    
    # Detect objects on ENHANCED image
    print("\n" + "=" * 60)
    print("STEP 3: OBJECT DETECTION ON ENHANCED IMAGE")
    print("=" * 60)
    detected_enhanced, detections_enhanced = detect_objects(enhanced, confidence)
    
    # Save detected enhanced image
    detected_enhanced_path = f"{input_file.stem}_detected_enhanced.jpg"
    cv2.imwrite(detected_enhanced_path, detected_enhanced)
    
    # Print results for enhanced
    print(f"\n{'='*60}")
    print("DETECTION RESULTS (ENHANCED IMAGE)")
    print(f"{'='*60}")
    print(f"Total objects found: {len(detections_enhanced)}")
    
    if detections_enhanced:
        print("\nDetected objects in enhanced:")
        class_counts_enh = {}
        for det in detections_enhanced:
            cls = det['class']
            if cls not in class_counts_enh:
                class_counts_enh[cls] = []
            class_counts_enh[cls].append(det['confidence'])
        
        for cls, confs in sorted(class_counts_enh.items()):
            avg_conf = sum(confs) / len(confs)
            print(f"  • {cls}: {len(confs)} found (avg confidence: {avg_conf:.1f}%)")
            for i, conf in enumerate(confs, 1):
                print(f"    - {cls} #{i}: {conf:.1f}%")
    else:
        print("\nNo objects detected in enhanced image.")
    
    print(f"\n✅ Detected enhanced saved: {detected_enhanced_path}")
    
    # Comparison
    print(f"\n{'='*60}")
    print("COMPARISON")
    print(f"{'='*60}")
    print(f"Original image: {len(detections_original)} objects detected")
    print(f"Enhanced image: {len(detections_enhanced)} objects detected")
    improvement = len(detections_enhanced) - len(detections_original)
    if improvement > 0:
        print(f"✨ Enhancement improved detection by {improvement} objects!")
    elif improvement < 0:
        print(f"⚠️ Original detected {abs(improvement)} more objects")
    else:
        print("Same number of objects detected in both")
    print(f"\n{'='*60}")
    print("✨ PROCESSING COMPLETE!")
    print(f"{'='*60}")
    
    # Display all images
    print("\nDisplaying images...")
    display_results(image, detected_original, enhanced, detected_enhanced)
    
    return True

def display_results(original, detected_original, enhanced, detected_enhanced):
    """Display all 4 images: original, detected original, enhanced, detected enhanced"""
    
    # Convert BGR to RGB for matplotlib
    original_rgb = cv2.cvtColor(original, cv2.COLOR_BGR2RGB)
    detected_original_rgb = cv2.cvtColor(detected_original, cv2.COLOR_BGR2RGB)
    enhanced_rgb = cv2.cvtColor(enhanced, cv2.COLOR_BGR2RGB)
    detected_enhanced_rgb = cv2.cvtColor(detected_enhanced, cv2.COLOR_BGR2RGB)
    
    # Create figure with 2x2 subplots
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    # Original image
    axes[0, 0].imshow(original_rgb)
    axes[0, 0].set_title('1. Original Image\n(Before Enhancement)', fontsize=12, fontweight='bold')
    axes[0, 0].axis('off')
    
    # Detection on original
    axes[0, 1].imshow(detected_original_rgb)
    axes[0, 1].set_title('2. Detection on Original\n(Before Enhancement)', fontsize=12, fontweight='bold')
    axes[0, 1].axis('off')
    
    # Enhanced image
    axes[1, 0].imshow(enhanced_rgb)
    axes[1, 0].set_title('3. Enhanced Image\n(After Weather Removal)', fontsize=12, fontweight='bold')
    axes[1, 0].axis('off')
    
    # Detection on enhanced
    axes[1, 1].imshow(detected_enhanced_rgb)
    axes[1, 1].set_title('4. Detection on Enhanced\n(After Weather Removal)', fontsize=12, fontweight='bold')
    axes[1, 1].axis('off')
    
    plt.tight_layout()
    plt.show()
    
    print("✅ All 4 images displayed successfully!")

# ============================================================
# CLI INTERFACE
# ============================================================

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("\nUsage:")
        print("  python enhance_and_detect.py <input_image> [weather_type] [confidence]")
        print("\nWeather types:")
        print("  auto       - Auto-detect (default)")
        print("  fog        - Fog/Haze removal")
        print("  rain       - Rain removal")
        print("  snow       - Snow enhancement")
        print("  sandstorm  - Dust/Sandstorm removal")
        print("  lowlight   - Low-light/Dark enhancement")
        print("\nConfidence: 0.0 to 1.0 (default: 0.25)")
        print("\nExamples:")
        print("  python enhance_and_detect.py foggy.jpg")
        print("  python enhance_and_detect.py dark.jpg lowlight")
        print("  python enhance_and_detect.py rainy.jpg auto 0.3")
        print("  python enhance_and_detect.py image.jpg fog 0.2")
        sys.exit(1)
    
    input_image = sys.argv[1]
    weather = sys.argv[2] if len(sys.argv) > 2 else 'auto'
    
    # Check if third argument is confidence
    confidence = 0.25
    if len(sys.argv) > 3:
        try:
            confidence = float(sys.argv[3])
        except ValueError:
            print(f"Warning: Invalid confidence value '{sys.argv[3]}', using default 0.25")
    
    success = process_image(input_image, weather, confidence)
    
    if not success:
        sys.exit(1)
