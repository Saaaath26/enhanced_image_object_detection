import cv2
import numpy as np
from pathlib import Path
import sys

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
    # Median blur to remove rain streaks
    median = cv2.medianBlur(image, 5)
    # Bilateral filter to preserve edges
    bilateral = cv2.bilateralFilter(median, 9, 75, 75)
    return bilateral

def remove_dust_sandstorm(image):
    """Enhanced dust/sandstorm removal"""
    print("Removing dust/sandstorm...")
    # Convert to LAB color space
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    
    # Apply CLAHE to L channel
    clahe = cv2.createCLAHE(clipLimit=4.0, tileGridSize=(8, 8))
    cl = clahe.apply(l)
    
    # Merge back
    merged = cv2.merge((cl, a, b))
    enhanced = cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)
    
    # Sharpen the image
    kernel = np.array([[0, -1, 0], 
                       [-1, 5, -1], 
                       [0, -1, 0]])
    sharpened = cv2.filter2D(enhanced, -1, kernel)
    
    return sharpened

def remove_snow(image):
    """Snow enhancement with histogram equalization"""
    print("Enhancing snowy image...")
    # Convert to HSV
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    
    # Equalize the V channel
    v = cv2.equalizeHist(v)
    
    # Merge back
    merged = cv2.merge((h, s, v))
    enhanced = cv2.cvtColor(merged, cv2.COLOR_HSV2BGR)
    
    return enhanced

def enhance_lowlight(image):
    """Advanced low-light enhancement"""
    print("Enhancing low-light image...")
    
    # Gamma correction for brightness
    gamma = 1.8
    table = np.array([(i / 255.0) ** (1 / gamma) * 255 for i in range(256)]).astype("uint8")
    bright = cv2.LUT(image, table)
    
    # Convert to LAB
    lab = cv2.cvtColor(bright, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    
    # Apply CLAHE
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    cl = clahe.apply(l)
    
    # Merge back
    merged = cv2.merge((cl, a, b))
    enhanced = cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)
    
    # Additional sharpening
    kernel = np.array([[-1, -1, -1], 
                       [-1, 9, -1], 
                       [-1, -1, -1]])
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
    
    print(f"Image Analysis - Brightness: {brightness:.1f}, Contrast: {contrast:.1f}, Saturation: {saturation:.1f}")
    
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
# MAIN FUNCTION
# ============================================================

def process_image(input_path, output_path=None, weather_type='auto'):
    """Process a single image"""
    
    # Read image
    print(f"\nReading image: {input_path}")
    image = cv2.imread(input_path)
    
    if image is None:
        print(f"Error: Could not read image from {input_path}")
        return False
    
    print(f"Image size: {image.shape[1]}x{image.shape[0]}")
    
    # Enhance image
    enhanced, detected_weather = enhance_image(image, weather_type)
    
    # Generate output path if not provided
    if output_path is None:
        input_file = Path(input_path)
        output_path = f"{input_file.stem}_enhanced_{detected_weather}{input_file.suffix}"
    
    # Save enhanced image
    cv2.imwrite(output_path, enhanced)
    print(f"\n✅ Enhanced image saved to: {output_path}")
    
    return True

# ============================================================
# CLI INTERFACE
# ============================================================

if __name__ == "__main__":
    print("=" * 60)
    print("WEATHER-ROBUST IMAGE ENHANCER")
    print("=" * 60)
    
    if len(sys.argv) < 2:
        print("\nUsage:")
        print("  python image_enhancer.py <input_image> [output_image] [weather_type]")
        print("\nWeather types:")
        print("  auto       - Auto-detect (default)")
        print("  fog        - Fog/Haze removal")
        print("  rain       - Rain removal")
        print("  snow       - Snow enhancement")
        print("  sandstorm  - Dust/Sandstorm removal")
        print("  lowlight   - Low-light/Dark enhancement")
        print("\nExamples:")
        print("  python image_enhancer.py foggy.jpg")
        print("  python image_enhancer.py dark.jpg clear.jpg lowlight")
        print("  python image_enhancer.py rainy.jpg output.jpg rain")
        sys.exit(1)
    
    input_image = sys.argv[1]
    output_image = sys.argv[2] if len(sys.argv) > 2 else None
    weather = sys.argv[3] if len(sys.argv) > 3 else 'auto'
    
    # If output_image looks like a weather type, swap them
    if output_image in ['auto', 'fog', 'rain', 'snow', 'sandstorm', 'lowlight', 'dust']:
        weather = output_image
        output_image = None
    
    success = process_image(input_image, output_image, weather)
    
    if success:
        print("\n✨ Enhancement complete!")
    else:
        print("\n❌ Enhancement failed!")
        sys.exit(1)
