from flask import Flask, request, jsonify, send_from_directory
import cv2
import numpy as np
import os

app = Flask(__name__)

def process_image(image_path):
    img = cv2.imread(image_path)
    if img is None:
        return None

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    thresh = cv2.adaptiveThreshold(blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 21, 10)

    kernel = np.ones((3, 3), np.uint8)
    opening = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=2)
    contours, _ = cv2.findContours(opening, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    total_count = 0
    orange_count = 0
    yellow_count = 0
    annotated_img = img.copy()

    for i, cnt in enumerate(contours):
        if cv2.contourArea(cnt) < 100:
            continue

        total_count += 1
        M = cv2.moments(cnt)
        if M["m00"] != 0:
            cX = int(M["m10"] / M["m00"])
            cY = int(M["m01"] / M["m00"])
        else:
            continue

        color_hsv = hsv[cY, cX]
        h = color_hsv[0]
        
        if 10 <= h <= 30:
            yellow_count += 1
        elif 0 <= h < 10 or 170 <= h <= 180:
            orange_count += 1
        else:
            # Fallback
            orange_count += 1

        cv2.circle(annotated_img, (cX, cY), 20, (0, 0, 255), 3)
        cv2.putText(annotated_img, str(total_count), (cX - 10, cY + 5), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

    cv2.imwrite('annotated_lentils.jpg', annotated_img)
    
    orange_pct = round((orange_count / total_count * 100), 1) if total_count > 0 else 0
    yellow_pct = round((yellow_count / total_count * 100), 1) if total_count > 0 else 0

    return {
        "total": total_count,
        "orange": orange_count,
        "orange_pct": orange_pct,
        "yellow": yellow_count,
        "yellow_pct": yellow_pct
    }

@app.route('/')
def index():
    return send_from_directory('.', 'index.html')

@app.route('/<path:path>')
def static_files(path):
    return send_from_directory('.', path)

@app.route('/analyze', methods=['POST'])
def analyze():
    if 'image' not in request.files:
        return jsonify({"error": "No image provided"}), 400
    
    file = request.files['image']
    file_path = 'lentils.jpg'
    file.save(file_path)
    
    results = process_image(file_path)
    if results:
        return jsonify(results)
    else:
        return jsonify({"error": "Failed to process image"}), 500

if __name__ == '__main__':
    print("Grain Analyzer Server starting at http://127.0.0.1:5000")
    app.run(port=5000, debug=False)
