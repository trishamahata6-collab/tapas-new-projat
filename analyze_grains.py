import cv2
import numpy as np
import os

def analyze_grains(image_path, output_path):
    # Load image
    img = cv2.imread(image_path)
    if img is None:
        print(f"Error: Could not load image from {image_path}")
        return

    # Convert to HSV for color detection
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    # Convert to grayscale for contour detection
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Thresholding to find grains (they are darker than the background in some parts, but mostly distinct)
    # The background is a white woven mat. Binary thresholding might work.
    # Adaptive thresholding is usually better for uneven lighting.
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    thresh = cv2.adaptiveThreshold(blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 21, 10)

    # Clean up the threshold image
    kernel = np.ones((3, 3), np.uint8)
    opening = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=2)
    sure_bg = cv2.dilate(opening, kernel, iterations=3)

    # Find contours
    contours, _ = cv2.findContours(opening, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    grain_data = []
    total_count = 0
    annotated_img = img.copy()

    # Color ranges in HSV
    # Yellow/Orange: H [10, 30], S [100, 255], V [100, 255]
    # Green: H [35, 85]
    # Orange: H [0, 20]
    
    for i, cnt in enumerate(contours):
        # Filter small noise
        if cv2.contourArea(cnt) < 100:
            continue

        total_count += 1
        
        # Get center
        M = cv2.moments(cnt)
        if M["m00"] != 0:
            cX = int(M["m10"] / M["m00"])
            cY = int(M["m01"] / M["m00"])
        else:
            continue

        # Detect color at the center
        color_hsv = hsv[cY, cX]
        h = color_hsv[0]
        
        # Basic color logic
        if 10 <= h <= 30:
            color_name = "Yellow/Orange"
        elif 0 <= h < 10 or 170 <= h <= 180:
            color_name = "Orange/Red"
        elif 35 <= h <= 85:
            color_name = "Green"
        else:
            color_name = "Other"

        grain_data.append(color_name)

        # Draw circle and number
        cv2.circle(annotated_img, (cX, cY), 20, (0, 0, 255), 3) # Red circle
        cv2.putText(annotated_img, str(total_count), (cX - 10, cY + 5), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

    # Save annotated image
    cv2.imwrite(output_path, annotated_img)

    # Summary
    summary = {}
    for color in grain_data:
        summary[color] = summary.get(color, 0) + 1

    print(f"Total Grains: {total_count}")
    for color, count in summary.items():
        percentage = (count / total_count) * 100
        print(f"{color}: {count} ({percentage:.2f}%)")
    
    # NEW: Automatically update index.html with these stats
    update_html_report(total_count, summary)

def update_html_report(total, summary):
    html_file = 'index.html'
    if not os.path.exists(html_file):
        return
        
    with open(html_file, 'r') as f:
        content = f.read()
    
    # Update Stats in HTML
    import re
    
    # Update Total
    content = re.sub(r'<div class="stat-box total">.*?<span class="value">.*?</span>', 
                     f'<div class="stat-box total"><span class="label">Total Grains</span><span class="value">{total}</span>', 
                     content, flags=re.DOTALL)
    
    # Update Orange/Red (Primary)
    orange_count = summary.get("Orange/Red", 0)
    orange_pct = (orange_count / total * 100) if total > 0 else 0
    content = re.sub(r'<div class="stat-box primary">.*?<span class="value">.*?</span>.*?<span class="sub">.*?</span>', 
                     f'<div class="stat-box primary"><span class="label">Orange/Red</span><span class="value">{orange_count}</span><span class="sub">{orange_pct:.1f}%</span>', 
                     content, flags=re.DOTALL)
    
    # Update Yellow (Secondary)
    yellow_count = summary.get("Yellow/Orange", 0)
    yellow_pct = (yellow_count / total * 100) if total > 0 else 0
    content = re.sub(r'<div class="stat-box secondary">.*?<span class="value">.*?</span>.*?<span class="sub">.*?</span>', 
                     f'<div class="stat-box secondary"><span class="label">Yellow/Orange</span><span class="value">{yellow_count}</span><span class="sub">{yellow_pct:.1f}%</span>', 
                     content, flags=re.DOTALL)

    with open(html_file, 'w') as f:
        f.write(content)
    print("Dashboard report updated successfully!")

if __name__ == "__main__":
    analyze_grains('lentils.jpg', 'annotated_lentils.jpg')
