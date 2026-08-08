from flask import Flask, request, jsonify, send_from_directory
import cv2
import numpy as np
import os

app = Flask(__name__)
UPLOAD_FOLDER = 'uploads'
RESULT_FOLDER = 'results'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULT_FOLDER, exist_ok=True)

def analyze_road(filepath, filename):
    img = cv2.imread(filepath)
    if img is None: return "Error", 0, 0, filename
    h, w = img.shape[:2]
    output_img = img.copy()

    # --- 1. PRE-PROCESSING (Texture Suppression) ---
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    denoised = cv2.bilateralFilter(gray, 9, 75, 75)
    
    # --- 2. ADVANCED MASKING (Paint & Sky) ---
    hls = cv2.cvtColor(img, cv2.COLOR_BGR2HLS)
    white_mask = cv2.inRange(hls, np.array([0, 195, 0]), np.array([255, 255, 255]))
    yellow_mask = cv2.inRange(hls, np.array([10, 100, 100]), np.array([40, 255, 255]))
    paint_mask = cv2.dilate(cv2.bitwise_or(white_mask, yellow_mask), np.ones((5,5), np.uint8))

    # --- 3. DUAL-DETECTION (Holes + Cracks) ---
    blackhat = cv2.morphologyEx(denoised, cv2.MORPH_BLACKHAT, np.ones((15,15), np.uint8))
    _, crack_map = cv2.threshold(blackhat, 15, 255, cv2.THRESH_BINARY)
    
    hole_map = cv2.adaptiveThreshold(denoised, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                     cv2.THRESH_BINARY_INV, 25, 10)
    
    combined = cv2.bitwise_or(crack_map, hole_map)

    # --- 4. PERSPECTIVE ROI ---
    mask = np.zeros((h, w), dtype=np.uint8)
    roi_pts = np.array([[(0, h), (int(w*0.1), int(h*0.35)), 
                         (int(w*0.9), int(h*0.35)), (w, h)]], dtype=np.int32)
    cv2.fillPoly(mask, roi_pts, 255)
    
    detect_mask = cv2.bitwise_and(combined, mask)
    detect_mask = cv2.bitwise_and(detect_mask, cv2.bitwise_not(paint_mask))
    detect_mask = cv2.morphologyEx(detect_mask, cv2.MORPH_CLOSE, np.ones((7,7), np.uint8))

    # --- 5. INTELLIGENT SCORING ---
    contours, _ = cv2.findContours(detect_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    weighted_damage_px = 0
    hazard_count = 0
    
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area > (h * w * 0.0005): 
            M = cv2.moments(cnt)
            if M["m00"] != 0:
                cy = int(M["m01"] / M["m00"])
                weight = 1.0 + (1.0 - (cy / h)) * 2.0 
                weighted_damage_px += (area * weight)
                hazard_count += 1
                
                solidity = area / cv2.contourArea(cv2.convexHull(cnt)) if area > 0 else 0
                color = (0, 0, 255) if solidity > 0.4 else (0, 165, 255)
                cv2.drawContours(output_img, [cnt], -1, color, 2)

    # --- 6. UPDATED CALCULATION & VERDICT (Your Formula) ---
    road_area = cv2.countNonZero(mask) or 1
    damage_pct = (weighted_damage_px / road_area) * 100
    if damage_pct < 10.0:
        verdict = "GOOD"
        v_col = (0, 255, 0)      # Green
    elif 10.0 <= damage_pct <= 20.0:
        verdict = "FAIR"
        v_col = (0, 165, 255)    # Orange
    else:
        verdict = "POOR"
        v_col = (0, 0, 255)      # Red

    # --- 7. UI OVERLAY ---
    cv2.rectangle(output_img, (0, 0), (450, 140), (25, 25, 25), -1)
    cv2.putText(output_img, f"STATUS: {verdict}", (20, 50), 2, 1, v_col, 2)
    cv2.putText(output_img, f"Surface Damage: {damage_pct:.2f}%", (20, 90), 1, 1.2, (255,255,255), 1)
    cv2.putText(output_img, f"Hazards Identified: {hazard_count}", (20, 125), 1, 1.2, (255,255,255), 1)

    res_f = f"v_final_{filename}"
    cv2.imwrite(os.path.join(RESULT_FOLDER, res_f), output_img)
    return verdict, damage_pct, hazard_count, res_f

@app.route('/upload', methods=['POST'])
def upload():
    file = request.files['file']
    path = os.path.join(UPLOAD_FOLDER, file.filename)
    file.save(path)
    v, p, h, rf = analyze_road(path, file.filename)
    return jsonify({"verdict": v, "percentage": f"{p:.2f}%", "hazards": h, "image_url": f"/results/{rf}"})

@app.route('/results/<f>')
def get_res(f): return send_from_directory(RESULT_FOLDER, f)

@app.route('/')
def index(): return send_from_directory('.', 'index.html')

if __name__ == '__main__':
    app.run(debug=True, port=5001)