# ==========================================
# LIVE BATTERY MEASUREMENT & CLASSIFICATION
# ==========================================

import os
import pickle
import sqlite3
from datetime import datetime
import cv2 as cv
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

# ==========================================
# 1. SETUP, CALIBRATION & MODEL LOADING
# ==========================================
SQUARE_SIZE_MM = 25.0        # Physical size of 1 chessboard square in mm
CHECKERBOARD_INNER = (6, 9)  # Inner corners pattern (or 9, 6)
CAMERA_INDEX = 1             # USB camera index
PREDICT_INTERVAL = 15        # Run classification every N frames to keep FPS smooth
MAX_BATTERIES_PER_FRAME = 5  # Safety cap to prevent CPU spikes

# File paths
CALIB_PATH = r"C:\Users\sjteb\camera_calib.npz"
PROJECT_FOLDER = r"C:\Users\sjteb\CV_Project_Images"
MODEL_PATH = os.path.join(PROJECT_FOLDER, "battery_model.keras")
ENCODER_PATH = os.path.join(PROJECT_FOLDER, "battery_encoders.pkl")
DATABASE_PATH = os.path.join(PROJECT_FOLDER, "battery_database.db")

for required_file in [CALIB_PATH, MODEL_PATH, ENCODER_PATH]:
    if not os.path.exists(required_file):
        raise FileNotFoundError(f"Missing required file: '{required_file}'")

# Load camera calibration parameters
calib_data = np.load(CALIB_PATH)
mtx = calib_data["mtx"]
dist = calib_data["dist"]

# Load trained MobileNetV2 model and label encoders
print("Loading trained MobileNetV2 model and encoders...")
model = tf.keras.models.load_model(MODEL_PATH)
with open(ENCODER_PATH, "rb") as f:
    brand_encoder, chem_encoder, size_encoder = pickle.load(f)
print("Model loaded successfully!")

# Connect to SQLite database
conn = sqlite3.connect(DATABASE_PATH)
conn.execute("""
CREATE TABLE IF NOT EXISTS batteries (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    image_name TEXT,
    brand TEXT,
    chemistry TEXT,
    battery_size TEXT,
    brand_confidence REAL,
    chemistry_confidence REAL,
    size_confidence REAL,
    prediction_date TIMESTAMP DEFAULT CURRENT_TIMESTAMP
)
""")
conn.commit()

# ==========================================
# 2. INITIALIZE USB CAMERA & UNDISTORT MAP
# ==========================================
cap = cv.VideoCapture(CAMERA_INDEX, cv.CAP_DSHOW)
cap.set(cv.CAP_PROP_FRAME_WIDTH, 1920)
cap.set(cv.CAP_PROP_FRAME_HEIGHT, 1080)

if not cap.isOpened():
    raise RuntimeError(f"Could not open USB camera at index {CAMERA_INDEX}")

ret, frame = cap.read()
if not ret:
    raise RuntimeError("Could not grab initial frame from USB camera.")

h, w = frame.shape[:2]
newcameramtx, roi = cv.getOptimalNewCameraMatrix(mtx, dist, (w, h), 1, (w, h))
mapx, mapy = cv.initUndistortRectifyMap(mtx, dist, None, newcameramtx, (w, h), cv.CV_32FC1)

# Fast batched inference helper
def classify_battery_batch(crops_bgr):
    preprocessed = []
    for crop in crops_bgr:
        crop_rgb = cv.cvtColor(crop, cv.COLOR_BGR2RGB)
        crop_resized = cv.resize(crop_rgb, (224, 224))
        preprocessed.append(preprocess_input(crop_resized.astype(np.float32)))

    batch_tensor = tf.convert_to_tensor(np.array(preprocessed), dtype=tf.float32)
    predictions = model(batch_tensor, training=False)

    if isinstance(predictions, dict):
        brand_batch = predictions["brand_output"].numpy()
        chem_batch = predictions["chemistry_output"].numpy()
        size_batch = predictions["size_output"].numpy()
    else:
        brand_batch = predictions[0].numpy()
        chem_batch = predictions[1].numpy()
        size_batch = predictions[2].numpy()

    results = []
    for i in range(len(crops_bgr)):
        b_idx = int(np.argmax(brand_batch[i]))
        c_idx = int(np.argmax(chem_batch[i]))
        s_idx = int(np.argmax(size_batch[i]))
        results.append({
            "brand": brand_encoder.inverse_transform([b_idx])[0],
            "chemistry": chem_encoder.inverse_transform([c_idx])[0],
            "size": size_encoder.inverse_transform([s_idx])[0],
            "brand_conf": float(brand_batch[i][b_idx]),
            "chem_conf": float(chem_batch[i][c_idx]),
            "size_conf": float(size_batch[i][s_idx]),
        })
    return results

print("\nStarting Live Battery Measurement & Classification...")
print("Controls: 's' = Save to DB | 'm' = Toggle Detection Mask | 'q' or 'Esc' = Exit\n")

frame_count = 0
cached_predictions = []
save_banner_timer = 0
show_mask = False

# ==========================================
# 3. LIVE MEASUREMENT & CLASSIFICATION LOOP
# ==========================================
while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to capture stream frame.")
        break

    frame_count += 1

    # Undistort frame and keep an unmarked copy for clean cropping
    undistorted = cv.remap(frame, mapx, mapy, cv.INTER_LINEAR)
    clean_frame = undistorted.copy()
    gray = cv.cvtColor(undistorted, cv.COLOR_BGR2GRAY)

    # Downscale to locate chessboard rapidly
    scale = 640.0 / max(h, w)
    small_gray = cv.resize(gray, (0, 0), fx=scale, fy=scale)

    ret_cb, corners = cv.findChessboardCorners(small_gray, CHECKERBOARD_INNER, cv.CALIB_CB_FAST_CHECK)
    if not ret_cb:
        ret_cb, corners = cv.findChessboardCorners(
            small_gray, (CHECKERBOARD_INNER[1], CHECKERBOARD_INNER[0]), cv.CALIB_CB_FAST_CHECK
        )

    active_detections = []

    if ret_cb:
        corners = corners / scale
        criteria = (cv.TERM_CRITERIA_EPS + cv.TERM_CRITERIA_MAX_ITER, 30, 0.001)
        corners_sub = cv.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)

        # Compute millimeter-to-pixel scale factor
        pts = corners_sub.reshape(-1, 2)
        dist_px = np.mean(np.linalg.norm(pts[:-1] - pts[1:], axis=1))
        mm_per_pixel = SQUARE_SIZE_MM / dist_px

        cv.drawChessboardCorners(undistorted, CHECKERBOARD_INNER, corners_sub, ret_cb)

        # Local adaptive segmentation + Canny edge fusion (detects silver/metallic batteries on white surfaces)
        blur = cv.GaussianBlur(gray, (5, 5), 0)
        adaptive = cv.adaptiveThreshold(
            blur, 255, cv.ADAPTIVE_THRESH_GAUSSIAN_C, cv.THRESH_BINARY_INV, 51, 7
        )
        edges = cv.Canny(blur, 40, 120)
        combined_mask = cv.bitwise_or(adaptive, edges)

        # Close metallic glare gaps into a solid battery silhouette
        kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (9, 9))
        thresh = cv.morphologyEx(combined_mask, cv.MORPH_CLOSE, kernel, iterations=2)

        contours, _ = cv.findContours(thresh, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)

        # Expand exclusion box by 1.5 squares so outer chessboard tiles are ignored
        cb_margin = dist_px * 1.5
        cb_x_min, cb_y_min = np.min(pts, axis=0) - cb_margin
        cb_x_max, cb_y_max = np.max(pts, axis=0) + cb_margin

        valid_batteries = []
        for cnt in contours:
            if cv.contourArea(cnt) < 2000:
                continue

            x, y, bw, bh = cv.boundingRect(cnt)
            if y <= 5:  # Ignore top undistortion border artifact
                continue

            rect = cv.minAreaRect(cnt)
            (cx, cy), (w_px, h_px), angle = rect

            # Skip anything inside the full chessboard area
            if cb_x_min <= cx <= cb_x_max and cb_y_min <= cy <= cb_y_max:
                continue

            # Compute physical dimensions in mm
            dim1_mm = w_px * mm_per_pixel
            dim2_mm = h_px * mm_per_pixel
            length_mm = max(dim1_mm, dim2_mm)
            width_mm = min(dim1_mm, dim2_mm)

            # Filter for cylindrical battery proportions (AA, AAA, C, D, etc.)
            aspect_ratio = length_mm / max(width_mm, 0.1)
            if not (35.0 <= length_mm <= 70.0 and 8.0 <= width_mm <= 25.0 and aspect_ratio >= 2.0):
                continue

            valid_batteries.append((cnt, rect, cx, cy, length_mm, width_mm))
            if len(valid_batteries) >= MAX_BATTERIES_PER_FRAME:
                break

        run_inference_now = (frame_count % PREDICT_INTERVAL == 1) and len(valid_batteries) > 0
        batch_preds = []

        if run_inference_now:
            crops = []
            for cnt, _, _, _, _, _ in valid_batteries:
                x, y, bw, bh = cv.boundingRect(cnt)
                pad = 25
                x1, y1 = max(0, x - pad), max(0, y - pad)
                x2, y2 = min(w, x + bw + pad), min(h, y + bh + pad)
                crops.append(clean_frame[y1:y2, x1:x2])
            batch_preds = classify_battery_batch(crops)
            cached_predictions = [
                (valid_batteries[i][2], valid_batteries[i][3], batch_preds[i])
                for i in range(len(valid_batteries))
            ]

        for i, (cnt, rect, cx, cy, length_mm, width_mm) in enumerate(valid_batteries):
            pred = None
            if run_inference_now:
                pred = batch_preds[i]
            else:
                best_dist = 100.0
                for prev_cx, prev_cy, prev_pred in cached_predictions:
                    d = np.hypot(cx - prev_cx, cy - prev_cy)
                    if d < best_dist:
                        best_dist = d
                        pred = prev_pred

            box = np.intp(cv.boxPoints(rect))
            cv.drawContours(undistorted, [box], 0, (0, 255, 0), 2)

            text_x = max(10, int(cx - 110))
            text_y = max(60, int(cy))

            cv.putText(
                undistorted,
                f"{length_mm:.1f}mm x {width_mm:.1f}mm",
                (text_x, text_y),
                cv.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 0, 255),
                2,
            )

            if pred is not None:
                label_line = f"{pred['brand']} | {pred['chemistry']} | {pred['size']} ({pred['brand_conf']:.0%})"
                cv.putText(
                    undistorted,
                    label_line,
                    (text_x, text_y - 28),
                    cv.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 255),
                    2,
                )
                active_detections.append((length_mm, width_mm, pred))

        cv.putText(
            undistorted,
            f"Scale: {mm_per_pixel:.4f} mm/px | Batteries: {len(valid_batteries)} | 's' Save | 'm' Mask",
            (20, 40),
            cv.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 0),
            2,
        )

        if show_mask:
            cv.imshow("Detection Mask (Press 'm' to hide)", thresh)
    else:
        cached_predictions = []
        cv.putText(
            undistorted,
            "CHESSBOARD NOT DETECTED - Place paper target in view",
            (20, 40),
            cv.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 0, 255),
            2,
        )

    if save_banner_timer > 0:
        cv.putText(
            undistorted,
            "SAVED TO DATABASE!",
            (20, 80),
            cv.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2,
        )
        save_banner_timer -= 1

    cv.imshow("Live Battery Measurement & Recognition", undistorted)

    key = cv.waitKey(1) & 0xFF
    if key == ord('m'):
        show_mask = not show_mask
        if not show_mask:
            cv.destroyWindow("Detection Mask (Press 'm' to hide)")

    elif key == ord('s') and active_detections:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        for idx, (length_mm, width_mm, pred) in enumerate(active_detections, 1):
            capture_tag = f"live_{timestamp}_{idx}.jpg"
            conn.execute(
                """
                INSERT INTO batteries
                (image_name, brand, chemistry, battery_size,
                 brand_confidence, chemistry_confidence, size_confidence)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    capture_tag,
                    pred["brand"],
                    pred["chemistry"],
                    pred["size"],
                    pred["brand_conf"],
                    pred["chem_conf"],
                    pred["size_conf"],
                ),
            )
            print(
                f"[LOGGED] {pred['brand']} | {pred['chemistry']} | {pred['size']} "
                f"({length_mm:.1f}mm x {width_mm:.1f}mm) -> Conf: {pred['brand_conf']:.1%}"
            )
        conn.commit()
        save_banner_timer = 25

    elif key == 27 or key == ord('q'):
        break

cap.release()
conn.close()
cv.destroyAllWindows()
