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
PREDICT_INTERVAL = 10        # Run Keras prediction every N frames to keep FPS smooth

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

# Connect to SQLite database (uses your existing table schema)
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

# Helper function to classify a cropped battery ROI
def classify_battery_crop(crop_bgr):
    crop_rgb = cv.cvtColor(crop_bgr, cv.COLOR_BGR2RGB)
    crop_resized = cv.resize(crop_rgb, (224, 224))
    img_batch = np.expand_dims(preprocess_input(crop_resized.astype(np.float32)), axis=0)

    predictions = model.predict(img_batch, verbose=0)
    if isinstance(predictions, dict):
        brand_probs = predictions["brand_output"][0]
        chem_probs = predictions["chemistry_output"][0]
        size_probs = predictions["size_output"][0]
    else:
        brand_probs, chem_probs, size_probs = predictions[0][0], predictions[1][0], predictions[2][0]

    brand_idx = int(np.argmax(brand_probs))
    chem_idx = int(np.argmax(chem_probs))
    size_idx = int(np.argmax(size_probs))

    return {
        "brand": brand_encoder.inverse_transform([brand_idx])[0],
        "chemistry": chem_encoder.inverse_transform([chem_idx])[0],
        "size": size_encoder.inverse_transform([size_idx])[0],
        "brand_conf": float(brand_probs[brand_idx]),
        "chem_conf": float(chem_probs[chem_idx]),
        "size_conf": float(size_probs[size_idx]),
    }

print("\nStarting Live Battery Measurement & Classification...")
print("Controls: Press 's' to save detected battery to database | Press 'q' or 'Esc' to exit.\n")

frame_count = 0
cached_predictions = []   # Stores [(cx, cy, pred_dict), ...] between inference frames
save_banner_timer = 0     # Visual confirmation counter when 's' is pressed

# ==========================================
# 3. LIVE MEASUREMENT & CLASSIFICATION LOOP
# ==========================================
while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to capture stream frame.")
        break

    frame_count += 1

    # Undistort frame and keep an unmarked copy for clean neural network cropping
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
        # Refine chessboard corners to sub-pixel accuracy
        corners = corners / scale
        criteria = (cv.TERM_CRITERIA_EPS + cv.TERM_CRITERIA_MAX_ITER, 30, 0.001)
        corners_sub = cv.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)

        # Compute millimeter-to-pixel scale factor
        pts = corners_sub.reshape(-1, 2)
        dist_px = np.mean(np.linalg.norm(pts[:-1] - pts[1:], axis=1))
        mm_per_pixel = SQUARE_SIZE_MM / dist_px

        # Draw chessboard overlay
        cv.drawChessboardCorners(undistorted, CHECKERBOARD_INNER, corners_sub, ret_cb)

        # Threshold & find battery contours
        blur = cv.GaussianBlur(gray, (7, 7), 0)
        _, thresh = cv.threshold(blur, 0, 255, cv.THRESH_BINARY_INV + cv.THRESH_OTSU)
        contours, _ = cv.findContours(thresh, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)

        cb_x_min, cb_y_min = np.min(pts, axis=0)
        cb_x_max, cb_y_max = np.max(pts, axis=0)

        run_inference_now = (frame_count % PREDICT_INTERVAL == 1)
        new_predictions = []
        battery_count = 0

        for cnt in contours:
            if cv.contourArea(cnt) < 2000:
                continue

            rect = cv.minAreaRect(cnt)
            (cx, cy), (w_px, h_px), angle = rect

            # Ignore contours inside the reference chessboard
            if cb_x_min <= cx <= cb_x_max and cb_y_min <= cy <= cb_y_max:
                continue

            battery_count += 1

            # Physical millimeter dimensions
            dim1_mm = w_px * mm_per_pixel
            dim2_mm = h_px * mm_per_pixel
            length_mm = max(dim1_mm, dim2_mm)
            width_mm = min(dim1_mm, dim2_mm)

            # Classify ROI every PREDICT_INTERVAL frames, otherwise reuse nearest cached result
            pred = None
            if run_inference_now:
                x, y, bw, bh = cv.boundingRect(cnt)
                pad = 20
                x1, y1 = max(0, x - pad), max(0, y - pad)
                x2, y2 = min(w, x + bw + pad), min(h, y + bh + pad)
                crop_bgr = clean_frame[y1:y2, x1:x2]

                if crop_bgr.size > 0:
                    pred = classify_battery_crop(crop_bgr)
                    new_predictions.append((cx, cy, pred))
            else:
                # Match to closest battery from last inference pass
                best_dist = 100.0
                for prev_cx, prev_cy, prev_pred in cached_predictions:
                    d = np.hypot(cx - prev_cx, cy - prev_cy)
                    if d < best_dist:
                        best_dist = d
                        pred = prev_pred

            # Draw rotated bounding box
            box = np.intp(cv.boxPoints(rect))
            cv.drawContours(undistorted, [box], 0, (0, 255, 0), 2)

            # Draw physical size + ML classification labels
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

        if run_inference_now:
            cached_predictions = new_predictions

        # Top status bar
        cv.putText(
            undistorted,
            f"Scale: {mm_per_pixel:.4f} mm/px | Batteries: {battery_count} | Press 's' to Log to DB",
            (20, 40),
            cv.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 0),
            2,
        )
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

    # Show temporary confirmation banner after saving to SQLite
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
    if key == ord('s') and active_detections:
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
