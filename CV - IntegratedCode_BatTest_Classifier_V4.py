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
print("Controls: 's' = Save | 'm' = Mask View | 'd' = Debug All Contours | 'q' or 'Esc' = Exit\n")

frame_count = 0
cached_predictions = []
save_banner_timer = 0
show_mask = False
debug_contours = False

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

    active_pattern = CHECKERBOARD_INNER
    ret_cb, corners = cv.findChessboardCorners(small_gray, active_pattern, cv.CALIB_CB_FAST_CHECK)
    if not ret_cb:
        active_pattern = (CHECKERBOARD_INNER[1], CHECKERBOARD_INNER[0])
        ret_cb, corners = cv.findChessboardCorners(small_gray, active_pattern, cv.CALIB_CB_FAST_CHECK)

    active_detections = []

    if ret_cb:
        corners = corners / scale
        criteria = (cv.TERM_CRITERIA_EPS + cv.TERM_CRITERIA_MAX_ITER, 30, 0.001)
        corners_sub = cv.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)

        # Reshape corners into a 2D grid (rows, cols, 2) so row-wrap jumps are NOT averaged
        pts = corners_sub.reshape(-1, 2)
        grid = pts.reshape(active_pattern[1], active_pattern[0], 2)
        horiz_px = np.linalg.norm(grid[:, 1:, :] - grid[:, :-1, :], axis=2)
        vert_px = np.linalg.norm(grid[1:, :, :] - grid[:-1, :, :], axis=2)
        dist_px = float((np.mean(horiz_px) + np.mean(vert_px)) / 2.0)
        mm_per_pixel = SQUARE_SIZE_MM / dist_px

        cv.drawChessboardCorners(undistorted, active_pattern, corners_sub, ret_cb)

        # Define inner-corner box vs. full outer chessboard boundary
        cb_in_x_min, cb_in_y_min = np.min(pts, axis=0)
        cb_in_x_max, cb_in_y_max = np.max(pts, axis=0)

        cb_margin = dist_px * 1.35
        cb_out_x_min, cb_out_y_min = np.min(pts, axis=0) - cb_margin
        cb_out_x_max, cb_out_y_max = np.max(pts, axis=0) + cb_margin

        # ------------------------------------------
        # A. MEASURE & REDISPLAY OUTER CHESSBOARD SQUARES
        # ------------------------------------------
        x_cb1, y_cb1 = max(0, int(cb_out_x_min)), max(0, int(cb_out_y_min))
        x_cb2, y_cb2 = min(w, int(cb_out_x_max)), min(h, int(cb_out_y_max))
        cb_crop = gray[y_cb1:y_cb2, x_cb1:x_cb2]

        if cb_crop.size > 0:
            _, cb_dark = cv.threshold(cb_crop, 0, 255, cv.THRESH_BINARY_INV + cv.THRESH_OTSU)
            # Slight erosion separates diagonal corners of adjacent black squares
            cb_dark = cv.erode(cb_dark, np.ones((5, 5), np.uint8), iterations=1)
            cb_contours, _ = cv.findContours(cb_dark, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)

            for c_cnt in cb_contours:
                if cv.contourArea(c_cnt) < 500:
                    continue
                c_cnt_shifted = c_cnt + np.array([[[x_cb1, y_cb1]]])
                c_rect = cv.minAreaRect(c_cnt_shifted)
                (scx, scy), (sw_px, sh_px), _ = c_rect

                # Display only the outer ring of chessboard squares (keeps inner grid clean)
                if cb_in_x_min <= scx <= cb_in_x_max and cb_in_y_min <= scy <= cb_in_y_max:
                    continue

                sq_l = max(sw_px, sh_px) * mm_per_pixel
                sq_w = min(sw_px, sh_px) * mm_per_pixel
                if 16.0 <= sq_l <= 34.0 and 16.0 <= sq_w <= 34.0:
                    sq_box = np.intp(cv.boxPoints(c_rect))
                    cv.drawContours(undistorted, [sq_box], 0, (255, 180, 0), 2)
                    cv.putText(
                        undistorted,
                        f"{sq_l:.1f}x{sq_w:.1f}mm",
                        (int(scx - 45), int(scy)),
                        cv.FONT_HERSHEY_SIMPLEX,
                        0.45,
                        (255, 180, 0),
                        1,
                    )

        # ------------------------------------------
        # B. DETECT, MEASURE & CLASSIFY BATTERIES
        # ------------------------------------------
        blur = cv.GaussianBlur(gray, (5, 5), 0)
        adaptive = cv.adaptiveThreshold(
            blur, 255, cv.ADAPTIVE_THRESH_GAUSSIAN_C, cv.THRESH_BINARY_INV, 61, 5
        )
        edges = cv.Canny(blur, 25, 80)
        combined_mask = cv.bitwise_or(adaptive, edges)

        kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (11, 11))
        thresh = cv.morphologyEx(combined_mask, cv.MORPH_CLOSE, kernel, iterations=2)

        contours, _ = cv.findContours(thresh, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)

        valid_batteries = []
        for cnt in contours:
            if cv.contourArea(cnt) < 1200:
                continue

            x, y, bw, bh = cv.boundingRect(cnt)
            if x <= 5 or y <= 5 or (x + bw) >= (w - 5) or (y + bh) >= (h - 5):
                continue

            rect = cv.minAreaRect(cnt)
            (cx, cy), (w_px, h_px), angle = rect

            # Ignore contours inside the full chessboard boundary
            if cb_out_x_min <= cx <= cb_out_x_max and cb_out_y_min <= cy <= cb_out_y_max:
                continue

            dim1_mm = w_px * mm_per_pixel
            dim2_mm = h_px * mm_per_pixel
            length_mm = max(dim1_mm, dim2_mm)
            width_mm = min(dim1_mm, dim2_mm)
            aspect_ratio = length_mm / max(width_mm, 0.1)

            is_battery = (
                35.0 <= length_mm <= 72.0
                and 8.0 <= width_mm <= 32.0
                and aspect_ratio >= 1.5
            )

            if not is_battery:
                if debug_contours:
                    cv.drawContours(undistorted, [cnt], -1, (0, 165, 255), 1)
                    cv.putText(
                        undistorted,
                        f"Ignored: {length_mm:.1f}x{width_mm:.1f}mm",
                        (int(cx - 55), int(cy)),
                        cv.FONT_HERSHEY_SIMPLEX,
                        0.45,
                        (0, 165, 255),
                        1,
                    )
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

            # Exact battery shape outline in magenta + measurement box in green
            cv.drawContours(undistorted, [cnt], -1, (255, 0, 255), 2)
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
            f"Scale: {mm_per_pixel:.4f} mm/px | Batteries: {len(valid_batteries)} | 's' Save | 'm' Mask | 'd' Debug",
            (20, 40),
            cv.FONT_HERSHEY_SIMPLEX,
            0.65,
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

    elif key == ord('d'):
        debug_contours = not debug_contours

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
