from pathlib import Path
import time

import cv2
import joblib
import numpy as np
import mediapipe as mp


# ==========================================
# 1. 設定
# ==========================================

ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = ROOT.parent

POSE_MODEL_PATH = PROJECT_ROOT / "pose_landmarker_full.task"
SVM_MODEL_PATH = ROOT / "models" / "svm_yoga.joblib"

CAMERA_INDEX = 0

# False：顯示 17 點
# True：顯示 MediaPipe 全部 33 點
show_all_landmarks = False

SELECTED_LANDMARKS = [
    0,
    11, 12,
    13, 14,
    15, 16,
    23, 24,
    25, 26,
    27, 28,
    29, 30,
    31, 32,
]

POSE_NAMES = {
    "downdog": "Downward Dog",
    "goddess": "Goddess",
    "plank": "Plank",
    "tree": "Tree",
    "warrior2": "Warrior II",
}


# ==========================================
# 2. 取得和訓練階段相同的 68 維特徵
# ==========================================

def extract_features(landmarks):
    features = []

    for index in SELECTED_LANDMARKS:
        point = landmarks[index]

        features.extend([
            point.x,
            point.y,
            point.z,
            point.visibility,
        ])

    return np.array(features, dtype=float).reshape(1, -1)


# ==========================================
# 3. 載入 SVM 模型
# ==========================================

if not POSE_MODEL_PATH.exists():
    raise FileNotFoundError(POSE_MODEL_PATH)

if not SVM_MODEL_PATH.exists():
    raise FileNotFoundError(
        f"SVM model not found: {SVM_MODEL_PATH}"
    )

saved = joblib.load(SVM_MODEL_PATH)
model = saved["model"]

if len(saved["feature_columns"]) != 68:
    raise ValueError("SVM 模型的特徵數量不是 68")

print("SVM model loaded!")
print("Classes:", saved["classes"])


# ==========================================
# 4. MediaPipe Full 設定
# ==========================================

options = mp.tasks.vision.PoseLandmarkerOptions(
    base_options=mp.tasks.BaseOptions(
        model_asset_path=str(POSE_MODEL_PATH)
    ),
    running_mode=mp.tasks.vision.RunningMode.VIDEO,
    num_poses=1,
)

cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

if not cap.isOpened():
    raise RuntimeError("無法開啟攝影機")

fps_smooth = 0.0

print("Webcam started! Press q to quit.")


# ==========================================
# 5. Webcam 即時辨識
# ==========================================

try:
    with mp.tasks.vision.PoseLandmarker.create_from_options(
        options
    ) as landmarker:

        # VIDEO 模式需要遞增的時間戳記
        last_timestamp_ms = -1

        while True:
            start_time = time.perf_counter()

            success, frame = cap.read()

            if not success:
                print("Cannot read webcam frame")
                break

            height, width = frame.shape[:2]

            rgb = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB,
            )

            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb,
            )

            timestamp_ms = time.monotonic_ns() // 1_000_000
            timestamp_ms = max(
                timestamp_ms,
                last_timestamp_ms + 1,
            )
            last_timestamp_ms = timestamp_ms

            result = landmarker.detect_for_video(
                mp_image,
                timestamp_ms,
            )

            predicted_name = "No pose detected"

            if result.pose_landmarks:
                landmarks = result.pose_landmarks[0]

                # 與訓練時完全相同的特徵順序
                features = extract_features(landmarks)

                prediction = model.predict(features)[0]

                predicted_name = POSE_NAMES.get(
                    prediction,
                    str(prediction),
                )

                # 畫出人體骨架
                connections = mp.solutions.pose.POSE_CONNECTIONS \
                    if hasattr(mp, "solutions") else [
                        (11, 12), (11, 13), (13, 15),
                        (12, 14), (14, 16),
                        (11, 23), (12, 24), (23, 24),
                        (23, 25), (25, 27),
                        (24, 26), (26, 28),
                        (27, 29), (29, 31),
                        (28, 30), (30, 32),
                    ]

                # 根據目前模式，決定顯示哪些關鍵點
                draw_indices = (
                    list(range(33))
                    if show_all_landmarks
                    else SELECTED_LANDMARKS
                )

                draw_set = set(draw_indices)

                for a, b in connections:
                    if a not in draw_set or b not in draw_set:
                        continue
                    p1 = landmarks[a]
                    p2 = landmarks[b]

                    if (
                        p1.visibility < 0.5
                        or p2.visibility < 0.5
                    ):
                        continue

                    xy1 = (
                        int(p1.x * width),
                        int(p1.y * height),
                    )
                    xy2 = (
                        int(p2.x * width),
                        int(p2.y * height),
                    )

                    cv2.line(
                        frame, xy1, xy2,
                        (0, 255, 0), 2
                    )

                for index in draw_indices:
                    point = landmarks[index]
                    if point.visibility < 0.5:
                        continue

                    x = int(point.x * width)
                    y = int(point.y * height)

                    cv2.circle(
                        frame,
                        (x, y),
                        3,
                        (0, 0, 255),
                        -1,
                    )

            # ==================================
            # 6. 計算 FPS
            # ==================================

            elapsed = time.perf_counter() - start_time
            fps = 1 / elapsed if elapsed > 0 else 0

            if fps_smooth == 0:
                fps_smooth = fps
            else:
                fps_smooth = (
                    0.9 * fps_smooth + 0.1 * fps
                )

            # ==================================
            # 7. 顯示辨識結果
            # ==================================

            cv2.rectangle(
                frame,
                (0, 0),
                (width, 105),
                (25, 25, 25),
                -1,
            )

            cv2.putText(
                frame,
                f"Pose: {predicted_name}",
                (15, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.85,
                (0, 255, 255),
                2,
            )

            cv2.putText(
                frame,
                f"FPS: {fps_smooth:.1f}",
                (15, 80),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2,
            )

            cv2.imshow(
                "MediaPipe Full + SVM Yoga Demo",
                frame,
            )

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break

            elif key == ord("v"):
                show_all_landmarks = not show_all_landmarks

                if show_all_landmarks:
                    print("Showing 33 landmarks")
                else:
                    print("Showing 17 landmarks")

finally:
    cap.release()
    cv2.destroyAllWindows()
