from pathlib import Path
import json
import time

import cv2
import joblib
import mediapipe as mp
import numpy as np

from angle_utils import (
    ANGLE_DEFINITIONS,
    calculate_joint_angles,
)

from unknown_utils import (
    calculate_min_ovo_margin,
    should_reject_pose,
)

# =====================================
# 1. 路徑與基本設定
# =====================================

ROOT = Path(__file__).resolve().parent

POSE_MODEL = ROOT.parent / "pose_landmarker_full.task"
SVM_FILE = ROOT / "models" / "svm_yoga.joblib"
REFERENCE_FILE = ROOT / "reference_angles.json"

CAMERA_INDEX = 0
MIN_VISIBILITY = 0.5
MIN_VALID_ANGLES = 3
UNKNOWN_MARGIN_THRESHOLD = 0.4

SELECTED_LANDMARKS = [
    0,
    11, 12, 13, 14, 15, 16,
    23, 24, 25, 26, 27, 28,
    29, 30, 31, 32,
]

POSE_NAMES = {
    "downdog": "Downward Dog",
    "goddess": "Goddess",
    "plank": "Plank",
    "tree": "Tree",
    "warrior2": "Warrior II",
}

JOINT_NAMES = {
    "left_shoulder": "L Shoulder",
    "right_shoulder": "R Shoulder",
    "left_elbow": "L Elbow",
    "right_elbow": "R Elbow",
    "left_hip": "L Hip",
    "right_hip": "R Hip",
    "left_knee": "L Knee",
    "right_knee": "R Knee",
    "left_ankle": "L Ankle",
    "right_ankle": "R Ankle",
}

# 主要身體骨架連線
CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 7),
    (0, 4), (4, 5), (5, 6), (6, 8),
    (9, 10),
    (11, 12),
    (11, 13), (13, 15),
    (12, 14), (14, 16),
    (15, 17), (15, 19), (15, 21),
    (16, 18), (16, 20), (16, 22),
    (11, 23), (12, 24), (23, 24),
    (23, 25), (25, 27),
    (24, 26), (26, 28),
    (27, 29), (29, 31), (27, 31),
    (28, 30), (30, 32), (28, 32),
]


# =====================================
# 2. 載入模型與參考角度
# =====================================

for path in (POSE_MODEL, SVM_FILE, REFERENCE_FILE):
    if not path.is_file():
        raise FileNotFoundError(f"Missing file: {path}")

# 僅載入自己訓練並信任的 joblib 模型
saved = joblib.load(SVM_FILE)
svm_model = saved["model"]

if len(saved["feature_columns"]) != 68:
    raise ValueError("Expected 68 features")

with REFERENCE_FILE.open(
    "r", encoding="utf-8"
) as file:
    reference_data = json.load(file)

for pose_name in POSE_NAMES:
    if pose_name not in reference_data:
        raise ValueError(
            f"Missing reference pose: {pose_name}"
        )

print("SVM and reference angles loaded")


# =====================================
# 3. SVM 特徵擷取
# =====================================

def extract_features(landmarks):
    values = []

    for index in SELECTED_LANDMARKS:
        point = landmarks[index]

        values.extend([
            point.x,
            point.y,
            point.z,
            point.visibility,
        ])

    return np.array(
        values, dtype=float
    ).reshape(1, -1)


# =====================================
# 4. 比較關節角度
# =====================================

def compare_angles(pose_name, live_angles):
    references = reference_data[pose_name]

    comparisons = {}
    errors = []

    for joint in ANGLE_DEFINITIONS:
        current = live_angles.get(joint)
        reference = references.get(joint)

        if current is None or reference is None:
            comparisons[joint] = None
            continue

        difference = abs(current - reference)

        comparisons[joint] = {
            "current": current,
            "reference": reference,
            "error": difference,
        }

        errors.append(difference)

    valid_count = len(errors)

    # 不足三個有效關節時，不顯示平均誤差
    mean_error = None

    if valid_count >= MIN_VALID_ANGLES:
        mean_error = sum(errors) / valid_count

    return comparisons, mean_error, valid_count

def calculate_similarity_score(mean_error):
    """Convert mean absolute angle error to a 0-100 similarity score."""
    if mean_error is None:
        return None

    score = 100.0 * (1.0 - mean_error / 180.0)
    return max(0.0, min(100.0, score))

def update_ema(current_score, previous_ema, alpha=0.2):
    """Apply EMA smoothing to the similarity score."""
    if current_score is None:
        return None

    if previous_ema is None:
        return current_score

    return alpha * current_score + (1.0 - alpha) * previous_ema

# =====================================
# 5. 繪製人體骨架
# =====================================

def draw_skeleton(frame, landmarks, show_all):
    height, width = frame.shape[:2]

    indices = (
        list(range(33))
        if show_all
        else SELECTED_LANDMARKS
    )

    draw_set = set(indices)

    for a, b in CONNECTIONS:
        if a not in draw_set or b not in draw_set:
            continue

        p1 = landmarks[a]
        p2 = landmarks[b]

        if (
            p1.visibility < MIN_VISIBILITY
            or p2.visibility < MIN_VISIBILITY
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
            frame, xy1, xy2, (0, 255, 0), 2
        )

    for index in indices:
        point = landmarks[index]

        if point.visibility < MIN_VISIBILITY:
            continue

        xy = (
            int(point.x * width),
            int(point.y * height),
        )

        cv2.circle(
            frame, xy, 3, (0, 0, 255), -1
        )


# =====================================
# 6. 繪製評估資訊
# =====================================

def draw_panel(
    frame,
    pose_name,
    min_margin,
    comparisons,
    mean_error,
    valid_count,
    raw_score,
    ema_score,
    fps,
    show_all,
):
    height, width = frame.shape[:2]

    # 攝影機畫面 + 右側資訊面板
    canvas_height = max(740, height)

    canvas = np.full(
        (canvas_height, width + 380, 3),
        (35, 35, 35),
        dtype=np.uint8,
    )

    camera_y = (canvas_height - height) // 2
    canvas[camera_y:camera_y + height, :width] = frame

    x = width + 15

    cv2.putText(
        canvas,
        "SVM Yoga Assessment",
        (x, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2,
    )

    cv2.putText(
        canvas,
        f"Pose: {pose_name}",
        (x, 72),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        (0, 255, 255),
        2,
    )

    cv2.putText(
        canvas,
        "Joint       Live   Ref   Error",
        (x, 112),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        (190, 190, 190),
        1,
    )

    for i, (joint, result) in enumerate(
        comparisons.items()
    ):
        y = 139 + i * 27
        name = JOINT_NAMES[joint]

        if result is None:
            line = f"{name:<11}  --     --     --"
            color = (150, 150, 150)
        else:
            line = (
                f"{name:<11}"
                f"{result['current']:5.0f}"
                f"  {result['reference']:5.0f}"
                f"  {result['error']:5.0f}"
            )

            color = (225, 225, 225)

        cv2.putText(
            canvas, line,
            (x, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.43, color, 1,
        )

    cv2.line(
        canvas,
        (x, 419),
        (width + 365, 419),
        (100, 100, 100),
        1,
    )

    if min_margin is None:
        margin_text = "Min OVO Margin: N/A"
    else:
        margin_text = f"Min OVO Margin: {min_margin:.3f}"

    cv2.putText(
        canvas,
        margin_text,
        (x, 448),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52, (255, 255, 255), 1,
    )

    cv2.putText(
        canvas,
        f"Valid joints: {valid_count}/10",
        (x, 484),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.57, (255, 255, 255), 1,
    )

    if mean_error is None:
        error_text = "Mean error: N/A"
    else:
        error_text = f"Mean error: {mean_error:.1f} deg"

    cv2.putText(
        canvas,
        error_text,
        (x, 520),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62, (0, 255, 255), 2,
    )

    if raw_score is None:
        raw_text = "Raw Score: N/A"
    else:
        raw_text = f"Raw Score: {raw_score:.1f}/100"

    if ema_score is None:
        ema_text = "EMA Score: N/A"
    else:
        ema_text = f"EMA Score: {ema_score:.1f}/100"

    cv2.putText(
        canvas,
        raw_text,
        (x, 558),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62, (0, 255, 255), 2,
    )

    cv2.putText(
        canvas,
        ema_text,
        (x, 598),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62, (0, 220, 0), 2,
    )

    cv2.putText(
        canvas,
        f"FPS: {fps:.1f}",
        (x, 644),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52, (0, 220, 0), 1,
    )

    mode = "33" if show_all else "17"

    cv2.putText(
        canvas,
        f"V: {mode} points    Q: Quit",
        (x, 684),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.47, (190, 190, 190), 1,
    )

    return canvas


# =====================================
# 7. 開啟攝影機與 MediaPipe
# =====================================

options = mp.tasks.vision.PoseLandmarkerOptions(
    base_options=mp.tasks.BaseOptions(
        model_asset_path=str(POSE_MODEL)
    ),
    running_mode=mp.tasks.vision.RunningMode.VIDEO,
    num_poses=1,
)

cap = cv2.VideoCapture(
    CAMERA_INDEX, cv2.CAP_DSHOW
)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

if not cap.isOpened():
    raise RuntimeError("Cannot open webcam")

show_all_landmarks = False
last_timestamp_ms = -1
fps_smooth = 0.0

# EMA smoothing state
ema_score = None
previous_pose = None

print("Press V to switch 17/33 points")
print("Press Q to quit")


try:
    with mp.tasks.vision.PoseLandmarker.create_from_options(
        options
    ) as landmarker:

        while True:
            start_time = time.perf_counter()

            success, frame = cap.read()

            if not success:
                print("Cannot read webcam frame")
                break

            height, width = frame.shape[:2]

            rgb = cv2.cvtColor(
                frame, cv2.COLOR_BGR2RGB
            )

            image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=np.ascontiguousarray(rgb),
            )

            timestamp_ms = time.monotonic_ns() // 1_000_000

            timestamp_ms = max(
                timestamp_ms,
                last_timestamp_ms + 1,
            )
            last_timestamp_ms = timestamp_ms

            result = landmarker.detect_for_video(
                image, timestamp_ms
            )

            pose_name = "No pose detected"
            min_margin = None

            comparisons = {
                joint: None
                for joint in ANGLE_DEFINITIONS
            }

            mean_error = None
            valid_count = 0

            if result.pose_landmarks:
                landmarks = result.pose_landmarks[0]

                # SVM classification
                features = extract_features(landmarks)

                prediction = svm_model.predict(
                    features
                )[0]

                # Calculate one-vs-one decision scores
                svm_model.named_steps["svm"].decision_function_shape = "ovo"

                ovo_scores = svm_model.decision_function(
                    features
                )[0]

                min_margin = calculate_min_ovo_margin(
                    prediction,
                    svm_model.classes_,
                    ovo_scores,
                )

                is_unknown = should_reject_pose(
                    min_margin,
                    threshold=UNKNOWN_MARGIN_THRESHOLD,
                )

                if is_unknown:
                    pose_name = "Unknown"

                else:
                    pose_name = POSE_NAMES.get(
                        prediction, str(prediction)
                    )

                    # Calculate angles only for accepted predictions
                    live_angles = calculate_joint_angles(
                        landmarks,
                        image_width=width,
                        image_height=height,
                        min_visibility=MIN_VISIBILITY,
                    )

                    (
                        comparisons,
                        mean_error,
                        valid_count,
                    ) = compare_angles(
                        prediction,
                        live_angles,
                    )

                # Draw skeleton whenever MediaPipe detects a person
                draw_skeleton(
                    frame,
                    landmarks,
                    show_all_landmarks,
                )

            # Calculate the raw similarity score for this frame
            raw_score = calculate_similarity_score(mean_error)

            # Reset EMA when assessment is unavailable
            if raw_score is None:
                ema_score = None
                previous_pose = None

            else:
                # Restart EMA when the predicted pose changes
                if prediction != previous_pose:
                    ema_score = None

                ema_score = update_ema(
                    raw_score,
                    ema_score,
                    alpha=0.2,
                )

                previous_pose = prediction

            elapsed = time.perf_counter() - start_time

            fps = 1 / elapsed if elapsed > 0 else 0

            if fps_smooth == 0:
                fps_smooth = fps
            else:
                fps_smooth = (
                    0.9 * fps_smooth + 0.1 * fps
                )

            display = draw_panel(
                frame,
                pose_name,
                min_margin,
                comparisons,
                mean_error,
                valid_count,
                raw_score,
                ema_score,
                fps_smooth,
                show_all_landmarks,
            )

            cv2.imshow(
                "MediaPipe Full + SVM Assessment",
                display,
            )

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break

            elif key == ord("v"):
                show_all_landmarks = (
                    not show_all_landmarks
                )

finally:
    cap.release()
    cv2.destroyAllWindows()
