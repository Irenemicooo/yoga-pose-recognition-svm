from pathlib import Path
import argparse
import csv
import json

import cv2
import joblib
import mediapipe as mp
import numpy as np

from angle_utils import ANGLE_DEFINITIONS, calculate_joint_angles
from unknown_utils import calculate_min_ovo_margin, should_reject_pose


# =====================================
# 1. Settings
# =====================================

ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = ROOT.parent

POSE_MODEL = PROJECT_ROOT / "pose_landmarker_full.task"
SVM_FILE = ROOT / "models" / "svm_yoga.joblib"
REFERENCE_FILE = ROOT / "reference_angles.json"

MIN_VISIBILITY = 0.5
MIN_VALID_ANGLES = 3
EMA_ALPHA = 0.2
UNKNOWN_MARGIN_THRESHOLD = 0.4

SELECTED_LANDMARKS = [
    0, 11, 12, 13, 14, 15, 16,
    23, 24, 25, 26, 27, 28,
    29, 30, 31, 32,
]

CSV_COLUMNS = [
    "frame",
    "timestamp_ms",
    "prediction",
    "is_unknown",
    "min_ovo_margin",
    "valid_joints",
    "mae",
    "raw_similarity",
    "ema_similarity",
]


# =====================================
# 2. Shared scoring logic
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

    return np.asarray(values, dtype=float).reshape(1, -1)


def compare_angles(pose_name, live_angles, reference_data):
    references = reference_data[pose_name]
    errors = []

    for joint in ANGLE_DEFINITIONS:
        current = live_angles.get(joint)
        reference = references.get(joint)

        if current is None or reference is None:
            continue

        errors.append(abs(current - reference))

    valid_count = len(errors)

    mean_error = None
    if valid_count >= MIN_VALID_ANGLES:
        mean_error = sum(errors) / valid_count

    return mean_error, valid_count


def calculate_similarity_score(mean_error):
    if mean_error is None:
        return None

    score = 100.0 * (1.0 - mean_error / 180.0)
    return max(0.0, min(100.0, score))


def update_ema(current_score, previous_ema, alpha=EMA_ALPHA):
    if current_score is None:
        return None

    if previous_ema is None:
        return current_score

    return alpha * current_score + (1.0 - alpha) * previous_ema


# =====================================
# 3. Video evaluation
# =====================================

def evaluate_video(video_path, output_path):
    for path in (POSE_MODEL, SVM_FILE, REFERENCE_FILE):
        if not path.is_file():
            raise FileNotFoundError(f"Missing file: {path}")

    if not video_path.is_file():
        raise FileNotFoundError(f"Video not found: {video_path}")

    saved = joblib.load(SVM_FILE)
    svm_model = saved["model"]

    if len(saved["feature_columns"]) != 68:
        raise ValueError("Expected 68 features")

    svm_model.named_steps["svm"].decision_function_shape = "ovo"

    with REFERENCE_FILE.open("r", encoding="utf-8") as file:
        reference_data = json.load(file)

    for label in svm_model.classes_:
        if label not in reference_data:
            raise ValueError(f"Missing reference pose: {label}")

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)

    if not np.isfinite(fps) or fps <= 0:
        cap.release()
        raise ValueError("Video FPS is unavailable or invalid")

    output_path.parent.mkdir(parents=True, exist_ok=True)

    options = mp.tasks.vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(
            model_asset_path=str(POSE_MODEL)
        ),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_poses=1,
    )

    frame_index = 0
    previous_timestamp = -1
    previous_pose = None
    ema_score = None

    try:
        with (
            mp.tasks.vision.PoseLandmarker.create_from_options(
                options
            ) as landmarker,
            output_path.open(
                "w", newline="", encoding="utf-8-sig"
            ) as csv_file,
        ):
            writer = csv.DictWriter(
                csv_file,
                fieldnames=CSV_COLUMNS,
            )
            writer.writeheader()

            while True:
                success, frame = cap.read()

                if not success:
                    break

                frame_index += 1
                height, width = frame.shape[:2]

                # Use source video timestamps, not processing time.
                timestamp_ms = round(
                    (frame_index - 1) * 1000.0 / fps
                )
                timestamp_ms = max(
                    timestamp_ms,
                    previous_timestamp + 1,
                )
                previous_timestamp = timestamp_ms

                # No horizontal mirroring.
                rgb = cv2.cvtColor(
                    frame, cv2.COLOR_BGR2RGB
                )

                mp_image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=np.ascontiguousarray(rgb),
                )

                result = landmarker.detect_for_video(
                    mp_image,
                    timestamp_ms,
                )

                prediction = "No pose detected"
                is_unknown = False
                min_margin = None
                valid_count = 0
                mean_error = None
                raw_score = None

                if result.pose_landmarks:
                    landmarks = result.pose_landmarks[0]
                    features = extract_features(landmarks)

                    predicted_class = svm_model.predict(
                        features
                    )[0]

                    ovo_scores = svm_model.decision_function(
                        features
                    )[0]

                    min_margin = calculate_min_ovo_margin(
                        predicted_class,
                        svm_model.classes_,
                        ovo_scores,
                    )

                    is_unknown = should_reject_pose(
                        min_margin,
                        threshold=UNKNOWN_MARGIN_THRESHOLD,
                    )

                    if is_unknown:
                        prediction = "Unknown"
                    else:
                        prediction = str(predicted_class)

                        live_angles = calculate_joint_angles(
                            landmarks,
                            image_width=width,
                            image_height=height,
                            min_visibility=MIN_VISIBILITY,
                        )

                        mean_error, valid_count = compare_angles(
                            prediction,
                            live_angles,
                            reference_data,
                        )

                        raw_score = calculate_similarity_score(
                            mean_error
                        )

                # Match the webcam demo's EMA reset rules.
                if raw_score is None:
                    ema_score = None
                    previous_pose = None
                else:
                    if prediction != previous_pose:
                        ema_score = None

                    ema_score = update_ema(
                        raw_score,
                        ema_score,
                        alpha=EMA_ALPHA,
                    )
                    previous_pose = prediction

                writer.writerow({
                    "frame": frame_index,
                    "timestamp_ms": timestamp_ms,
                    "prediction": prediction,
                    "is_unknown": is_unknown,
                    "min_ovo_margin": min_margin,
                    "valid_joints": valid_count,
                    "mae": mean_error,
                    "raw_similarity": raw_score,
                    "ema_similarity": ema_score,
                })

                if frame_index % 100 == 0:
                    print(f"Processed {frame_index} frames")

    finally:
        cap.release()

    print(f"Finished: {frame_index} frames")
    print(f"Saved CSV: {output_path}")


# =====================================
# 4. Command line
# =====================================

def main():
    parser = argparse.ArgumentParser(
        description="Evaluate a yoga video with SVM"
    )

    parser.add_argument(
        "--video",
        type=Path,
        required=True,
        help="Input MP4 video path",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "video_results" / "svm_results.csv",
        help="Output CSV path",
    )

    args = parser.parse_args()

    evaluate_video(
        video_path=args.video,
        output_path=args.output,
    )


if __name__ == "__main__":
    main()
