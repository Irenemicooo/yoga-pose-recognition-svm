
from pathlib import Path
import csv

import cv2
import mediapipe as mp


# 專案路徑
ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = ROOT.parent

DATASET_DIR = ROOT / "dataset"
OUTPUT_DIR = ROOT / "features"
MODEL_PATH = PROJECT_ROOT / "pose_landmarker_full.task"

# 與 Random Forest 組員相同的 17 個點
SELECTED_LANDMARKS = [
    0,          # Nose
    11, 12,     # Shoulders
    13, 14,     # Elbows
    15, 16,     # Wrists
    23, 24,     # Hips
    25, 26,     # Knees
    27, 28,     # Ankles
    29, 30,     # Heels
    31, 32,     # Foot Index
]

POSE_CLASSES = [
    "downdog",
    "goddess",
    "plank",
    "tree",
    "warrior2",
]

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def extract_features(result):
    """從 MediaPipe 結果擷取 17 點 × 4 特徵。"""

    if not result.pose_landmarks:
        return None

    landmarks = result.pose_landmarks[0]

    features = []

    for index in SELECTED_LANDMARKS:
        point = landmarks[index]

        features.extend([
            point.x,
            point.y,
            point.z,
            point.visibility,
        ])

    return features


def process_split(split_name, landmarker):
    """處理 TRAIN 或 TEST 資料夾。"""

    split_dir = DATASET_DIR / split_name

    output_path = (
        OUTPUT_DIR / f"{split_name.lower()}_features.csv"
    )

    # 建立欄位名稱
    headers = []

    for index in SELECTED_LANDMARKS:
        headers.extend([
            f"p{index}_x",
            f"p{index}_y",
            f"p{index}_z",
            f"p{index}_visibility",
        ])

    headers.append("label")

    success_count = 0
    failed_count = 0
    class_counts = {}

    with output_path.open(
        "w", newline="", encoding="utf-8"
    ) as file:

        writer = csv.writer(file)
        writer.writerow(headers)

        for pose_name in POSE_CLASSES:

            pose_dir = split_dir / pose_name

            if not pose_dir.exists():
                print(f"Missing folder: {pose_dir}")
                continue

            image_paths = sorted(
                path
                for path in pose_dir.rglob("*")
                if path.suffix.lower() in IMAGE_EXTENSIONS
            )

            print(
                f"[{split_name}] "
                f"{pose_name}: {len(image_paths)} images"
            )

            class_success = 0

            for image_path in image_paths:

                image = cv2.imread(str(image_path))

                if image is None:
                    failed_count += 1
                    continue

                rgb = cv2.cvtColor(
                    image, cv2.COLOR_BGR2RGB
                )

                mp_image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=rgb,
                )

                result = landmarker.detect(mp_image)

                features = extract_features(result)

                if features is None:
                    failed_count += 1
                    continue

                writer.writerow(
                    features + [pose_name]
                )

                success_count += 1
                class_success += 1

            class_counts[pose_name] = class_success

    print(f"\n{split_name} finished!")
    print(f"Saved: {output_path}")
    print(f"Successful images: {success_count}")
    print(f"Failed / no pose: {failed_count}")
    print(f"Class counts: {class_counts}\n")


def main():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"MediaPipe model not found: {MODEL_PATH}"
        )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    options = mp.tasks.vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(
            model_asset_path=str(MODEL_PATH)
        ),
        running_mode=mp.tasks.vision.RunningMode.IMAGE,
        num_poses=1,
    )

    with mp.tasks.vision.PoseLandmarker.create_from_options(
        options
    ) as landmarker:

        process_split("TRAIN", landmarker)
        process_split("TEST", landmarker)

    print("All feature extraction completed!")


if __name__ == "__main__":
    main()
