from pathlib import Path
import json

import cv2
import mediapipe as mp
import numpy as np

from angle_utils import calculate_joint_angles


# ==========================================
# 1. 路徑設定
# ==========================================

ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = ROOT.parent

MODEL_PATH = PROJECT_ROOT / "pose_landmarker_full.task"
IMAGE_DIR = ROOT / "reference_images"
OUTPUT_PATH = ROOT / "reference_angles.json"

# 名稱需與 SVM 分類標籤一致
REFERENCE_IMAGES = {
    "downdog": "downdog.jpg",
    "goddess": "goddess.jpg",
    "plank": "plank.jpg",
    "tree": "tree.jpg",
    "warrior2": "warrior.jpg",
}


def read_image(path):
    """讀取圖片，兼容 Windows 路徑。"""
    data = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def main():
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"MediaPipe model not found: {MODEL_PATH}"
        )

    for filename in REFERENCE_IMAGES.values():
        path = IMAGE_DIR / filename
        if not path.is_file():
            raise FileNotFoundError(
                f"Reference image not found: {path}"
            )

    options = mp.tasks.vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(
            model_asset_path=str(MODEL_PATH)
        ),
        running_mode=mp.tasks.vision.RunningMode.IMAGE,
        num_poses=1,
    )

    reference_angles = {}

    with mp.tasks.vision.PoseLandmarker.create_from_options(
        options
    ) as landmarker:

        for pose_name, filename in REFERENCE_IMAGES.items():
            path = IMAGE_DIR / filename

            print(f"\nProcessing: {pose_name}")

            frame = read_image(path)

            if frame is None:
                raise RuntimeError(
                    f"Cannot read image: {path}"
                )

            height, width = frame.shape[:2]

            rgb = cv2.cvtColor(
                frame, cv2.COLOR_BGR2RGB
            )

            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=np.ascontiguousarray(rgb),
            )

            result = landmarker.detect(mp_image)

            if not result.pose_landmarks:
                raise RuntimeError(
                    f"No person detected in: {filename}"
                )

            landmarks = result.pose_landmarks[0]

            angles = calculate_joint_angles(
                landmarks,
                image_width=width,
                image_height=height,
                min_visibility=0.5,
            )

            reference_angles[pose_name] = angles

            for joint_name, angle in angles.items():
                if angle is None:
                    print(f"  {joint_name}: unavailable")
                else:
                    print(f"  {joint_name}: {angle:.2f} degrees")

            valid_count = sum(
                angle is not None
                for angle in angles.values()
            )
            print(f"  Valid angles: {valid_count}/10")

    # 五張圖片全部處理完後才儲存
    with OUTPUT_PATH.open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(
            reference_angles,
            file,
            ensure_ascii=False,
            indent=4,
        )

    print("\nAll reference images processed!")
    print(f"Saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
