
import time

import cv2
import mediapipe as mp

MODEL_PATH = "pose_landmarker_full.task"

# 人體骨架主要連線
CONNECTIONS = [
    (11, 12), (11, 13), (13, 15),
    (12, 14), (14, 16),
    (11, 23), (12, 24), (23, 24),
    (23, 25), (25, 27),
    (24, 26), (26, 28),
    (27, 29), (29, 31),
    (28, 30), (30, 32),
    (15, 17), (15, 19), (15, 21),
    (16, 18), (16, 20), (16, 22),
]

options = mp.tasks.vision.PoseLandmarkerOptions(
    base_options=mp.tasks.BaseOptions(
        model_asset_path=MODEL_PATH
    ),
    running_mode=mp.tasks.vision.RunningMode.VIDEO,
    num_poses=1,
)

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

if not cap.isOpened():
    raise RuntimeError("無法開啟攝影機")

fps_smooth = 0.0

with mp.tasks.vision.PoseLandmarker.create_from_options(options) as landmarker:
    print("MediaPipe Full Demo 啟動，按 q 離開")

    while True:
        frame_start = time.perf_counter()

        ok, frame = cap.read()
        if not ok:
            break

        height, width = frame.shape[:2]

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb
        )

        timestamp_ms = time.perf_counter_ns() // 1_000_000

        inference_start = time.perf_counter()
        result = landmarker.detect_for_video(
            mp_image, timestamp_ms
        )
        inference_ms = (
            time.perf_counter() - inference_start
        ) * 1000

        # 畫出 33 個關鍵點與骨架
        for landmarks in result.pose_landmarks:
            for start, end in CONNECTIONS:
                a = landmarks[start]
                b = landmarks[end]

                if a.visibility < 0.5 or b.visibility < 0.5:
                    continue

                p1 = (int(a.x * width), int(a.y * height))
                p2 = (int(b.x * width), int(b.y * height))

                cv2.line(frame, p1, p2, (0, 255, 0), 2)

            for point in landmarks:
                if point.visibility < 0.5:
                    continue

                x = int(point.x * width)
                y = int(point.y * height)
                cv2.circle(frame, (x, y), 4, (0, 0, 255), -1)

        elapsed = time.perf_counter() - frame_start
        fps = 1.0 / elapsed if elapsed > 0 else 0

        if fps_smooth == 0:
            fps_smooth = fps
        else:
            fps_smooth = 0.9 * fps_smooth + 0.1 * fps

        cv2.putText(
            frame,
            f"FPS: {fps_smooth:.1f}",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8, (0, 255, 0), 2
        )

        cv2.putText(
            frame,
            f"Pose processing: {inference_ms:.1f} ms",
            (20, 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6, (255, 255, 0), 2
        )

        cv2.imshow("MediaPipe Pose Full", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

cap.release()
cv2.destroyAllWindows()
