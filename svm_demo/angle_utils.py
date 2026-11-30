import math


# 十個關節角度的定義
# 格式：(第一點, 中心關節, 第三點)

ANGLE_DEFINITIONS = {
    "left_shoulder": (13, 11, 23),
    "right_shoulder": (14, 12, 24),

    "left_elbow": (11, 13, 15),
    "right_elbow": (12, 14, 16),

    "left_hip": (11, 23, 25),
    "right_hip": (12, 24, 26),

    "left_knee": (23, 25, 27),
    "right_knee": (24, 26, 28),

    "left_ankle": (25, 27, 31),
    "right_ankle": (26, 28, 32),
}


def calculate_angle(a, b, c):
    """
    計算三個 2D 座標形成的夾角。

    b 是中心關節。

    a, b, c 格式：
    (x, y)

    回傳：
    0～180 度的角度；
    若向量長度為 0，回傳 None。
    """

    # 從中心點 b 指向 a
    vector_ba = (
        a[0] - b[0],
        a[1] - b[1],
    )

    # 從中心點 b 指向 c
    vector_bc = (
        c[0] - b[0],
        c[1] - b[1],
    )

    # 向量內積
    dot_product = (
        vector_ba[0] * vector_bc[0]
        + vector_ba[1] * vector_bc[1]
    )

    # 向量長度
    length_ba = math.hypot(*vector_ba)
    length_bc = math.hypot(*vector_bc)

    if length_ba < 1e-8 or length_bc < 1e-8:
        return None

    # cos(theta)
    cosine = dot_product / (
        length_ba * length_bc
    )

    # 避免浮點數誤差超過 -1～1
    cosine = max(-1.0, min(1.0, cosine))

    # 將弧度轉換成角度
    angle = math.degrees(
        math.acos(cosine)
    )

    return angle


def calculate_joint_angles(
    landmarks,
    image_width,
    image_height,
    min_visibility=0.5,
):
    """
    從 MediaPipe 的人體關鍵點，
    計算十個關節的 2D 角度。

    不可靠的關節回傳 None。

    注意：
    x、y 是正規化影像座標，
    需乘回實際影像寬度、高度，
    避免影像長寬比造成角度失真。
    """

    results = {}

    for joint_name, indices in ANGLE_DEFINITIONS.items():

        point_a = landmarks[indices[0]]
        point_b = landmarks[indices[1]]
        point_c = landmarks[indices[2]]

        points = (point_a, point_b, point_c)

        # 檢查三個關鍵點是否可見
        if any(
            p.visibility < min_visibility
            for p in points
        ):
            results[joint_name] = None
            continue

        # 檢查是否在畫面範圍內
        if any(
            not (0 <= p.x <= 1 and 0 <= p.y <= 1)
            for p in points
        ):
            results[joint_name] = None
            continue

        # 換算成像素座標
        a = (
            point_a.x * image_width,
            point_a.y * image_height,
        )

        b = (
            point_b.x * image_width,
            point_b.y * image_height,
        )

        c = (
            point_c.x * image_width,
            point_c.y * image_height,
        )

        angle = calculate_angle(a, b, c)

        results[joint_name] = (
            round(angle, 2)
            if angle is not None
            else None
        )

    return results
