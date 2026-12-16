import numpy as np

def calculate_min_ovo_margin(predicted_class, classes, ovo_scores):
    """
    Calculate the minimum signed one-vs-one decision margin
    for the predicted class.

    A positive value means the predicted class wins every
    pairwise comparison. This is not a probability.
    """
    classes = list(classes)
    scores = np.asarray(ovo_scores, dtype=float).ravel()

    n_classes = len(classes)
    expected_pairs = n_classes * (n_classes - 1) // 2

    if scores.size != expected_pairs:
        raise ValueError(
            f"Expected {expected_pairs} OVO scores, got {scores.size}"
        )

    if predicted_class not in classes:
        raise ValueError("Predicted class is not in classes")

    predicted_index = classes.index(predicted_class)
    margins = []

    score_index = 0

    for i in range(n_classes):
        for j in range(i + 1, n_classes):
            score = scores[score_index]
            score_index += 1

            if predicted_index == i:
                margins.append(score)
            elif predicted_index == j:
                margins.append(-score)

    if not margins:
        return None

    return float(min(margins))

def should_reject_pose(min_margin, threshold=0.4):
    """Return True when the SVM prediction should be rejected."""
    if min_margin is None:
        return True

    return min_margin < threshold