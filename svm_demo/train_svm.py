
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


# ==========================================
# 1. 設定路徑
# ==========================================

ROOT = Path(__file__).resolve().parent

TRAIN_CSV = ROOT / "features" / "train_features.csv"
TEST_CSV = ROOT / "features" / "test_features.csv"
MODEL_PATH = ROOT / "models" / "svm_yoga.joblib"


# ==========================================
# 2. 載入資料
# ==========================================

train_df = pd.read_csv(TRAIN_CSV)
test_df = pd.read_csv(TEST_CSV)

# 確保兩份 CSV 的欄位完全一致
if list(train_df.columns) != list(test_df.columns):
    raise ValueError("TRAIN 和 TEST 的欄位不一致")

feature_columns = [
    col for col in train_df.columns
    if col != "label"
]

if len(feature_columns) != 68:
    raise ValueError(
        f"預期 68 維特徵，實際得到 {len(feature_columns)} 維"
    )

X_train = train_df[feature_columns].to_numpy(dtype=float)
y_train = train_df["label"].to_numpy()

X_test = test_df[feature_columns].to_numpy(dtype=float)
y_test = test_df["label"].to_numpy()

# 避免 NaN 或 Infinity 造成訓練失敗
if not np.isfinite(X_train).all():
    raise ValueError("訓練資料含有 NaN 或 Infinity")

if not np.isfinite(X_test).all():
    raise ValueError("測試資料含有 NaN 或 Infinity")

print("========== Dataset ==========")
print(f"Training samples: {len(X_train)}")
print(f"Testing samples : {len(X_test)}")
print(f"Features        : {X_train.shape[1]}")
print(f"Classes         : {sorted(set(y_train))}")


# ==========================================
# 3. 建立 SVM Pipeline
# ==========================================

model = Pipeline([
    ("scaler", StandardScaler()),
    ("svm", SVC(
        kernel="rbf",
        C=1.0,
        gamma="scale",
    )),
])


# ==========================================
# 4. 訓練模型
# ==========================================

print("\nTraining SVM...")

model.fit(X_train, y_train)

print("Training completed!")


# ==========================================
# 5. 測試模型
# ==========================================

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
macro_f1 = f1_score(
    y_test, y_pred, average="macro"
)

labels = sorted(set(y_train))

print("\n========== Evaluation ==========")

print(f"Accuracy : {accuracy:.4f} ({accuracy * 100:.2f}%)")
print(f"Macro F1 : {macro_f1:.4f}")

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        y_pred,
        labels=labels,
        digits=4,
        zero_division=0,
    )
)

print("\nConfusion Matrix:")
print("Label order:", labels)
print(
    confusion_matrix(
        y_test,
        y_pred,
        labels=labels,
    )
)


# ==========================================
# 6. 儲存模型
# ==========================================

MODEL_PATH.parent.mkdir(
    parents=True,
    exist_ok=True,
)

joblib.dump(
    {
        "model": model,
        "feature_columns": feature_columns,
        "classes": labels,
    },
    MODEL_PATH,
)

print(f"\nModel saved to: {MODEL_PATH}")
