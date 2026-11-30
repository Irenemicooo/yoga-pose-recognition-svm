# AI-Based Yoga Pose Recognition and Posture Assessment System

## Project Overview

This repository contains the SVM implementation of our senior project: AI-Based Yoga Pose Recognition and Posture Assessment System.

The system uses MediaPipe Pose Landmarker Full to extract human pose landmarks, an SVM classifier to recognize yoga poses, and 2D joint angles to compare detected poses with reference images.

## Supported Yoga Poses

- Downdog
- Goddess
- Plank
- Tree
- Warrior II

## Technologies

- Python
- MediaPipe Pose Landmarker Tasks API (Full)
- OpenCV
- scikit-learn
- Support Vector Machine (RBF kernel)
- NumPy
- Joblib
- uv

## Classification Configuration

- Selected landmarks: 17
- Landmark indices: 0, 11-16, 23-32
- Features per landmark: x, y, z, visibility
- Total features: 68
- SVM kernel: RBF
- C: 1.0
- gamma: scale
- Feature scaling: StandardScaler

## Classification Results

Original Kaggle test dataset:

- Training samples: 1,042
- Testing samples: 465
- Accuracy: 96.13%
- Macro F1-score: 0.9605

These results represent the original offline five-class classification experiment.
They do not represent real-world webcam accuracy.

## Posture Assessment

The prototype calculates 10 joint angles:

- Left and right shoulders
- Left and right elbows
- Left and right hips
- Left and right knees
- Left and right ankles

It compares live 2D joint angles with reference angles and displays individual angle differences and mean absolute angle error.

This is an experimental geometric comparison, not a validated measure of yoga posture correctness.

## Setup

This project uses uv for Python dependency management.

Install dependencies from the project root:

```powershell
uv sync
```

### MediaPipe Pose Landmarker Model

This project uses the MediaPipe Pose Landmarker Full model.

Official documentation:
https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker

Download the Full model from the official MediaPipe documentation and place it in the project root directory.

Required file location:

    mediapipe-pose-evaluation/
        pose_landmarker_full.task
        svm_demo/
        pyproject.toml

The model file is not included in this repository.

## Run the Demo

From the project root, run the original SVM recognition demo:

```powershell
uv run python svm_demo/demo_svm.py
```

Run the SVM recognition and angle assessment demo:

```powershell
uv run python svm_demo/demo_svm_assessment.py
```

The demos require a connected webcam.

Press Q to exit. Press V to toggle between 17 and 33 displayed landmarks.

## Important Files

- svm_demo/extract_features.py
- svm_demo/train_svm.py
- svm_demo/demo_svm.py
- svm_demo/demo_svm_assessment.py
- svm_demo/angle_utils.py
- svm_demo/build_reference_angles.py
- svm_demo/reference_angles.json
- svm_demo/models/svm_yoga.joblib

## Data Files

The original Kaggle dataset, extracted feature CSV files, reference images, and MediaPipe task model are not included.

The trained SVM model and reference angle JSON are included.

Only load Joblib model files from trusted sources.

## Current Development Status

Completed:

- Five-class SVM pose recognition
- Webcam recognition demo
- Ten-joint angle comparison prototype
- Mean angle error display

Planned:

- Posture similarity score and EMA smoothing
- Unknown / Other rejection mechanism
- Video-based testing and CSV logging
- Controlled Random Forest vs SVM comparison

## Collaboration

This repository preserves the initial SVM baseline before standardizing the comparison experiment with the RF implementation.