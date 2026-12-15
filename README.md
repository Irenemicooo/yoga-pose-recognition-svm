# AI-Based Yoga Pose Recognition and Posture Assessment System

## Project Overview

This repository contains the Support Vector Machine (SVM) implementation of our senior project: **AI-Based Yoga Pose Recognition and Posture Assessment System**.

The system combines human pose estimation, machine learning-based yoga pose classification, and joint angle-based posture assessment.

MediaPipe Pose Landmarker Full is used to extract human body landmarks. An SVM classifier recognizes five yoga poses, while 2D joint angles are compared with reference angles to generate posture similarity scores.

This repository preserves the SVM research prototype, including real-time recognition, posture assessment, similarity scoring, EMA smoothing, experimental Unknown rejection, and video-based evaluation.

## Supported Yoga Poses

- Downward Dog
- Goddess
- Plank
- Tree
- Warrior II

## Features

- Human pose estimation using MediaPipe Pose Landmarker Full
- Five-class yoga pose recognition using SVM
- 17 selected landmarks with 68-dimensional classification features
- Real-time webcam recognition
- Visualization of 17 or 33 detected landmarks
- Ten-joint angle comparison
- Mean absolute angle error calculation
- Posture similarity scoring from 0 to 100
- Exponential Moving Average (EMA) score smoothing
- Experimental Unknown rejection using SVM One-vs-One decision margins
- Frame-by-frame video evaluation
- CSV logging of recognition and posture assessment results

## Technologies

- Python
- MediaPipe Pose Landmarker Tasks API (Full)
- OpenCV
- scikit-learn
- Support Vector Machine (RBF kernel)
- NumPy
- Joblib
- uv

## System Pipeline

```text
Webcam / Video Input
        |
        v
MediaPipe Pose Landmarker Full
        |
        v
17 Selected Landmarks
        |
        v
68-Dimensional Feature Vector
        |
        v
StandardScaler + RBF SVM
        |
        v
Yoga Pose Classification
        |
        v
Experimental Unknown Rejection
        |
        +---- Rejected ----> Unknown
        |
      Accepted
        |
        v
Ten-Joint Angle Comparison
        |
        v
Mean Absolute Angle Error
        |
        v
Posture Similarity Score
        |
        v
EMA Smoothing
        |
        v
Real-Time Display / CSV Output
```

## Classification Configuration

| Parameter | Configuration |
|---|---|
| Pose estimation model | MediaPipe Pose Landmarker Full |
| Total detected landmarks | 33 |
| Selected classification landmarks | 17 |
| Landmark indices | 0, 11–16, 23–32 |
| Features per landmark | x, y, z, visibility |
| Total classification features | 68 |
| SVM kernel | RBF |
| C | 1.0 |
| Gamma | scale |
| Feature scaling | StandardScaler |

The 17 selected landmarks are used for classification. Switching between 17 and 33 displayed landmarks does not change the classifier input dimensionality.

## Posture Assessment

The prototype calculates ten joint angles using 2D pixel coordinates:

- Left and right shoulders
- Left and right elbows
- Left and right hips
- Left and right knees
- Left and right ankles

The detected joint angles are compared with the reference angles of the predicted yoga pose.

### Assessment Configuration

| Parameter | Value |
|---|---|
| Angle calculation | 2D pixel coordinates |
| Minimum landmark visibility | 0.5 |
| Minimum valid comparison angles | 3 |
| Maximum comparison angles | 10 |
| Error metric | Mean Absolute Error (MAE) |
| Similarity score range | 0–100 |
| EMA alpha | 0.2 |

An angle is excluded from the comparison when either the detected angle or its corresponding reference angle is unavailable.

At least three valid joint angle comparisons are required to calculate the mean angle error and similarity score.

### Mean Absolute Angle Error

The mean absolute error is calculated over all valid joint angle comparisons:

```math
MAE = \frac{1}{n}\sum_{i=1}^{n}
\left|\theta_i-\theta_i^{ref}\right|
```

where:

- `n` is the number of valid angle comparisons.
- `θ` is the detected joint angle.
- `θ_ref` is the corresponding reference joint angle.

### Posture Similarity Score

The mean angle error is converted into a similarity score:

```math
Similarity = 100 \times \left(1-\frac{MAE}{180}\right)
```

The resulting score is clipped to the range of 0 to 100.

A smaller mean angle error produces a higher similarity score.

This score represents geometric similarity to the reference joint angles. It is not a clinically or professionally validated measure of yoga posture correctness.

### EMA Smoothing

Exponential Moving Average (EMA) is applied to reduce frame-to-frame fluctuations in the similarity score.

```math
S_t = \alpha s_t + (1-\alpha)S_{t-1}
```

where:

- `s_t` is the current raw similarity score.
- `S_t` is the current smoothed similarity score.
- `α = 0.2`.

The EMA is initialized using the current raw score and reset when:

- The predicted yoga pose changes.
- The prediction is rejected as Unknown.
- No human pose is detected.
- A valid similarity score cannot be calculated.

## Experimental Unknown Rejection

A standard five-class SVM assigns an input to one of its trained classes, even when the input does not represent a supported yoga pose.

To reduce forced classification, this prototype implements an experimental rejection mechanism based on the SVM One-vs-One (OVO) decision function.

The minimum signed OVO margin associated with the predicted class is calculated and compared with a predefined threshold.

| Parameter | Configuration |
|---|---|
| Decision function | One-vs-One (OVO) |
| Rejection metric | Minimum signed OVO margin |
| Rejection threshold | 0.4 |

If the minimum margin is below the threshold, the prediction is rejected and displayed as `Unknown`.

Posture assessment is skipped for rejected predictions.

This mechanism does not introduce an additional trained class. The SVM remains a five-class classifier.

The decision margin is not a classification probability. The rejection threshold is experimental and has not been comprehensively validated using a dedicated dataset of unsupported poses and non-yoga movements.

## Classification Results

The original offline classification experiment used features extracted from the Kaggle yoga pose dataset.

| Metric | SVM Result |
|---|---:|
| Training samples | 1,042 |
| Testing samples | 465 |
| Accuracy | 96.13% |
| Macro F1-score | 0.9605 |

These results represent the original offline five-class classification experiment.

They do not represent real-world webcam accuracy or the performance of the experimental Unknown rejection mechanism.

## Random Forest vs. SVM Comparison

A controlled comparison between Random Forest (RF) and SVM was conducted as part of the senior project.

The comparison used:

- MediaPipe Pose Landmarker Full
- The same 17 selected landmarks and 68-dimensional features
- The same training and testing feature datasets
- The same 1,775-frame test video
- No horizontal mirroring
- Unknown rejection disabled
- Cross-testing on two computers

### Classification Performance

| Metric | Random Forest | SVM |
|---|---:|---:|
| Accuracy | 97.63% | 96.13% |
| Macro F1-score | 0.9756 | 0.9605 |

### Video Processing Performance

| Test Environment | Random Forest FPS | SVM FPS |
|---|---:|---:|
| Computer 1 | 31.60 | 39.93 |
| Computer 2 — Initial RF run | 19.19 | — |
| Computer 2 — Subsequent RF run | 30.34 | 36.49 |

The reported FPS values represent wall-clock video processing throughput rather than classifier-only inference speed.

RF achieved slightly higher classification accuracy, while SVM achieved higher processing throughput in the tested environments.

Based on these results, the team selected RF as the primary classifier for the subsequent development stage, prioritizing classification performance while retaining SVM as an alternative implementation.

Further testing would be required to establish processing stability and real-world recognition performance.

The controlled RF/SVM comparison was conducted with Unknown rejection disabled. Its results should not be confused with those generated by the current video evaluation script, which enables experimental Unknown rejection.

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

```text
mediapipe-pose-evaluation/
    pose_landmarker_full.task
    svm_demo/
    pyproject.toml
```

The MediaPipe model file is not included in this repository.

The trained SVM model and reference angle JSON file are included.

## Run the Demo

Run all commands from the project root.

### Basic SVM Recognition Demo

```powershell
uv run python svm_demo/demo_svm.py
```

### SVM Recognition and Posture Assessment Demo

```powershell
uv run python svm_demo/demo_svm_assessment.py
```

The assessment demo displays:

- Predicted yoga pose or Unknown
- Detected human skeleton
- Current and reference joint angles
- Individual joint angle errors
- Minimum OVO margin
- Number of valid joint angle comparisons
- Mean absolute angle error
- Raw similarity score
- EMA-smoothed similarity score
- Estimated FPS

A connected webcam is required.

The assessment demo uses the Windows DirectShow camera backend.

### Keyboard Controls

| Key | Action |
|---|---|
| Q | Exit the demo |
| V | Toggle between 17 and 33 displayed landmarks |

## Video Evaluation

The video evaluation script processes a recorded video frame by frame and saves recognition and posture assessment results to a CSV file.

The script uses timestamps derived from the source video frame rate and does not apply horizontal mirroring.

Experimental Unknown rejection is enabled.

Run:

```powershell
uv run python svm_demo/evaluate_svm_video.py --video yoga_test_01.mp4
```

The default output location is:

```text
svm_demo/video_results/svm_results.csv
```

A custom output path can also be specified:

```powershell
uv run python svm_demo/evaluate_svm_video.py --video yoga_test_01.mp4 --output svm_demo/video_results/yoga_test_01_svm.csv
```

Replace `yoga_test_01.mp4` with the path to your own video file.

The output directory is created automatically if it does not exist.

### CSV Output

| Column | Description |
|---|---|
| frame | Frame index, starting from 1 |
| timestamp_ms | Source video timestamp in milliseconds |
| prediction | Predicted pose label, Unknown, or No pose detected |
| is_unknown | Whether the SVM prediction was rejected |
| min_ovo_margin | Minimum signed OVO decision margin |
| valid_joints | Number of valid joint angle comparisons |
| mae | Mean absolute angle error in degrees |
| raw_similarity | Raw posture similarity score |
| ema_similarity | EMA-smoothed similarity score |

Unavailable numerical values are written as empty CSV fields.

Unknown predictions and frames without a detected human pose do not receive posture similarity scores.

## Project Structure

```text
yoga-pose-recognition-svm/
├── .gitignore
├── .python-version
├── README.md
├── pyproject.toml
├── uv.lock
├── demo_mediapipe.py
├── src/
│   └── mediapipe_pose_evaluation/
│       └── __init__.py
└── svm_demo/
    ├── angle_utils.py
    ├── build_reference_angles.py
    ├── demo_svm.py
    ├── demo_svm_assessment.py
    ├── demo_svm_backup.py
    ├── evaluate_svm_video.py
    ├── extract_features.py
    ├── train_svm.py
    ├── unknown_utils.py
    ├── reference_angles.json
    └── models/
        └── svm_yoga.joblib
```

## Important Files

| File | Description |
|---|---|
| `demo_mediapipe.py` | Basic MediaPipe pose estimation demo |
| `extract_features.py` | Extracts pose landmark features from images |
| `train_svm.py` | Trains and evaluates the SVM classifier |
| `demo_svm.py` | Basic real-time SVM recognition demo |
| `demo_svm_assessment.py` | Real-time recognition, posture assessment, EMA, and Unknown rejection |
| `angle_utils.py` | Joint angle definitions and calculations |
| `build_reference_angles.py` | Generates reference joint angles |
| `unknown_utils.py` | Experimental OVO margin-based rejection logic |
| `evaluate_svm_video.py` | Frame-by-frame video evaluation and CSV logging |
| `reference_angles.json` | Reference joint angle data |
| `models/svm_yoga.joblib` | Trained SVM classification pipeline |

Files listed without a directory prefix, except `demo_mediapipe.py`, are located under `svm_demo/`.

## Dataset and Data Files

### Dataset Source

The SVM classifier was trained and evaluated using the Yoga Poses Dataset available on Kaggle.

- Dataset: Yoga Poses Dataset
- Source: Kaggle
- Dataset link: [Yoga Poses Dataset](https://www.kaggle.com/datasets/niharika41298/yoga-poses-dataset)

The dataset contains images of five yoga poses:

- Downward Dog
- Goddess
- Plank
- Tree
- Warrior II

After pose landmark extraction, the feature datasets used in the classification experiment contained:

- Training samples: 1,042
- Testing samples: 465
- Features per sample: 68

### Included Files

- Trained SVM model (`svm_demo/models/svm_yoga.joblib`)
- Reference joint angles (`svm_demo/reference_angles.json`)

These files support inference and posture assessment without retraining the classifier.

### Excluded Files

The following files are not included in this repository:

- Original Kaggle image dataset
- Extracted training and testing feature CSV files
- Reference images
- MediaPipe task model
- Local test videos
- Generated video evaluation CSV files

Download the original dataset from the Kaggle link above if you intend to reproduce the feature extraction and model training process.

Please refer to the original dataset page for its license and usage conditions.

Only load Joblib model files from trusted sources.

## Limitations

- The classifier is trained on five supported yoga poses.
- Offline classification accuracy does not guarantee equivalent real-world webcam or video accuracy.
- The experimental Unknown rejection threshold has not been comprehensively validated.
- Joint angles are calculated in 2D and may be affected by camera viewpoint, body orientation, and occlusion.
- The availability of valid joint angle comparisons depends on landmark visibility and reference angle availability.
- The similarity score measures geometric agreement with reference angles rather than professionally validated posture correctness.
- EMA smoothing reduces score fluctuations but may introduce a short response delay.
- Processing speed depends on hardware, system load, and execution conditions.

## Development Status

Completed implementation:

- Five-class SVM yoga pose classification
- Webcam recognition demo
- Ten-joint angle comparison
- Mean absolute angle error calculation
- Posture similarity scoring
- EMA score smoothing
- Experimental Unknown rejection
- Video-based evaluation and CSV logging
- Initial controlled RF/SVM classification and performance comparison

Remaining research limitations:

- Comprehensive Unknown rejection validation
- Ground-truth-based real-world video recognition evaluation
- Further posture assessment validation
- Repeated processing stability tests

The SVM implementation is preserved as a completed research prototype for this development stage.

## Collaboration

This repository represents the SVM development branch of our collaborative senior project.

Following the initial controlled comparison between Random Forest and SVM, the team selected RF as the primary classifier for subsequent system development.

The SVM implementation is retained as a baseline, an alternative classifier, and a record of the recognition and posture assessment methods developed during this stage.