# Webcam Air Drawing

An interactive computer vision application that allows you to draw in the air using your index finger. It uses your webcam to track your hand movements and draws lines on the screen that gradually fade out.

## Features

- Real-time hand tracking using Google's MediaPipe Tasks API.
- Draw lines by moving your index finger.
- Automatically fading strokes (lines disappear after a few seconds).
- Press `c` to clear the canvas.
- Press `q` to quit the application.

## Prerequisites

- Python 3.8+
- A webcam connected to your computer.
- Download the MediaPipe Hand Landmarker model:
  You need the `hand_landmarker.task` file in the project root directory. You can download it from [MediaPipe documentation](https://developers.google.com/mediapipe/solutions/vision/hand_landmarker/index#models).

## Installation

1. Clone or download this repository.
2. (Optional but recommended) Create a virtual environment:
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # On macOS/Linux
   ```
3. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

Run the main script from your terminal:

```bash
python main.py
```

Once the webcam window opens:
- Hold up your hand so the camera can see it.
- Move your index finger to start drawing.
- Press **`c`** on your keyboard to instantly clear all drawn lines.
- Press **`q`** on your keyboard to exit the application.

## Hand Sign Recognition (Machine Learning)

We have upgraded this project to include a complete machine learning pipeline for recognizing custom hand signs.

### 1. Collect Data (`collect_data.py`)
Run the data collection script to gather coordinate datasets from your webcam.
- Press **`s`** to save the current hand sign.
- Press **`n`** to cycle between different labels (e.g. Peace, Rock, Thumbs Up).

### 2. Train the Model (`train_model.py`)
Once your dataset (`gestures.csv`) is populated, run `train_model.py` to train a Random Forest Classifier. It will evaluate the dataset and save the trained model as `gesture_model.pkl`.

### 3. Real-Time Inference (`main.py`)
Run the main application. If a trained model is found, you can press **`m`** on your keyboard to toggle between "Drawing Mode" and "Recognition Mode". In Recognition Mode, the model will classify your signs in real-time and display them on the screen!
