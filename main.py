import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import time
from collections import deque
import numpy as np
import pickle
import os
from utils import normalize_landmarks

def main():
    base_options = python.BaseOptions(model_asset_path='hand_landmarker.task')
    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        num_hands=1,
        min_hand_detection_confidence=0.7,
        min_hand_presence_confidence=0.7,
        min_tracking_confidence=0.7,
        running_mode=vision.RunningMode.VIDEO
    )
    
    landmarker = vision.HandLandmarker.create_from_options(options)

    model_file = 'gesture_model.pkl'
    gesture_model = None
    if os.path.exists(model_file):
        print(f"Loading gesture model from {model_file}...")
        with open(model_file, 'rb') as f:
            gesture_model = pickle.load(f)
    else:
        print("No gesture model found. Recognition Mode will be disabled.")
        print("Run collect_data.py and then train_model.py to enable it.")

    mode = 'DRAWING' if not gesture_model else 'RECOGNITION'

    cap = cv2.VideoCapture(0)

    points_queue = deque()
    
    fade_duration = 3.0

    print("Starting Main App...")
    print("Press 'm' to toggle between DRAWING and RECOGNITION modes.")
    print("Press 'q' to quit.")
    print("Press 'c' to clear the drawing canvas.")

    last_timestamp_ms = 0

    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            print("Failed to read from webcam.")
            break
            
        frame = cv2.flip(frame, 1)
        h, w, c = frame.shape
        
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        
        frame_timestamp_ms = int(time.time() * 1000)
        if frame_timestamp_ms <= last_timestamp_ms:
            frame_timestamp_ms = last_timestamp_ms + 1
        last_timestamp_ms = frame_timestamp_ms

        result = landmarker.detect_for_video(mp_image, frame_timestamp_ms)
        
        current_time = time.time()
        
        predicted_gesture = None
        
        if result.hand_landmarks:
            for hand_landmarks in result.hand_landmarks:
                if mode == 'DRAWING':
                    index_tip = hand_landmarks[8]
                    cx, cy = int(index_tip.x * w), int(index_tip.y * h)
                    points_queue.append((cx, cy, current_time))
                    cv2.circle(frame, (cx, cy), 10, (255, 0, 255), cv2.FILLED)
                    
                elif mode == 'RECOGNITION' and gesture_model is not None:
                    for lm in hand_landmarks:
                        cx, cy = int(lm.x * w), int(lm.y * h)
                        cv2.circle(frame, (cx, cy), 5, (0, 255, 0), cv2.FILLED)
                        
                    features = normalize_landmarks(hand_landmarks)
                    prediction = gesture_model.predict([features])[0]
                    predicted_gesture = prediction
        else:
            if mode == 'DRAWING':
                if len(points_queue) > 0 and points_queue[-1][0] is not None:
                    points_queue.append((None, None, current_time))
                    
        mask = np.zeros_like(frame)

        if mode == 'DRAWING':
            while points_queue and current_time - points_queue[0][2] > fade_duration:
                points_queue.popleft()
                
            for i in range(1, len(points_queue)):
                pt1 = points_queue[i-1]
                pt2 = points_queue[i]
                
                if pt1[0] is not None and pt2[0] is not None:
                    age = current_time - pt2[2]
                    alpha = max(0, 1.0 - (age / fade_duration))
                    color = (int(255 * alpha), int(255 * alpha), 0)
                    thickness = 6
                    cv2.line(mask, (pt1[0], pt1[1]), (pt2[0], pt2[1]), color, thickness)
                    
        output_frame = cv2.add(frame, mask)
        
        cv2.putText(output_frame, f"Mode: {mode}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        if mode == 'RECOGNITION' and predicted_gesture:
            cv2.putText(output_frame, f"Gesture: {predicted_gesture}", (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 3)

        cv2.imshow('Webcam App', output_frame)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('c'):
            points_queue.clear()
        elif key == ord('m'):
            if gesture_model is not None:
                mode = 'DRAWING' if mode == 'RECOGNITION' else 'RECOGNITION'
            else:
                print("Cannot switch to RECOGNITION mode. Train a model first!")
            
    cap.release()
    cv2.destroyAllWindows()
    landmarker.close()

if __name__ == "__main__":
    main()
