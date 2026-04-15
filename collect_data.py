import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import time
import csv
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
    cap = cv2.VideoCapture(0)

    labels = ['Peace', 'Rock', 'Paper', 'Scissors', 'Thumbs Up']
    current_label_idx = 0
    
    last_timestamp_ms = 0
    csv_file = 'gestures.csv'
    
    counts = {label: 0 for label in labels}
    
    if os.path.exists(csv_file):
        with open(csv_file, 'r', newline='') as f:
            reader = csv.reader(f)
            for row in reader:
                if row and row[0] in counts:
                    counts[row[0]] += 1
                    
    print("Starting Data Collection...")
    print("Press 's' to save the current hand sign.")
    print("Press 'n' to switch to the next label.")
    print("Press 'q' to quit.")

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
        
        current_label = labels[current_label_idx]
        
        cv2.putText(frame, f"Label: {current_label}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
        cv2.putText(frame, f"Count: {counts[current_label]}", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
        cv2.putText(frame, "'n': Next Label | 's': Save | 'q': Quit", (10, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        
        key = cv2.waitKey(1) & 0xFF
        
        if key == ord('q'):
            break
        elif key == ord('n'):
            current_label_idx = (current_label_idx + 1) % len(labels)
            
        if result.hand_landmarks:
            for hand_landmarks in result.hand_landmarks:
                for lm in hand_landmarks:
                    cx, cy = int(lm.x * w), int(lm.y * h)
                    cv2.circle(frame, (cx, cy), 5, (0, 255, 0), cv2.FILLED)
                    
                if key == ord('s'):
                    features = normalize_landmarks(hand_landmarks)
                    
                    with open(csv_file, 'a', newline='') as f:
                        writer = csv.writer(f)
                        row_data = [current_label] + features
                        writer.writerow(row_data)
                    
                    counts[current_label] += 1
                    print(f"Saved gesture '{current_label}'")
                    
                    cv2.rectangle(frame, (0,0), (w,h), (0,255,0), 10)

        cv2.imshow('Data Collection', frame)
            
    cap.release()
    cv2.destroyAllWindows()
    landmarker.close()

if __name__ == "__main__":
    main()
