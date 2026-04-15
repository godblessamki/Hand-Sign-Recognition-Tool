import csv
import numpy as np
import pickle
import os
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

def main():
    csv_file = 'gestures.csv'
    model_file = 'gesture_model.pkl'
    
    if not os.path.exists(csv_file):
        print(f"Error: Dataset {csv_file} not found.")
        print("Please run collect_data.py first to gather training data.")
        return

    X = []
    y = []

    print("Loading dataset...")
    with open(csv_file, 'r') as f:
        reader = csv.reader(f)
        for row in reader:
            if not row:
                continue
            label = row[0]
            features = [float(val) for val in row[1:]]
            y.append(label)
            X.append(features)

    X = np.array(X)
    y = np.array(y)
    
    if len(X) == 0:
        print("Dataset is empty. Please collect data first.")
        return

    print(f"Loaded {len(X)} samples across {len(set(y))} classes: {set(y)}")

    try:
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    except ValueError:
        print("Warning: Not enough samples per class to stratify. Falling back to random split.")
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    print(f"Training on {len(X_train)} samples, testing on {len(X_test)} samples.")
    
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    
    print("Training model...")
    model.fit(X_train, y_train)
    
    print("Evaluating model...")
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    
    print(f"\nAccuracy: {accuracy * 100:.2f}%")
    print("\nClassification Report:")
    
    try:
        print(classification_report(y_test, y_pred, zero_division=0))
    except Exception as e:
        print(f"Could not generate classification report: {e}")
    
    print(f"\nSaving model to {model_file}...")
    with open(model_file, 'wb') as f:
        pickle.dump(model, f)
        
    print("Done! You can now run main.py to use Recognition Mode.")

if __name__ == "__main__":
    main()
