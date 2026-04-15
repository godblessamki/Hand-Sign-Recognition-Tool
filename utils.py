import numpy as np

def normalize_landmarks(hand_landmarks):
    coords = np.array([[lm.x, lm.y] for lm in hand_landmarks])
    
    base_x, base_y = coords[0]
    coords[:, 0] -= base_x
    coords[:, 1] -= base_y
    
    max_val = np.max(np.abs(coords))
    if max_val > 0:
        coords /= max_val
        
    return coords.flatten().tolist()
