import cv2
import mediapipe as mp
import numpy as np
import time
import pyttsx3
import threading
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# Constants
SALUTE_FOREHEAD_THRESHOLD = 0.15 
STATE_TIMEOUT = 2.0 

class TextToSpeech:
    def __init__(self):
        self.engine = pyttsx3.init()
        self.lock = threading.Lock()
    
    def say(self, text):
        def _speak():
            with self.lock:
                self.engine.say(text)
                self.engine.runAndWait()
        threading.Thread(target=_speak).start()

tts = TextToSpeech() 

class GestureRecognizer:
    def __init__(self):
        self.state = "IDLE"
        self.last_state_time = time.time()
        self.detected_gesture = None
        self.gesture_display_time = 0
        
        self.gm_stage = 0 
        self.nice_stage = 0 

    def _reset_state(self):
        if time.time() - self.last_state_time > STATE_TIMEOUT:
            self.gm_stage = 0
            self.nice_stage = 0
            self.state = "IDLE"

    def update(self, landmarks_list, img_shape):
        """
        landmarks_list: List of NormalizedLandmark objects (one list per hand)
        """
        self._reset_state()
        
        if not landmarks_list:
            return None

        # Landmarks: 0=wrist, 4=thumb_tip, 8=index_tip, 12=middle_tip, 20=pinky_tip
        
        # 1. Detect Hello (Salute)
        for landmarks in landmarks_list:
            # landmarks is a list of NormalizedLandmark with x, y, z
            wrist = landmarks[0]
            index_tip = landmarks[8]
            middle_base = landmarks[9]
            middle_tip = landmarks[12]

            # Heuristic: Hand high up (y < 0.35) and fingers vertical-ish
            if index_tip.y < 0.35 and abs(index_tip.x - wrist.x) < 0.2:
                 if middle_tip.y < middle_base.y: # Middle finger up
                     self.detected_gesture = "Hello"
                     if time.time() - self.gesture_display_time > 2.0: # Debounce
                        tts.say("Hello")
                     self.gesture_display_time = time.time()
                     return "Hello"

        # Multi-hand gestures
        if len(landmarks_list) == 2:
            h1 = landmarks_list[0]
            h2 = landmarks_list[1]
            
            # Distance between wrists
            dist = np.linalg.norm(np.array([h1[0].x, h1[0].y]) - np.array([h2[0].x, h2[0].y]))
            
            # --- Nice to meet you ---
            if dist < 0.15: # Slide start
                if self.nice_stage == 0:
                   self.nice_stage = 1
                   self.last_state_time = time.time()
            
            ind1 = np.array([h1[8].x, h1[8].y])
            ind2 = np.array([h2[8].x, h2[8].y])
            ind_dist = np.linalg.norm(ind1 - ind2)
            
            if self.nice_stage == 1 and ind_dist < 0.1: # Fingers meet
                self.nice_stage = 2
                self.last_state_time = time.time()
                
            if self.nice_stage == 2: # Point (transitioned)
                # Simplified check for just reaching this stage + timeout or generic pose
                self.nice_stage = 0
                self.detected_gesture = "Nice to Meet You"
                tts.say("Nice to Meet You")
                self.gesture_display_time = time.time()
                return "Nice to Meet You"

            # --- Good Morning ---
            # Chin Check (One hand approx center y 0.3-0.6)
            for h in [h1, h2]:
                if 0.3 < h[0].y < 0.6 and 0.4 < h[0].x < 0.6:
                    if self.gm_stage == 0:
                        self.gm_stage = 1
                        self.last_state_time = time.time()
            
            if self.gm_stage == 1 and dist < 0.15: # Palm meet
                self.gm_stage = 2
                self.last_state_time = time.time()
            
            if self.gm_stage == 2: # Rise
                 if h1[0].y < h2[0].y - 0.2 or h2[0].y < h1[0].y - 0.2:
                     self.gm_stage = 0
                     self.detected_gesture = "Good Morning"
                     tts.say("Good Morning")
                     self.gesture_display_time = time.time()
                     return "Good Morning"

        return None

def main():
    base_options = python.BaseOptions(model_asset_path='hand_landmarker.task')
    options = vision.HandLandmarkerOptions(base_options=base_options, num_hands=2)
    detector = vision.HandLandmarker.create_from_options(options)

    cap = cv2.VideoCapture(0)
    recognizer = GestureRecognizer()

    # For drawing, we still need mp_drawing if available, or we draw manually.
    # Since mediapipe module (legacy) is broken, `mp.solutions.drawing_utils` might be gone.
    # We will draw simple circles manually using opencv.
    
    while cap.isOpened():
        success, image = cap.read()
        if not success:
            continue

        image = cv2.flip(image, 1)
        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Create MP Image
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_image)
        
        # Detect
        detection_result = detector.detect(mp_image)
        
        gesture_name = ""
        
        if detection_result.hand_landmarks:
            for hand_landmarks in detection_result.hand_landmarks:
                # Draw landmarks manually
                for lm in hand_landmarks:
                    x = int(lm.x * image.shape[1])
                    y = int(lm.y * image.shape[0])
                    cv2.circle(image, (x, y), 5, (0, 255, 0), -1)
            
            gesture_name = recognizer.update(detection_result.hand_landmarks, image.shape)
        
        if recognizer.detected_gesture and (time.time() - recognizer.gesture_display_time < 2.0):
             cv2.putText(image, recognizer.detected_gesture, (50, 50), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2, cv2.LINE_AA)

        cv2.imshow('Gesture Recognition', image)
        if cv2.waitKey(5) & 0xFF == 27:
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
