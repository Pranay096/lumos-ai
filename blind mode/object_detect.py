import cv2
import threading
import speech_recognition as sr
import requests
import base64
import pyttsx3
import time
from PIL import Image
from io import BytesIO

# =====================================================
# CONFIGURATION
# =====================================================
GEMINI_API_KEY = "AIzaSyCkbXVEhwAl0tahtiriR5B3V1iKyYiRLvk"
SAFETY_CHECK_INTERVAL = 4.0  # Seconds between auto-checks (prevents API lag)

# =====================================================
# GLOBAL STATE
# =====================================================
current_frame = None
is_analyzing = False  # True if user manually asked "Lumos"
lock = threading.Lock()

# specialized state for safety monitor
last_danger_spoken = ""
last_danger_time = 0

# =====================================================
# TEXT TO SPEECH
# =====================================================
def speak_text(text):
    print(f"Lumos says: {text}")
    threading.Thread(target=_speak_implementation, args=(text,), daemon=True).start()

def _speak_implementation(text):
    engine = pyttsx3.init()
    voices = engine.getProperty('voices')
    if len(voices) > 1:
        engine.setProperty('voice', voices[1].id)
    engine.setProperty('rate', 150)
    engine.say(text)
    engine.runAndWait()

# =====================================================
# GEMINI API WRAPPER
# =====================================================
def gemini_vision_request(pil_image, prompt):
    url = f"https://generativelanguage.googleapis.com/v1/models/gemini-2.5-flash:generateContent?key={GEMINI_API_KEY}"
    
    buffer = BytesIO()
    pil_image.save(buffer, format="JPEG")
    image_base64 = base64.b64encode(buffer.getvalue()).decode()

    payload = {
        "contents": [{
            "role": "user",
            "parts": [
                {"text": prompt},
                {"inline_data": {"mime_type": "image/jpeg", "data": image_base64}}
            ]
        }]
    }

    try:
        response = requests.post(url, json=payload, timeout=20)
        if response.status_code != 200:
            return None
        data = response.json()
        if "candidates" in data and data["candidates"]:
            return data["candidates"][0]["content"]["parts"][0]["text"].strip()
    except:
        return None
    return None

# =====================================================
# 1. MANUAL MODE ("Lumos")
# =====================================================
def analyze_full_scene():
    """Triggered by voice command. Gives full detail."""
    global is_analyzing, current_frame
    
    if is_analyzing: return
    is_analyzing = True
    
    with lock:
        if current_frame is None: 
            is_analyzing = False
            return
        frame_rgb = cv2.cvtColor(current_frame, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(frame_rgb)

    speak_text("Scanning surroundings.")
    
    prompt = (
        "You are a guide for a blind person. Describe the scene in front briefly. "
        "Mention people, obstacles, and general context in 2 sentences."
    )
    
    desc = gemini_vision_request(pil_image, prompt)
    if desc: speak_text(desc)
    else: speak_text("I couldn't see clearly.")
    
    is_analyzing = False

# =====================================================
# 2. AUTOMATIC SAFETY MODE (Background Loop)
# =====================================================
def monitor_safety():
    """Runs automatically to detect specific dangers."""
    global current_frame, last_danger_spoken, last_danger_time
    
    print("Safety Monitor Active...")
    
    while True:
        time.sleep(SAFETY_CHECK_INTERVAL)
        
        # Don't interrupt if the user is manually asking "Lumos"
        if is_analyzing:
            continue

        with lock:
            if current_frame is None: continue
            frame_rgb = cv2.cvtColor(current_frame, cv2.COLOR_BGR2RGB)
            pil_image = Image.fromarray(frame_rgb)

        # STRICT prompt for speed and accuracy
        prompt = (
            "Analyze this image for IMMEDIATE dangers to a blind walker. "
            "Check for: Stairs (up/down), Potholes, Open/Closed Doors, Walls directly ahead, "
            "Red Traffic Light, Green Traffic Light, Construction. "
            "If SAFE, output exactly 'SAFE'. "
            "If DANGER, output ONLY the danger name (e.g. 'Stairs Down', 'Red Light'). "
            "Do not write sentences."
        )

        result = gemini_vision_request(pil_image, prompt)
        
        if result and "SAFE" not in result:
            # Clean up result (remove punctuation)
            danger = result.replace(".", "").strip()
            
            # SPAM FILTER: Don't repeat the same warning immediately
            # Reset warning if 10 seconds have passed or it's a NEW danger
            if (danger != last_danger_spoken) or (time.time() - last_danger_time > 10):
                print(f"⚠️ DANGER DETECTED: {danger}")
                speak_text(f"Warning. {danger}")
                last_danger_spoken = danger
                last_danger_time = time.time()
        else:
            # If safe, we slowly clear the memory so we can warn again later
            if time.time() - last_danger_time > 15:
                last_danger_spoken = ""

# =====================================================
# LISTENER THREAD
# =====================================================
def listen_for_keyword():
    recognizer = sr.Recognizer()
    microphone = sr.Microphone()
    
    with microphone as source:
        recognizer.adjust_for_ambient_noise(source)
    
    while True:
        try:
            with microphone as source:
                audio = recognizer.listen(source, timeout=5, phrase_time_limit=5)
            text = recognizer.recognize_google(audio).lower()
            
            if "lumos" in text:
                threading.Thread(target=analyze_full_scene, daemon=True).start()
                
        except:
            pass

# =====================================================
# MAIN
# =====================================================
if __name__ == "__main__":
    # 1. Start Voice Listener
    threading.Thread(target=listen_for_keyword, daemon=True).start()
    
    # 2. Start Automatic Safety Monitor
    threading.Thread(target=monitor_safety, daemon=True).start()

    cap = cv2.VideoCapture(0)
    print("System Ready.")
    print("- Say 'Lumos' for full description.")
    print("- Automatic Safety Warnings are ACTIVE.")

    while True:
        ret, frame = cap.read()
        if not ret: break

        with lock:
            current_frame = frame.copy()

        # UI Feedback
        if is_analyzing:
            color = (0, 255, 0) # Green for Manual
            status = "LUMOS LISTENING"
        else:
            color = (0, 0, 255) # Red for Auto-Safety
            status = "SAFETY GUARD ACTIVE"

        cv2.putText(frame, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        cv2.imshow("Lumos Vision", frame)

        if cv2.waitKey(1) & 0xFF == 27:
            break

    cap.release()
    cv2.destroyAllWindows()