import cv2
import numpy as np
import time
from paddleocr import PaddleOCR
import pyttsx3

# =====================================================
# CONFIG
# =====================================================
CAMERA_INDEX = 0
MIN_CONFIDENCE = 0.6
LINE_Y_THRESHOLD = 30
MIN_WORDS_PER_LINE = 3
MAX_SPEAK_CHARS = 300      # critical for pyttsx3 stability
PAUSE_BETWEEN_PARAS = 0.3

# =====================================================
# INIT OCR
# =====================================================
print("[INIT] Loading PaddleOCR...")
ocr = PaddleOCR(lang="en", use_textline_orientation=True)

spoken_pages = set()

# =====================================================
# BULLETPROOF SPEAK FUNCTION (WINDOWS SAFE)
# =====================================================
def speak_text(text):
    """
    Ultra-stable TTS:
    - New engine per paragraph
    - Chunked text
    - Blocking
    """
    if not text.strip():
        return

    chunks = [
        text[i:i + MAX_SPEAK_CHARS]
        for i in range(0, len(text), MAX_SPEAK_CHARS)
    ]

    for chunk in chunks:
        print("🔊 Speaking:", chunk[:80], "...")

        engine = pyttsx3.init()
        engine.setProperty("rate", 165)
        engine.setProperty("volume", 1.0)

        engine.say(chunk)
        engine.runAndWait()

        engine.stop()
        del engine
        time.sleep(PAUSE_BETWEEN_PARAS)

# =====================================================
# OCR → PARAGRAPHS (LEFT → RIGHT, TOP → BOTTOM)
# =====================================================
def extract_paragraphs(item):
    polys = item["rec_polys"]
    texts = item["rec_texts"]
    scores = item["rec_scores"]

    lines = []
    for text, score, poly in zip(texts, scores, polys):
        if score < MIN_CONFIDENCE:
            continue
        if len(text.split()) < MIN_WORDS_PER_LINE:
            continue

        poly = np.array(poly).astype(int)
        y = np.mean(poly[:, 1])
        x = np.mean(poly[:, 0])
        lines.append((y, x, text))

    # reading order
    lines.sort(key=lambda l: (l[0], l[1]))

    paragraphs = []
    buffer = ""
    last_y = None

    for y, x, text in lines:
        if last_y is None or abs(y - last_y) < LINE_Y_THRESHOLD:
            buffer += " " + text
        else:
            paragraphs.append(buffer.strip())
            buffer = text
        last_y = y

    if buffer.strip():
        paragraphs.append(buffer.strip())

    return paragraphs

# =====================================================
# CAMERA
# =====================================================
cap = cv2.VideoCapture(CAMERA_INDEX)
if not cap.isOpened():
    print("❌ Webcam not accessible")
    exit()

print("\n📖 BOOK OCR MODE")
print("C = Capture | R = Reset | Q = Quit\n")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    display = frame.copy()
    cv2.putText(
        display,
        "Book OCR | C=Capture | R=Reset | Q=Quit",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 255),
        2
    )

    cv2.imshow("Live Book OCR", display)
    key = cv2.waitKey(1) & 0xFF

    # -------------------------------------------------
    # CAPTURE & SPEAK
    # -------------------------------------------------
    if key == ord('c'):
        print("\n📸 Image captured → running OCR...")
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = ocr.predict(rgb)

        if result:
            paragraphs = extract_paragraphs(result[0])
            page_hash = hash("".join(paragraphs))

            if page_hash not in spoken_pages:
                spoken_pages.add(page_hash)

                print(f"[INFO] Speaking {len(paragraphs)} paragraphs\n")

                for para in paragraphs:
                    speak_text(para)

        cv2.imshow("Captured Page", frame)

    # -------------------------------------------------
    # RESET / QUIT
    # -------------------------------------------------
    if key == ord('r'):
        spoken_pages.clear()
        print("[RESET] Memory cleared")

    if key == ord('q'):
        break

# =====================================================
# CLEANUP
# =====================================================
cap.release()
cv2.destroyAllWindows()
