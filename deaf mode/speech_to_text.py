import cv2
import speech_recognition as sr
import threading

# Global variable to store the recognized text
recognized_text = "Listening..."
running = True

def recognize_speech():
    global recognized_text, running
    recognizer = sr.Recognizer()
    microphone = sr.Microphone()

    with microphone as source:
        recognizer.adjust_for_ambient_noise(source)

    while running:
        try:
            with microphone as source:
                # Listen for audio without blocking the video loop for too long
                # We use a short timeout to check 'running' flag frequently if needed,
                # but listen_in_background is often better. 
                # Here we stick to simple blocking listen with a thread.
                print("Listening...")
                audio = recognizer.listen(source, timeout=5, phrase_time_limit=10)
                
                print("Recognizing...")
                text = recognizer.recognize_google(audio)
                recognized_text = f"You said: {text}"
                print(recognized_text)

        except sr.WaitTimeoutError:
            pass # Just continue listening
        except sr.UnknownValueError:
            recognized_text = "Could not understand audio"
        except sr.RequestError as e:
            recognized_text = f"Error: {e}"
        except Exception as e:
            print(f"Error in speech recognition: {e}")

def main():
    global running
    
    # Start the speech recognition thread
    speech_thread = threading.Thread(target=recognize_speech)
    speech_thread.daemon = True
    speech_thread.start()

    # Initialize webcam
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Cannot open webcam")
        return

    # Set window properties
    cv2.namedWindow('Webcam Speech to Text', cv2.WINDOW_NORMAL)

    print("Press 'q' to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Can't receive frame (stream end?). Exiting ...")
            break

        # Define font and position
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 1
        font_color = (255, 255, 255) # White
        thickness = 2
        line_type = cv2.LINE_AA

        # Get text size to center it or place it nicely
        text_size = cv2.getTextSize(recognized_text, font, font_scale, thickness)[0]
        text_x = 50
        text_y = frame.shape[0] - 50 # Bottom of the screen

        # Draw a black background rectangle for better visibility
        cv2.rectangle(frame, (text_x - 10, text_y - text_size[1] - 10), 
                      (text_x + text_size[0] + 10, text_y + 10), (0, 0, 0), -1)

        # Put the text on the frame
        cv2.putText(frame, recognized_text, (text_x, text_y), font, font_scale, font_color, thickness, line_type)

        # Display the resulting frame
        cv2.imshow('Webcam Speech to Text', frame)

        # Exit on 'q'
        if cv2.waitKey(1) == ord('q'):
            running = False
            break

    # When everything done, release the capture
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
