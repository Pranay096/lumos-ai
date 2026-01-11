import cv2
import numpy as np
import os
import HandTrackingModule as htm
from tensorflow.keras.models import load_model
import keyboard
import pygame
import time
import requests
import base64
import json
import pyttsx3
from threading import Thread

def recognize_with_gemini(canvas_image, api_key, is_full_word=False):
    """Use Gemini Vision API via HTTP requests to recognize text from the canvas"""
    try:
        # Skip if image is too small or empty
        if canvas_image is None or canvas_image.size == 0:
            return ""
        
        # Convert canvas to RGB if needed (OpenCV uses BGR)
        if len(canvas_image.shape) == 3 and canvas_image.shape[2] == 3:
            rgb_image = cv2.cvtColor(canvas_image, cv2.COLOR_BGR2RGB)
        else:
            # If grayscale, convert to RGB
            if len(canvas_image.shape) == 2:
                rgb_image = cv2.cvtColor(canvas_image, cv2.COLOR_GRAY2RGB)
            else:
                rgb_image = canvas_image
        
        # Resize if too large (Gemini has size limits) but keep aspect ratio
        height, width = rgb_image.shape[:2]
        max_dimension = 2048
        if width > max_dimension or height > max_dimension:
            scale = min(max_dimension/width, max_dimension/height)
            new_width = int(width * scale)
            new_height = int(height * scale)
            rgb_image = cv2.resize(rgb_image, (new_width, new_height), interpolation=cv2.INTER_AREA)
        
        # Encode image to base64
        _, buffer = cv2.imencode('.png', rgb_image)
        image_base64 = base64.b64encode(buffer).decode('utf-8')
        
        # Prepare the API request for Gemini 2.0 Flash Exp
        # If this model is not available, try: gemini-1.5-flash or gemini-1.5-pro-vision
        model_name = "gemini-2.0-flash-exp"
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent?key={api_key}"
        
        # Different prompts for single letter vs full word recognition
        if is_full_word:
            prompt = """Look at this handwritten word or text in the image. 
            Identify and return ONLY the complete word(s) you see. 
            Return the word(s) as a single continuous text string without spaces between letters within a word.
            If you see multiple words, separate them with a single space.
            Return only the recognized text, nothing else. No explanations, no descriptions."""
        else:
            prompt = """Look at this handwritten character in the image. 
            Identify and return ONLY the single letter or digit you see. 
            Return just one character - either a lowercase letter (a-z) or a digit (0-9).
            If uncertain, return your best guess. Return only the character, nothing else."""
        
        headers = {
            'Content-Type': 'application/json',
        }
        
        payload = {
            "contents": [{
                "parts": [
                    {"text": prompt},
                    {
                        "inline_data": {
                            "mime_type": "image/png",
                            "data": image_base64
                        }
                    }
                ]
            }],
            "generationConfig": {
                "temperature": 0.1,  # Lower temperature for more consistent results
                "maxOutputTokens": 50
            }
        }
        
        # Make the API request
        response = requests.post(url, headers=headers, json=payload, timeout=15)
        
        if response.status_code == 200:
            result = response.json()
            if 'candidates' in result and len(result['candidates']) > 0:
                if 'content' in result['candidates'][0]:
                    if 'parts' in result['candidates'][0]['content']:
                        recognized_text = result['candidates'][0]['content']['parts'][0].get('text', '').strip().lower()
                        
                        # Clean up the response - take only alphanumeric characters and spaces
                        if is_full_word:
                            # For full words, allow spaces between words
                            recognized_text = ''.join(c for c in recognized_text if c.isalnum() or c.isspace())
                            recognized_text = ' '.join(recognized_text.split())  # Normalize spaces
                        else:
                            # For single characters, no spaces
                            recognized_text = ''.join(c for c in recognized_text if c.isalnum())
                        
                        return recognized_text
        else:
            # Try with gemini-1.5-flash as fallback
            if "gemini-2.0" in model_name:
                print(f"Gemini 2.0 not available, trying 1.5-flash...")
                model_name = "gemini-1.5-flash"
                url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent?key={api_key}"
                response = requests.post(url, headers=headers, json=payload, timeout=15)
                if response.status_code == 200:
                    result = response.json()
                    if 'candidates' in result and len(result['candidates']) > 0:
                        if 'content' in result['candidates'][0]:
                            if 'parts' in result['candidates'][0]['content']:
                                recognized_text = result['candidates'][0]['content']['parts'][0].get('text', '').strip().lower()
                                if is_full_word:
                                    recognized_text = ''.join(c for c in recognized_text if c.isalnum() or c.isspace())
                                    recognized_text = ' '.join(recognized_text.split())
                                else:
                                    recognized_text = ''.join(c for c in recognized_text if c.isalnum())
                                return recognized_text
            else:
                print(f"Gemini API error: Status {response.status_code}, Response: {response.text[:200]}")
                return ""
            
    except requests.exceptions.Timeout:
        print("Gemini API request timed out")
        return ""
    except Exception as e:
        print(f"Gemini Vision error: {e}")
        import traceback
        traceback.print_exc()
        return ""

def speak_text(text, tts_engine):
    """Speak the given text using text-to-speech"""
    try:
        if text and len(text.strip()) > 0:
            print(f"Speaking: {text}")
            tts_engine.say(text)
            tts_engine.runAndWait()
    except Exception as e:
        print(f"Text-to-speech error: {e}")

def main():
    ############## Color Attributes ###############
    WHITE = (255, 255, 255)
    BLACK = (0,0,0)
    RED = (0,0,255)
    YELLOW = (0,255,255)
    GREEN = (0,255,0)
    BACKGROUND = (255,255,255)
    FORGROUND = (0,255,0)
    BORDER = (0,255,0)
    lastdrawColor = (0,0,1)
    drawColor = (0,0,255)
    BOUNDRYINC = 5

    ############## CV2 Attributes ###############
    cap = cv2.VideoCapture(0)
    width, height = 1280, 720
    cap.set(3, width)          #640, 1280
    cap.set(4, height)         #480, 720
    imgCanvas = np.zeros((height,width,3), np.uint8)


    ############## PyGame Attributes ###############
    pygame.init()
    FONT = pygame.font.SysFont('freesansbold.tff', 18)
    DISPLAYSURF = pygame.display.set_mode((width, height),flags=pygame.HIDDEN)
    pygame.display.set_caption("Digit Board")
    number_xcord = []
    number_ycord = []

    ############## Header Files Attributes ###############
    folderPath = "Header"
    myList = os.listdir(folderPath)
    overlayList = []

    for imPath in myList:
        image = cv2.imread(f'{folderPath}/{imPath}')
        overlayList.append(image)
    header = overlayList[0]

    ############## Predication Model Attributes ###############
    label=""
    PREDICT = "alpha"  # Always start in alphabet recognition mode
    AlphaMODEL = load_model("bModel.h5")
    NumMODEL = load_model("bestmodel.h5")
    AlphaLABELS = { 0: 'a', 1: 'b', 2: 'c', 3: 'd', 4: 'e', 5: 'f', 6: 'g', 7: 'h', 8: 'i', 9: 'j',
    10: 'k', 11: 'l', 12: 'm', 13: 'n', 14: 'o', 15: 'p', 16: 'q', 17: 'r', 18: 's', 19: 't',
    20: 'u', 21: 'v', 22: 'w', 23: 'x', 24: 'y', 25: 'z', 26: ''}
    NumLABELS = {0:'0', 1: '1',
    2: '2', 3: '3',
    4: '4', 5: '5',
    6: '6', 7: '7',
    8: '8', 9: '9'}
    rect_min_x, rect_max_x = 0,0
    rect_min_y, rect_max_y = 0,0

    ############## HandDetection Attributes ###############
    detector = htm.handDetector(detectionCon=0.85)
    xp , yp = 0, 0
    brushThickness = 15
    eraserThickness = 30
    modeValue = "ALPHABATES"  # Start in alphabet recognition mode
    modeColor = GREEN

    ############## Gemini Vision API Setup ###############
    GEMINI_API_KEY = "AIzaSyD_IxWvX-4L952PxkicJbnFN1cxjJblSpw"
    
    ############## Text-to-Speech Setup ###############
    tts_engine = pyttsx3.init()
    tts_engine.setProperty('rate', 150)  # Speed of speech
    tts_engine.setProperty('volume', 1.0)  # Volume level
    
    ############## Word Tracking ###############
    written_word = []  # List to store recognized letters
    letter_positions = []  # List to store (label, x, y, rect) for each letter for deletion
    space_pressed = False
    last_space_time = 0
    last_delete_time = 0
    last_deleted_label = ""  # Track last deleted letter for feedback
    
    print("Starting webcam...")
    print("Recognition Mode: ALWAYS ON (Alphabet Recognition)")
    print("Press 'q' to quit")
    print("Press 'A' for Alphabet Recognition Mode")
    print("Press 'N' for Digit Recognition Mode")
    print("Press 'SPACEBAR' to recognize full word and speak it")
    print("Press 'BACKSPACE' or 'D' to delete last recognized letter")

    while True:
        SUCCESS, img = cap.read()
        if not SUCCESS:
            print("Failed to read from webcam")
            break
            
        img = cv2.flip(img,1)

        img = detector.findHands(img)
        lmList = detector.findPosition(img, draw=False)
        cv2.putText(img,"Press A for Alphabate Recognisition Mode ",(0,145),3,0.5,(255,255,0),1,cv2.LINE_AA)
        cv2.putText(img,"Press N for Digit Recognisition Mode ",(0,162),3,0.5,(255,255,0),1,cv2.LINE_AA)
        cv2.putText(img,"Press SPACEBAR to recognize and speak word ",(0,179),3,0.5,(255,255,0),1,cv2.LINE_AA)
        cv2.putText(img,"Press BACKSPACE/D to delete last letter ",(0,196),3,0.5,(255,255,0),1,cv2.LINE_AA)
        cv2.putText(img,f'{"RECOGNISITION: "}{modeValue}',(0,213),3,0.6,modeColor,2,cv2.LINE_AA)
        if len(written_word) > 0:
            current_text = ''.join(written_word)
            cv2.putText(img,f'Current letters: {current_text}',(0,230),3,0.5,(0,255,255),1,cv2.LINE_AA)
        
        # Show deletion feedback
        if last_deleted_label and time.time() - last_delete_time < 2.0:
            cv2.putText(img,f'Deleted: {last_deleted_label}',(0,247),3,0.5,(0,0,255),1,cv2.LINE_AA)

        if keyboard.is_pressed('a'):
            if PREDICT!="alpha":
                PREDICT = "alpha"
                modeValue, modeColor = "ALPHABATES", GREEN
                time.sleep(0.3)
        
        if keyboard.is_pressed('n'):
            if PREDICT!="num":
                PREDICT = "num"
                modeValue, modeColor = "NUMBER", YELLOW
                time.sleep(0.3)
        
        # Check for delete key (backspace or 'd') to delete last letter
        if (keyboard.is_pressed('backspace') or keyboard.is_pressed('d')) and time.time() - last_delete_time > 0.5:
            last_delete_time = time.time()
            if len(written_word) > 0 and len(letter_positions) > 0:
                deleted_letter = written_word.pop()  # Remove last letter from word list
                deleted_pos = letter_positions.pop()  # Remove last position info
                last_deleted_label = deleted_letter
                
                # Clear the deleted letter from canvas
                # Clear the label background rectangle
                rect_x1, rect_y1, rect_x2, rect_y2 = deleted_pos['rect']
                cv2.rectangle(imgCanvas, (rect_x1, rect_y1), (rect_x2, rect_y2), (0, 0, 0), -1)
                
                # Clear the border rectangle
                border_x1, border_y1, border_x2, border_y2 = deleted_pos['border_rect']
                cv2.rectangle(imgCanvas, (border_x1, border_y1), (border_x2, border_y2), (0, 0, 0), -1)
                
                # Also clear from pygame surface
                pygame.draw.rect(DISPLAYSURF, BLACK, (border_x1, border_y1, border_x2 - border_x1, border_y2 - border_y1))
                
                print(f"Deleted letter: {deleted_letter}. Remaining: {''.join(written_word)}")
                
                time.sleep(0.2)  # Small delay to prevent rapid deletions
        
        # Check for spacebar to recognize and speak full word
        if keyboard.is_pressed('space') and time.time() - last_space_time > 1.5:
            last_space_time = time.time()
            space_pressed = True
            
            # Get the full canvas with text - create a better version for recognition
            canvas_copy = imgCanvas.copy()
            
            # Preprocess canvas for better recognition
            # Convert to grayscale and enhance contrast
            if len(canvas_copy.shape) == 3:
                gray_canvas = cv2.cvtColor(canvas_copy, cv2.COLOR_BGR2GRAY)
            else:
                gray_canvas = canvas_copy
            
            # Create white background with black text (better for OCR)
            # Invert: white background, black text
            _, thresh = cv2.threshold(gray_canvas, 10, 255, cv2.THRESH_BINARY_INV)
            canvas_for_recognition = cv2.cvtColor(thresh, cv2.COLOR_GRAY2BGR)
            
            # Try Gemini Vision on the full canvas (full word mode)
            print("\nRecognizing full word with Gemini Vision...")
            full_word = recognize_with_gemini(canvas_for_recognition, GEMINI_API_KEY, is_full_word=True)
            
            # If Gemini didn't work, try original canvas
            if not full_word or len(full_word.strip()) == 0:
                print("Trying original canvas...")
                full_word = recognize_with_gemini(canvas_copy, GEMINI_API_KEY, is_full_word=True)
            
            if full_word and len(full_word.strip()) > 0:
                # Clean the word - remove extra spaces and keep only alphanumeric
                full_word = ''.join(c for c in full_word if c.isalnum() or c.isspace())
                full_word = full_word.strip().lower()
                print(f"Full word recognized: {full_word}")
                
                # Display the word on canvas
                cv2.rectangle(imgCanvas, (50, height - 100), (600, height - 20), (0, 0, 0), -1)
                cv2.putText(imgCanvas, f"Word: {full_word}", (60, height - 40), cv2.FONT_HERSHEY_SIMPLEX, 1.5, FORGROUND, 2, cv2.LINE_AA)
                
                # Speak the word in a separate thread
                if full_word:
                    Thread(target=speak_text, args=(full_word, tts_engine), daemon=True).start()
                
                # Clear word list and positions after speaking
                written_word = []
                letter_positions = []
                cv2.imshow("Image", img)  # Update display
                time.sleep(2)
            elif len(written_word) > 0:
                # Fallback: combine letters from written_word
                combined_word = ''.join(written_word).lower()
                print(f"Combined word from letters: {combined_word}")
                cv2.rectangle(imgCanvas, (50, height - 100), (600, height - 20), (0, 0, 0), -1)
                cv2.putText(imgCanvas, f"Word: {combined_word}", (60, height - 40), cv2.FONT_HERSHEY_SIMPLEX, 1.5, FORGROUND, 2, cv2.LINE_AA)
                if combined_word:
                    Thread(target=speak_text, args=(combined_word, tts_engine), daemon=True).start()
                written_word = []
                letter_positions = []  # Clear positions
                cv2.imshow("Image", img)  # Update display
                time.sleep(2)
            else:
                print("No word detected. Please write something first.")
                time.sleep(0.5)
            
        # Check for 'q' to quit
        if keyboard.is_pressed('q'):
            print("Quitting...")
            break

        if len(lmList)>0:

            x1,y1 = lmList[8][1:]
            x2,y2 = lmList[12][1:]

            fingers = detector.fingersUp()
            # print(fingers)

            if fingers[1] and fingers[2]:

                #add

                number_xcord = sorted(number_xcord)
                number_ycord = sorted(number_ycord)

                # Always recognize when drawing (recognition is always on)
                if(len(number_xcord) > 0 and len(number_ycord) > 0):
                    if drawColor!=(0,0,0) and lastdrawColor != (0,0,0):
                        rect_min_x, rect_max_x = max(number_xcord[0]-BOUNDRYINC, 0), min(width, number_xcord[-1]+BOUNDRYINC)
                        rect_min_y, rect_max_y = max(0, number_ycord[0]-BOUNDRYINC), min(number_ycord[-1]+BOUNDRYINC, height)
                        
                        # Extract the drawn character region
                        img_arr = np.array(pygame.PixelArray(DISPLAYSURF))[rect_min_x:rect_max_x,rect_min_y:rect_max_y].T.astype(np.float32) 
                        
                        # Get character from canvas for Gemini Vision
                        char_image = imgCanvas[rect_min_y:rect_max_y, rect_min_x:rect_max_x].copy()
                        
                        # Resize for traditional model
                        image = cv2.resize(img_arr, (28,28))
                        image = np.pad(image, (10,10), 'constant' , constant_values =0)
                        image = cv2.resize(image,(28,28))/255
                        
                        # Always use Gemini Vision first for better accuracy
                        label = ""
                        try:
                            # Use Gemini Vision to recognize the character (single letter mode)
                            gemini_result = recognize_with_gemini(char_image, GEMINI_API_KEY, is_full_word=False)
                            if gemini_result and len(gemini_result.strip()) > 0:
                                # Take first character if multiple
                                result_chars = gemini_result.strip().replace(' ', '').replace('\n', '')
                                if result_chars:
                                    label = result_chars[0].lower() if PREDICT == "alpha" else result_chars[0]
                                    print(f"Gemini recognized letter: {label}")
                        except Exception as e:
                            print(f"Gemini recognition failed: {e}")
                            label = ""
                        
                        # Fallback to traditional model if Gemini didn't work
                        if not label or len(label) == 0:
                            if PREDICT == "alpha":
                                label = str(AlphaLABELS[np.argmax(AlphaMODEL.predict(image.reshape(1,28,28,1), verbose=0))])
                            elif PREDICT == "num":
                                label = str(NumLABELS[np.argmax(NumMODEL.predict(image.reshape(1,28,28,1), verbose=0))])
                            print(f"Traditional model recognized: {label}")
                        
                        # Store the recognized letter and its position
                        if label and label not in ['', ' ']:
                            written_word.append(label)
                            # Store label position for deletion: (label, x, y, rect_coords)
                            letter_positions.append({
                                'label': label,
                                'x': rect_min_x,
                                'y': rect_min_y - 5,
                                'rect': (rect_min_x, rect_min_y - 20, rect_min_x + 50, rect_min_y),
                                'border_rect': (rect_min_x, rect_min_y, rect_max_x, rect_max_y)
                            })
                        
                        number_xcord = []
                        number_ycord = []
                        pygame.draw.rect(DISPLAYSURF,BLACK,(0,0,width,height))

                        cv2.rectangle(imgCanvas,(rect_min_x,rect_min_y),(rect_max_x,rect_max_y),BORDER,3)
                        cv2.rectangle(imgCanvas,(rect_min_x+50,rect_min_y-20),(rect_min_x,rect_min_y),BACKGROUND,-1)
                        cv2.putText(imgCanvas,label,(rect_min_x,rect_min_y-5),3,0.5,FORGROUND,1,cv2.LINE_AA)
                    else:
                        number_xcord = []
                        number_ycord = []

                xp, yp = 0, 0
                if y1<125:
                    lastdrawColor = drawColor
                    if 0 < x1 < 200:
                        imgCanvas = np.zeros((height,width,3), np.uint8)
                        written_word = []  # Clear written word when clearing canvas
                        letter_positions = []  # Clear letter positions when clearing canvas
                        pygame.draw.rect(DISPLAYSURF,BLACK,(0,0,width,height))
                    elif 210 < x1 < 320:
                        header = overlayList[0]
                        drawColor = (0,0,255)
                    elif 370 < x1 < 470:
                        header = overlayList[1]
                        drawColor = (0,255,255)
                    elif 520 < x1 < 630:
                        header = overlayList[2]
                        drawColor = (0,255,0)
                    elif 680 < x1 < 780:
                        header = overlayList[3]
                        drawColor = (255,0,0)
                    elif 890 < x1 < 1100:
                        header = overlayList[4]
                        drawColor = (0,0,0)
                    elif 1160 < x1 < 1250:
                        print("Exiting...")
                        break

                cv2.rectangle(img, (x1,y1-25), (x2,y2+25), drawColor, cv2.FILLED)


            elif fingers[1] and fingers[2] == False:

                #add
                number_xcord.append(x1)
                number_ycord.append(y1)
                #addEnd


                cv2.circle(img, (x1,y1-15), 15, drawColor, cv2.FILLED)
                if xp == 0 and yp == 0:
                    xp, yp = x1, y1

                if drawColor == (0, 0, 0):
                    cv2.line(img, (xp,yp), (x1,y1), drawColor, eraserThickness)
                    cv2.line(imgCanvas, (xp,yp), (x1,y1), drawColor, eraserThickness)
                else:
                    cv2.line(img, (xp,yp), (x1,y1), drawColor, brushThickness)
                    cv2.line(imgCanvas, (xp,yp), (x1,y1), drawColor, brushThickness)
                    pygame.draw.line(DISPLAYSURF, WHITE, (xp,yp), (x1,y1), brushThickness)
                xp, yp = x1, y1
            else:
                xp, yp = 0, 0

        imgGray = cv2.cvtColor(imgCanvas, cv2.COLOR_BGR2GRAY)
        _, imgInv = cv2.threshold(imgGray, 50, 255, cv2.THRESH_BINARY_INV)
        imgInv = cv2.cvtColor(imgInv, cv2.COLOR_GRAY2BGR)
        img = cv2.bitwise_and(img, imgInv)
        img = cv2.bitwise_or(img, imgCanvas)
        
        img[0:132,0:1280] = header
        pygame.display.update()
        # cv2.imshow("Paint",imgCanvas)
        cv2.imshow("Image",img)
        
        # Also check for 'q' key press using OpenCV
        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("Quitting...")
            break

    # Cleanup
    cap.release()
    cv2.destroyAllWindows()
    pygame.quit()
    print("Webcam closed successfully")

if __name__ == "__main__":
    main()
