from flask import Flask, render_template, Response
from unittest import result
import numpy as np
import cv2
import time 
import PoseModule as pm
import tensorflow as tf
import tensorflow_hub as hub
from matplotlib import pyplot as plt
import data as data
# import win32api # Not needed, can be removed
import pyttsx3
import pythoncom
from time import sleep
# import schedule # Not needed, can be removed
import time
import matplotlib.pyplot as plt
import gtts  
from playsound import playsound  
import threading # Used for camera lock

app=Flask(__name__)
# We don't need a secret key if we aren't using sessions
# app.secret_key = 'your_super_secret_key_123' 

# --- Model and Detector Setup ---
model = hub.load("https://tfhub.dev/google/movenet/multipose/lightning/1")
movenet = model.signatures['serving_default']
detector = pm.PoseDetector()
dataList = data.AngleData

# --- GLOBAL CAMERA & DATA STORAGE ---
# This is the correct way to handle the camera and data.
cap = None
cap_lock = threading.Lock() # To prevent race conditions
accuracy_data_storage = [] # Our new global variable

def init_camera():
    """Initializes the global camera object."""
    global cap
    with cap_lock:
        if cap is None:
            try:
                cap = cv2.VideoCapture(0)
                cap.set(3, 1280) # Set 720p width
                cap.set(4, 720)  # Set 720p height
                if not cap.isOpened():
                    print("FATAL ERROR: Cannot open camera.")
                    cap = None
                else:
                    print("Camera initialized successfully.")
            except Exception as e:
                print(f"FATAL ERROR: Could not open camera. {e}")
                cap = None

# --- (All your helper functions: draw_keypoints, EDGES, compare_angles, etc.) ---
def draw_keypoints(frame, keypoints, confidence_threshold):
    y, x, c = frame.shape
    shaped = np.squeeze(np.multiply(keypoints, [y,x,1]))
    
    for kp in shaped:
        ky, kx, kp_conf = kp
        if kp_conf > confidence_threshold:
            cv2.circle(frame, (int(kx), int(ky)), 4, (0,255,0), -1) 

EDGES = {
    (0, 1): 'm', (0, 2): 'c', (1, 3): 'm', (2, 4): 'c', (0, 5): 'm', (0, 6): 'c',
    (5, 7): 'm', (7, 9): 'm', (6, 8): 'c', (8, 10): 'c', (5, 6): 'y', (5, 11): 'm',
    (6, 12): 'c', (11, 12): 'y', (11, 13): 'm', (13, 15): 'm', (12, 14): 'c', (14, 16): 'c'
}

def draw_connections(frame, keypoints, edges, confidence_threshold):
    y, x, c = frame.shape
    shaped = np.squeeze(np.multiply(keypoints, [y,x,1]))
    
    for edge, color in edges.items():
        p1, p2 = edge
        y1, x1, c1 = shaped[p1]
        y2, x2, c2 = shaped[p2]
        
        if (c1 > confidence_threshold) & (c2 > confidence_threshold):      
            cv2.line(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0,0,255), 2)

def loop_through_people(frame, keypoints_with_scores, edges, confidence_threshold):
    for person in keypoints_with_scores:
        draw_connections(frame, person, edges, confidence_threshold)
        draw_keypoints(frame, person, confidence_threshold)

def compare_right_arm(right_arm):
    tadasan=[y for x, y in list(dataList[0].items()) if type(y) == int]
    acc = 0
    if(right_arm <= tadasan[0]):
        acc = (right_arm / tadasan[0]) * 100
    
    if abs(tadasan[0]-right_arm) <= 10:
        print("Your right arm is accurate")
    else:
        print("Your right arm is not accurate")
    return acc

def compare_left_arm(left_arm):
    tadasan=[y for x, y in list(dataList[0].items()) if type(y) == int]
    acc = 0
    if(left_arm <= tadasan[1]):
            acc = (left_arm / tadasan[1]) * 100
            
    if abs(tadasan[1]-left_arm) <= 10:    
        print("Your left arm is accurate")
    else:
        print("Your left arm is not accurate , try again")
    return acc
    
def compare_right_leg(right_leg):
    tadasan=[y for x, y in list(dataList[0].items()) if type(y) == int]
    acc = 0
    if(right_leg <= tadasan[2]):
        acc = (right_leg / tadasan[2]) * 100

    if abs(tadasan[2]-right_leg) <= 10:
        print("Your right leg is accurate")
    else:
        print("Your right leg is not accurate, try again") 
    return acc
        
def compare_left_leg(left_leg):
    tadasan=[y for x, y in list(dataList[0].items()) if type(y) == int]
    acc = 0
    if(left_leg <= tadasan[3]):
        acc = (left_leg / tadasan[3]) * 100

    if abs(tadasan[3]-left_leg) <= 10:
       print("Your left leg is accurate") 
    else:
        print("Your left leg is not accurate, try again") 
    return acc
# --- (End of helper functions) ---


def generate_frames():
    global cap, accuracy_data_storage # Use the global objects
    
    if cap is None or not cap.isOpened():
        print("Waiting for camera to initialize...")
        return # Do not proceed if camera isn't ready

    count = 0
    temp_arr = [] 
    
    while True:
        try:
            # We use the lock to ensure the main thread and this one don't
            # try to use the camera at the exact same time.
            with cap_lock:
                success, frame = cap.read()
            
            if not success:
                print("Error: Failed to read frame.")
                time.sleep(0.5) # Wait a bit before retrying
                continue
                
            frame = cv2.flip(frame, 1)
            
            # --- (Movenet logic) ---
            img = frame.copy()
            img = tf.image.resize_with_pad(tf.expand_dims(img, axis=0), 192, 256)
            input_img = tf.cast(img, dtype=tf.int32)
            results = movenet(input_img)
            keypoints_with_scores = results['output_0'].numpy()[:, :, :51].reshape((6, 17, 3))
            loop_through_people(frame, keypoints_with_scores, EDGES, 0.1)
            
            # --- (PoseModule logic) ---
            frame = detector.findPose(frame, False)
            lmlist = detector.getPosition(frame, False)
            
            if len(lmlist) != 0 and count < 16:
                # (All the logic for finding angles and appending to temp_arr)
                #right arm
                RightArmAngle = int(detector.findAngle(frame, 12, 14, 16))
                accuracy = compare_right_arm(RightArmAngle)
                if accuracy != 0:
                    temp_arr.append(accuracy)
                    count = count + 1

                #left arm
                if count < 16:
                    angle = int(detector.findAngle(frame, 11, 13, 15))
                    accuracy = compare_left_arm(angle)
                    if accuracy != 0:
                        temp_arr.append(accuracy)
                        count = count + 1
                
                #right leg
                if count < 16:
                    angle = int(detector.findAngle(frame, 24, 26, 28))
                    accuracy = compare_right_leg(angle)
                    if accuracy != 0:
                        temp_arr.append(accuracy)
                        count = count + 1
               
                #left leg
                if count < 16:
                    angle = int(detector.findAngle(frame, 23, 25, 27))
                    accuracy = compare_left_leg(angle)
                    if accuracy != 0:
                        temp_arr.append(accuracy)
                        count = count + 1

                if count >= 16:
                    print("Data collection complete. Saving to global variable.")
                    # --- THIS IS THE FIX ---
                    # We write to the global variable, NOT the session
                    accuracy_data_storage = temp_arr

            elif count >= 16:
                cv2.putText(frame, "Data Collection Complete!", (50, 50), 
                            cv2.FONT_HERSHEY_PLAIN, 2, (0, 0, 255), 2)
            
            # --- (Encode and stream the frame) ---
            ret, buffer = cv2.imencode('.jpg', frame)
            frame_bytes = buffer.tobytes()
            
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

        except GeneratorExit:
            # This is raised when the client (browser) disconnects
            print("Client disconnected. Stopping this generator.")
            break # Exit the 'while True' loop
        except Exception as e:
            print(f"An error occurred in generate_frames: {e}")
            break
    
    print("generate_frames loop has ended.")
    # We DO NOT release the global camera here.


def accuracyCaluclation(arr):
    arr = np.array(arr)
    accArray = np.array([])
    
    if arr.size < 4:
        return accArray.tolist()
        
    num_groups = arr.size // 4
    trimmed_arr = arr[:num_groups * 4]
    
    grouped_arr = trimmed_arr.reshape((num_groups, 4))
    accArray = grouped_arr.mean(axis=1) # axis=1 calculates the mean of each row
    
    return accArray.tolist()


# --- FLASK ROUTES ---

@app.route("/")
def home():
     return render_template("home.html")

@app.route('/tracks')
def tracks():
    return render_template('tracks.html')

@app.route('/yoga')
def yoga():
    return render_template('yoga.html')

@app.route('/index')
def index():
    # Clear the global data when starting a new yoga pose
    global accuracy_data_storage
    accuracy_data_storage = []
    return render_template('index.html')

@app.route('/charts')
def charts():
    global accuracy_data_storage
    # Read from the global variable
    values = accuracyCaluclation(accuracy_data_storage)
    
    labels = [f"Set {i+1}" for i in range(len(values))]
    
    if not values:
        values = [0]
        labels = ["No Data Collected"]
        
    return render_template('charts.html', values=values, labels=labels)

@app.route('/video')
def video():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

if __name__=="__main__":
    # Initialize the camera ONCE before starting the app
    init_camera()
    
    # Run the app. 
    # debug=False is CRITICAL for camera stability.
    # threaded=True allows multiple requests (e.g., video + charts)
    app.run(host="127.0.0.1", debug=False, threaded=True)