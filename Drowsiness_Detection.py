# Import necessary libraries
from scipy.spatial import distance
from imutils import face_utils
from pygame import mixer
import imutils
import dlib
import cv2

# Initialize audio for alert sound effect
mixer.init()
mixer.music.load("music.wav")

# Function to calculate eye aspect ratio (EAR)
def eye_aspect_ratio(eye):

    # Calculate distances between specific eye landmark points
    A = distance.euclidean(eye[1], eye[5])
    B = distance.euclidean(eye[2], eye[4])
    C = distance.euclidean(eye[0], eye[3])

    # Calculate EAR as the average of normalized distances
    ear = (A + B) / (2.0 * C)
    return ear

# Define threshold for EAR and number of consecutive frames for alert
thresh = 0.25  # EAR threshold below which eye is considered closed
frame_check = 20  # Number of consecutive frames with low EAR to trigger alert

# Initialize facial landmark detectors
detect = dlib.get_frontal_face_detector()  # Detector for frontal faces
predict = dlib.shape_predictor("models/shape_predictor_68_face_landmarks.dat")  # Model for predicting facial landmarks

# Define eye landmark slices based on pre-defined landmark locations
(lStart, lEnd) = face_utils.FACIAL_LANDMARKS_68_IDXS["left_eye"]
(rStart, rEnd) = face_utils.FACIAL_LANDMARKS_68_IDXS["right_eye"]

# Open video capture from default webcam (index 0)
cap = cv2.VideoCapture(0)
flag = 0  # Counter for consecutive frames with low EAR

# Continuously capture and process video frames
while True:
    ret, frame = cap.read()

    # Resize frame for efficiency
    frame = imutils.resize(frame, width=450)

    # Convert frame to grayscale for better landmark detection
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Detect faces in the grayscale frame
    subjects = detect(gray, 0)

    # Loop through detected faces
    for subject in subjects:
        # Predict facial landmarks for the detected face
        shape = predict(gray, subject)
        # Convert landmark prediction to a NumPy array
        shape = face_utils.shape_to_np(shape)

        # Extract left and right eye landmarks from the full set
        leftEye = shape[lStart:lEnd]
        rightEye = shape[rStart:rEnd]

        # Calculate EAR for each eye and average them
        leftEAR = eye_aspect_ratio(leftEye)
        rightEAR = eye_aspect_ratio(rightEye)
        ear = (leftEAR + rightEAR) / 2.0

        # Draw convex hulls around the eyes (optional for visualization)
        leftEyeHull = cv2.convexHull(leftEye)
        rightEyeHull = cv2.convexHull(rightEye)
        cv2.drawContours(frame, [leftEyeHull], -1, (0, 255, 0), 1) #bgr #contour line
        cv2.drawContours(frame, [rightEyeHull], -1, (0, 255, 0), 1)

        # Check if average EAR is below the threshold
        if ear < thresh:
            flag += 1
            print(flag)  # Print counter for debugging (can be removed)

            # If low EAR persists for enough frames, trigger alert
            if flag >= frame_check:
                # Display alert message on the frame
                cv2.putText(frame, "****************ALERT!****************", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                cv2.putText(frame, "****************ALERT!****************", (10, 325),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

                # Play alert sound effect
#                 mixer





# Import necessary libraries
# import cv2
# import dlib
# import numpy as np
# from scipy.spatial import distance
# from imutils import face_utils
# from pygame import mixer
# import imutils
# import time
# import datetime

# # --- INITIALIZATIONS and CONSTANTS ---

# # Initialize Pygame Mixer for alert sound
# print("[INFO] Initializing audio...")
# mixer.init()
# mixer.music.load("music.wav") # Make sure you have a 'music.wav' file

# # --- Thresholds and Consecutive Frame Counts ---
# # These values can be tuned for better performance
# EAR_THRESHOLD = 0.25      # Eye Aspect Ratio threshold for blink/closure
# EAR_CONSEC_FRAMES = 25    # Number of consecutive frames eye must be below threshold for alert
# MAR_THRESHOLD = 0.60      # Mouth Aspect Ratio threshold to detect a yawn
# YAWN_CONSEC_FRAMES = 15   # Number of consecutive frames mouth must be above threshold
# HEAD_NOD_THRESHOLD = 18.0 # Vertical distance (in pixels) to detect a head nod
# LOG_FILE = "drowsiness_log.csv" # File to log drowsiness events

# # --- Global Counters and State Variables ---
# EYE_COUNTER = 0
# YAWN_COUNTER = 0
# last_nose_y = 0 # Stores the nose's y-position from the previous frame

# # --- FUNCTION DEFINITIONS ---

# def log_event(event_type):
#     """Logs a drowsiness event to a CSV file with a timestamp."""
#     # 'a' mode appends to the file. If the file doesn't exist, it's created.
#     with open(LOG_FILE, "a") as f:
#         timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
#         f.write(f"{timestamp},{event_type}\n")

# def eye_aspect_ratio(eye):
#     """
#     Calculates the Eye Aspect Ratio (EAR) to determine eye closure.
#     The EAR is the ratio of the height to the width of the eye landmarks.
#     """
#     # Compute the euclidean distances between the two sets of
#     # vertical eye landmarks (x, y)-coordinates
#     A = distance.euclidean(eye[1], eye[5])
#     B = distance.euclidean(eye[2], eye[4])

#     # Compute the euclidean distance between the horizontal
#     # eye landmark (x, y)-coordinates
#     C = distance.euclidean(eye[0], eye[3])

#     # Compute the eye aspect ratio
#     ear = (A + B) / (2.0 * C)
#     return ear

# def mouth_aspect_ratio(mouth):
#     """
#     Calculates the Mouth Aspect Ratio (MAR) to determine if a yawn is occurring.
#     The MAR is the ratio of the height to the width of the inner mouth landmarks.
#     """
#     # Compute the euclidean distances between the vertical mouth landmarks
#     A = distance.euclidean(mouth[2], mouth[10]) # Points 62 and 68
#     B = distance.euclidean(mouth[4], mouth[8])  # Points 64 and 66

#     # Compute the euclidean distance between the horizontal mouth landmarks
#     C = distance.euclidean(mouth[0], mouth[6])  # Points 60 and 64

#     # Compute the mouth aspect ratio
#     mar = (A + B) / (2.0 * C)
#     return mar

# # --- LOAD MODELS and START VIDEO STREAM ---

# print("[INFO] Loading facial landmark predictor...")
# # Initialize dlib's frontal face detector (HOG-based)
# detector = dlib.get_frontal_face_detector()
# # Create the facial landmark predictor
# predictor = dlib.shape_predictor("shape_predictor_68_face_landmarks.dat")

# # Get the landmark indices for the left eye, right eye, and inner mouth
# (lStart, lEnd) = face_utils.FACIAL_LANDMARKS_68_IDXS["left_eye"]
# (rStart, rEnd) = face_utils.FACIAL_LANDMARKS_68_IDXS["right_eye"]
# (mStart, mEnd) = face_utils.FACIAL_LANDMARKS_68_IDXS["inner_mouth"]
# # The nose tip is landmark index 33 in the 68-point model
# nose_point_index = 33

# print("[INFO] Starting video stream...")
# cap = cv2.VideoCapture(0)
# time.sleep(1.0) # Allow camera sensor to warm up

# # Initialize the log file with a header
# with open(LOG_FILE, "w") as f:
#     f.write("Timestamp,Event\n")

# # --- MAIN VIDEO PROCESSING LOOP ---

# while True:
#     ret, frame = cap.read()
#     if not ret:
#         print("[ERROR] Failed to grab frame")
#         break

#     # Resize the frame for faster processing, and convert to grayscale
#     frame = imutils.resize(frame, width=600)
#     gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    
#     # This flag will be set to True if any drowsiness indicator is detected
#     drowsy_alert = False 

#     # Detect faces in the grayscale frame
#     rects = detector(gray, 0)

#     # Loop over the face detections
#     for rect in rects:
#         # Determine the facial landmarks for the face region
#         shape = predictor(gray, rect)
#         # Convert the facial landmark (x, y)-coordinates to a NumPy array
#         shape = face_utils.shape_to_np(shape)

#         # --- EXTRACT LANDMARKS FOR EYES, MOUTH, AND NOSE ---
#         leftEye = shape[lStart:lEnd]
#         rightEye = shape[rStart:rEnd]
#         mouth = shape[mStart:mEnd]
#         nose_tip = shape[nose_point_index]
        
#         # --- CALCULATE ASPECT RATIOS ---
#         leftEAR = eye_aspect_ratio(leftEye)
#         rightEAR = eye_aspect_ratio(rightEye)
#         ear = (leftEAR + rightEAR) / 2.0
#         mar = mouth_aspect_ratio(mouth)

#         # --- VISUALIZE LANDMARKS (for debugging and demonstration) ---
#         leftEyeHull = cv2.convexHull(leftEye)
#         rightEyeHull = cv2.convexHull(rightEye)
#         mouthHull = cv2.convexHull(mouth)
#         cv2.drawContours(frame, [leftEyeHull], -1, (0, 255, 0), 1)
#         cv2.drawContours(frame, [rightEyeHull], -1, (0, 255, 0), 1)
#         cv2.drawContours(frame, [mouthHull], -1, (0, 255, 0), 1)
        
#         # --- DROWSINESS DETECTION LOGIC ---

#         # 1. Check for prolonged eye closure
#         if ear < EAR_THRESHOLD:
#             EYE_COUNTER += 1
#             if EYE_COUNTER >= EAR_CONSEC_FRAMES:
#                 drowsy_alert = True
#                 cv2.putText(frame, "EYES CLOSED!", (10, 30),
#                             cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
#                 log_event("EyeClosure") # Log the event
#         else:
#             EYE_COUNTER = 0 # Reset counter if eyes are open

#         # 2. Check for yawning
#         if mar > MAR_THRESHOLD:
#             YAWN_COUNTER += 1
#             if YAWN_COUNTER >= YAWN_CONSEC_FRAMES:
#                 drowsy_alert = True
#                 cv2.putText(frame, "YAWN DETECTED!", (10, 60),
#                             cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
#                 log_event("Yawn") # Log the event
#         else:
#             YAWN_COUNTER = 0 # Reset counter if mouth is not wide open

#         # 3. Check for head nod
#         current_nose_y = nose_tip[1]
#         if last_nose_y != 0: # Avoid check on the very first frame
#             y_diff = current_nose_y - last_nose_y
#             if y_diff > HEAD_NOD_THRESHOLD:
#                 drowsy_alert = True
#                 cv2.putText(frame, "HEAD NOD!", (10, 90),
#                             cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
#                 log_event("HeadNod") # Log the event
#         last_nose_y = current_nose_y # Update for the next frame
        
#         # --- TRIGGER ALERT ---
#         if drowsy_alert:
#             # If the alarm is not already playing, play it
#             if not mixer.music.get_busy():
#                 mixer.music.play()
            
#             # Draw a prominent alert on the frame
#             cv2.putText(frame, "**************** ALERT! ****************", (10, frame.shape[0] - 20),
#                         cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
#         else:
#             # Stop the alarm if no drowsiness is detected
#             mixer.music.stop()

#         # Display EAR and MAR values on screen for real-time feedback
#         cv2.putText(frame, f"EAR: {ear:.2f}", (450, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
#         cv2.putText(frame, f"MAR: {mar:.2f}", (450, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)

#     # Show the final frame
#     cv2.imshow("Drowsiness Detector", frame)
#     key = cv2.waitKey(1) & 0xFF

#     # If the `q` key was pressed, break from the loop
#     if key == ord("q"):
#         break

# # --- CLEANUP ---
# print("[INFO] Cleaning up and exiting...")
# cv2.destroyAllWindows()
# cap.release()
