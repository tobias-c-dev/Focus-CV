#!/home/asthmaticfrog/dev/Focus-CV/.env/bin/python3

import cv2
import numpy as np
import os
import subprocess

# Get the directory where this script is located
script_dir = os.path.dirname(os.path.abspath(__file__))

# Load the cascade classifiers
face_cascade = cv2.CascadeClassifier(os.path.join(script_dir, 'cascades/haarcascade_frontalface_default.xml'))
eye_cascade = cv2.CascadeClassifier(os.path.join(script_dir, 'cascades/haarcascade_eye.xml'))

video_capture = cv2.VideoCapture(0)

last_direction = None
baseline_face_y = None
frames_to_calibrate = 30
calibration_counter = 0

# Your video file path
video_path = os.path.join(script_dir, 'include/Skeleton-shield-Green-Screen-Meme.mp4')  # Change filename here
video_process = None

while True:
    success, frame = video_capture.read()
    if not success:
        break

    frame = cv2.resize(frame, (1280, 720))
    grey_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(grey_frame, 1.3, 5)

    for (x, y, w, h) in faces:
        cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)
        
        if calibration_counter < frames_to_calibrate:
            if baseline_face_y is None:
                baseline_face_y = y
            else:
                baseline_face_y = (baseline_face_y + y) / 2
            calibration_counter += 1
            cv2.putText(frame, "Calibrating... look straight ahead", (50, 50), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
        else:
            face_movement = y - baseline_face_y
            
            cv2.putText(frame, f"Movement: {face_movement:.0f}", (50, 50), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            
            if face_movement > 20:
                if last_direction != "down":
                    print("Looking down - playing video!")
                    last_direction = "down"
                    
                    # Launch video player (uses VLC or mpv if installed)
                    if video_process is None:
                        try:
                            # Try VLC first
                            video_process = subprocess.Popen(['vlc', '--fullscreen', '--no-video-title-show', video_path])
                        except FileNotFoundError:
                            try:
                                # Try mpv
                                video_process = subprocess.Popen(['mpv', '--fullscreen', video_path])
                            except FileNotFoundError:
                                # Fallback to default player
                                video_process = subprocess.Popen(['xdg-open', video_path])
            else:
                if last_direction != "neutral":
                    last_direction = "neutral"
                    # Kill video player
                    if video_process is not None:
                        video_process.terminate()
                        video_process = None
        
        roi_gray = grey_frame[y:y+h//2, x:x+w]
        roi_color = frame[y:y+h//2, x:x+w]
        eyes = eye_cascade.detectMultiScale(roi_gray, 1.1, 5)
        
        for (ex, ey, ew, eh) in eyes:
            cv2.rectangle(roi_color, (ex, ey), (ex+ew, ey+eh), (0, 255, 0), 2)

    cv2.imshow("Eye Tracking", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        if video_process is not None:
            video_process.terminate()
        break

video_capture.release()
cv2.destroyAllWindows()
