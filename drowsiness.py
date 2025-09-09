import cv2
import dlib
import time
import numpy as np
from scipy.spatial import distance as dist
import pygame

# Initialize pygame for alarm
pygame.mixer.init()
pygame.mixer.music.load("alarm.mp3")

# Eye aspect ratio
def eye_aspect_ratio(eye):
    A = dist.euclidean(eye[1], eye[5])
    B = dist.euclidean(eye[2], eye[4])
    C = dist.euclidean(eye[0], eye[3])
    return (A + B) / (2.0 * C)

# Mouth aspect ratio
def mouth_aspect_ratio(mouth):
    A = dist.euclidean(mouth[2], mouth[10])
    B = dist.euclidean(mouth[4], mouth[8])
    C = dist.euclidean(mouth[0], mouth[6])
    return (A + B) / (2.0 * C)

# Load detector and predictor
detector = dlib.get_frontal_face_detector()
predictor = dlib.shape_predictor("shape_predictor_68_face_landmarks.dat")

# Landmark indices
(lStart, lEnd) = (42, 48)
(rStart, rEnd) = (36, 42)
(mStart, mEnd) = (48, 68)

# Thresholds
EYE_AR_THRESH = 0.25
FIRST_EYE_AR_CONSEC_TIME = 10  # first eye closure
SUBSEQUENT_EYE_AR_CONSEC_TIME = 5  # subsequent closures
MOUTH_AR_THRESH = 0.6
YAWN_DURATION = 3  # seconds mouth must stay open to count as a yawn
YAWN_THRESHOLD = 5  # trigger alert at 5 yawns

# Counters
eye_closed_start = None
yawn_count = 0
eye_alerted = False
yawn_alerted = False
mouth_open_start = None
first_eye_closure = True  # flag to track first eye closure

cap = cv2.VideoCapture(0)
alert_text = ""  # persistent alert

while True:
    ret, frame = cap.read()
    if not ret:
        break
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = detector(gray)

    eye_timer = 0

    for face in faces:
        shape = predictor(gray, face)
        shape = np.array([[p.x, p.y] for p in shape.parts()])

        # Eyes
        leftEye = shape[lStart:lEnd]
        rightEye = shape[rStart:rEnd]
        ear = (eye_aspect_ratio(leftEye) + eye_aspect_ratio(rightEye)) / 2.0

        # Mouth
        mouth = shape[mStart:mEnd]
        mar = mouth_aspect_ratio(mouth)

        current_time = time.time()

        # Eye closure detection with dynamic threshold
        if ear < EYE_AR_THRESH:
            if eye_closed_start is None:
                eye_closed_start = current_time
            eye_timer = current_time - eye_closed_start

            # Dynamic threshold for first vs subsequent closures
            dynamic_threshold = FIRST_EYE_AR_CONSEC_TIME if first_eye_closure else SUBSEQUENT_EYE_AR_CONSEC_TIME

            if eye_timer >= dynamic_threshold and not eye_alerted:
                alert_text = "DANGER! Eyes Closed!"
                if not pygame.mixer.music.get_busy():
                    pygame.mixer.music.play()
                eye_alerted = True
                first_eye_closure = False  # after first alarm, use subsequent threshold
        else:
            eye_closed_start = None
            eye_timer = 0
            eye_alerted = False
            pygame.mixer.music.stop()

        # Yawn detection with duration
        if mar > MOUTH_AR_THRESH:
            if mouth_open_start is None:
                mouth_open_start = current_time
            elif current_time - mouth_open_start >= YAWN_DURATION:
                if not yawn_alerted or yawn_count < YAWN_THRESHOLD:
                    yawn_count += 1
                    mouth_open_start = None  # reset for next yawn
        else:
            mouth_open_start = None  # reset if mouth closes

        # Yawn alert
        if yawn_count >= YAWN_THRESHOLD:
            alert_text = "DROWSY! Stop the Vehicle!"
            yawn_alerted = True

        # Draw contours
        cv2.drawContours(frame, [cv2.convexHull(leftEye)], -1, (0, 255, 0), 1)
        cv2.drawContours(frame, [cv2.convexHull(rightEye)], -1, (0, 255, 0), 1)
        cv2.drawContours(frame, [cv2.convexHull(mouth)], -1, (255, 0, 0), 1)

    # Display counters and persistent alerts
    cv2.putText(frame, f"Yawn Count: {yawn_count}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
    cv2.putText(frame, f"Eye Closure: {eye_timer:.1f}s", (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    if alert_text:
        cv2.putText(frame, alert_text, (50, 100),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

    cv2.imshow("Drowsiness Detection", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
