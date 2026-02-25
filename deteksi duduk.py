import cv2
import mediapipe as mp
import numpy as np
import math

mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils

pose = mp_pose.Pose(
    static_image_mode=False,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7)

cap = cv2.VideoCapture(0) #  kamera

def calculate_angle(a, b, c): # menghitung sudut
    """
    Menghitung sudut antara tiga titik
    a = hip
    b = knee
    c = ankle
    """
    a = np.array(a)
    b = np.array(b)
    c = np.array(c)
# rumus mencari sudut antara 2 vektor
    radians = np.arctan2(c[1]-b[1], c[0]-b[0]) - \
              np.arctan2(a[1]-b[1], a[0]-b[0])
# merubah dari radian menjadi derajat
    angle = np.abs(radians * 180.0 / np.pi)

    if angle > 180.0:
        angle = 360 - angle # agar sudut antara 1-180 derajat

    return angle


while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = pose.process(rgb)

    status = "Tidak terdeteksi"

    if results.pose_landmarks:
        mp_drawing.draw_landmarks(
            frame,
            results.pose_landmarks,
            mp_pose.POSE_CONNECTIONS
        )

        landmarks = results.pose_landmarks.landmark

        # Ambil koordinat pinggul kanan
        hip = [landmarks[mp_pose.PoseLandmark.RIGHT_HIP.value].x,
               landmarks[mp_pose.PoseLandmark.RIGHT_HIP.value].y]
        # Ambil koordinat lutut kanan
        knee = [landmarks[mp_pose.PoseLandmark.RIGHT_KNEE.value].x,
                landmarks[mp_pose.PoseLandmark.RIGHT_KNEE.value].y]
        # Ambil koordinat pergelangan kaki kanan
        ankle = [landmarks[mp_pose.PoseLandmark.RIGHT_ANKLE.value].x,
                 landmarks[mp_pose.PoseLandmark.RIGHT_ANKLE.value].y]

        angle = calculate_angle(hip, knee, ankle) # memanggil fungsi untuk menghitung sudut

        # Logika
        if angle > 160:
            status = "BERDIRI"
            color = (0, 255, 0)
        elif angle < 150:
            status = "DUDUK"
            color = (0, 0, 255)
        else:
            status = "TRANSISI"
            color = (0, 255, 255)

        cv2.putText(frame, f"Sudut Lutut: {int(angle)}",
                    (30, 50),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (255, 255, 255),
                    2)

    else:
        color = (255, 255, 255)

    cv2.putText(frame, f"Status: {status}",
                (30, 100),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.5,
                color,
                3)

    cv2.imshow("Deteksi Berdiri / Duduk", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()