import pickle
import cv2
import mediapipe as mp
import numpy as np
model = pickle.load(open('C:\\KULIAH\\MATKUL\\SMTR 6\\Praktikum Kontrol Cerdas\\P.M 3\\model.pickle','rb'))
cap = cv2.VideoCapture(0)
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_styles = mp.solutions.drawing_styles
hands = mp_hands.Hands(static_image_mode=False,max_num_hands=1,min_detection_confidence=0.5)
labels_dict = {0: 'tutup',1: 'buka'}

while True:

    data_aux = []
    x_ = []
    y_ = []

    ret, frame = cap.read()

    if not ret:
        print("Kamera tidak terdeteksi")
        break

    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(frame_rgb)
    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mp_drawing.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS,
                mp_styles.get_default_hand_landmarks_style(),
                mp_styles.get_default_hand_connections_style())
            for lm in hand_landmarks.landmark:

                x_.append(lm.x)
                y_.append(lm.y)

            min_x = min(x_)
            min_y = min(y_)

            for lm in hand_landmarks.landmark:

                normalized_x = lm.x - min_x
                normalized_y = lm.y - min_y

                data_aux.append(normalized_x)
                data_aux.append(normalized_y)

            # =====================

            prediction = model.predict([np.asarray(data_aux)])

            predicted_character = labels_dict[int(prediction[0])]

            cv2.putText(
                frame,
                predicted_character,
                (50, 100),
                cv2.FONT_HERSHEY_SIMPLEX,
                2,
                (0, 255, 0),
                3
            )

    cv2.imshow("Deteksi Gesture Tangan", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break


cap.release()
cv2.destroyAllWindows()