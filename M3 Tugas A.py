import os
from time import sleep
import cv2

DATA_DIR = r'C:\\KULIAH\\MATKUL\\SMTR 6\\Praktikum Kontrol Cerdas\\P.M 3'

if not os.path.exists(DATA_DIR):
    os.makedirs(DATA_DIR)

number_of_classes = 2
dataset_size = 100

cap = cv2.VideoCapture(0)

for j in range(number_of_classes):

    class_dir = os.path.join(DATA_DIR, str(j))
    os.makedirs(class_dir, exist_ok=True)

    print('Collecting data for class {}'.format(j))

    # Tampilan awal
    while True:
        ret, frame = cap.read()
        cv2.putText(frame, 'Ready? Press "Q"!', (100, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 255, 0), 3)
        cv2.imshow('frame', frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # Mulai ambil gambar
    counter = 0
    sleep(1)

    while counter < dataset_size:
        ret, frame = cap.read()
        cv2.imshow('frame', frame)
        cv2.waitKey(10)

        cv2.imwrite(os.path.join(class_dir, '{}.jpg'.format(counter)), frame)
        counter += 1

    print('Class {} selesai'.format(j))

cap.release()
cv2.destroyAllWindows()