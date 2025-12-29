import cv2
import pickle
import numpy as np
import os

# Ensure data directory exists
if not os.path.exists('data'):
    os.makedirs('data')

video = cv2.VideoCapture(0)

faces = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

faces_data = []
i = 0

name = input("Enter the name of the person: ")

# ----------------- Load background -----------------
imgBackground = cv2.imread("background2.png")
if imgBackground is None:
    imgBackground = np.zeros((720, 1280, 3), dtype=np.uint8)  # fallback black image

while True:
    ret, frame = video.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    detected_faces = faces.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in detected_faces:
        crop_img = frame[y:y+h, x:x+w]
        resized_img = cv2.resize(crop_img, (50, 50))

        if len(faces_data) < 100 and i % 10 == 0:
            faces_data.append(resized_img)

        i += 1

        cv2.putText(
            frame,
            str(len(faces_data)),
            (50, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 0, 255),
            2
        )

        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 0, 255), 2)

    # ----------------- Overlay on background -----------------
    imgBackground[162:162 + frame.shape[0], 55:55 + frame.shape[1]] = frame

    cv2.imshow("Frame", imgBackground)

    if cv2.waitKey(1) & 0xFF == ord('q') or len(faces_data) == 100:
        break

video.release()
cv2.destroyAllWindows()

# Convert faces to numpy array
faces_data = np.asarray(faces_data)
faces_data = faces_data.reshape(100, -1)

# ---------------- SAVE NAMES ----------------
if 'names.pkl' not in os.listdir('data'):
    names = [name] * 100
else:
    with open('data/names.pkl', 'rb') as f:
        names = pickle.load(f)
    names = names + [name] * 100

with open('data/names.pkl', 'wb') as f:
    pickle.dump(names, f)

# ---------------- SAVE FACES ----------------
if 'faces_data.pkl' not in os.listdir('data'):
    with open('data/faces_data.pkl', 'wb') as f:
        pickle.dump(faces_data, f)
else:
    with open('data/faces_data.pkl', 'rb') as f:
        faces = pickle.load(f)

    faces = np.append(faces, faces_data, axis=0)

    with open('data/faces_data.pkl', 'wb') as f:
        pickle.dump(faces, f)

print("✅ Face data saved successfully")
