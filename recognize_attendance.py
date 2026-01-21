import cv2
import os
import csv
from datetime import datetime

# -------------------- PATH SETUP --------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CASCADE_PATH = os.path.join(BASE_DIR, "haarcascade_frontalface_default.xml")
MODEL_PATH = os.path.join(BASE_DIR, "trainer.yml")
ATTENDANCE_FILE = os.path.join(BASE_DIR, "attendance.csv")

# -------------------- LOAD MODELS --------------------
face_cascade = cv2.CascadeClassifier(CASCADE_PATH)

if face_cascade.empty():
    print("ERROR: Haar Cascade not loaded")
    exit()

recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.read(MODEL_PATH)

# -------------------- ATTENDANCE FUNCTION --------------------
def mark_attendance(student_id):
    today = datetime.now().strftime("%Y-%m-%d")
    time_now = datetime.now().strftime("%H:%M:%S")

    # If file does not exist, create with header
    if not os.path.exists(ATTENDANCE_FILE):
        with open(ATTENDANCE_FILE, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["Student ID", "Date", "Time", "Status"])

    # Check for duplicate entry
    with open(ATTENDANCE_FILE, "r", newline="") as f:
        reader = csv.reader(f)
        for row in reader:
            if row and row[0] == str(student_id) and row[1] == today:
                return  # Already marked today

    # Mark attendance
    with open(ATTENDANCE_FILE, "a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([student_id, today, time_now, "Present"])
        print(f"[ATTENDANCE] Marked for ID {student_id}")

# -------------------- CAMERA START --------------------
cam = cv2.VideoCapture(0)

print("[INFO] Starting face recognition. Press 'q' to quit.")

while True:
    ret, frame = cam.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        face_img = gray[y:y+h, x:x+w]

        student_id, confidence = recognizer.predict(face_img)

        # Lower confidence = better match
        if confidence < 60:
            label = f"ID: {student_id}"
            color = (0, 255, 0)
            mark_attendance(student_id)
        else:
            label = "Unknown"
            color = (0, 0, 255)

        cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
        cv2.putText(frame, label, (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)

    cv2.imshow("Intelligent Attendance System", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cam.release()
cv2.destroyAllWindows()
