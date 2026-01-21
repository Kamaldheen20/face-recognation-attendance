import cv2
import os
import csv

face_cascade = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")

roll_no = input("Enter Student Register Number: ").strip()

mapping_file = "student_mapping.csv"

# Create mapping file if not exists
if not os.path.exists(mapping_file):
    with open(mapping_file, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["label", "roll_number"])

# Find next label
labels = []
with open(mapping_file, "r") as f:
    reader = csv.reader(f)
    next(reader)
    for row in reader:
        labels.append(int(row[0]))

new_label = max(labels) + 1 if labels else 1

# Save mapping
with open(mapping_file, "a", newline="") as f:
    writer = csv.writer(f)
    writer.writerow([new_label, roll_no])

dataset_path = os.path.join("dataset", str(new_label))
os.makedirs(dataset_path, exist_ok=True)

cam = cv2.VideoCapture(0)
count = 0

while count < 50:
    ret, frame = cam.read()
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        face = gray[y:y+h, x:x+w]
        cv2.imwrite(f"{dataset_path}/{count}.jpg", face)
        count += 1

        cv2.rectangle(frame, (x,y), (x+w,y+h), (0,255,0), 2)

    cv2.imshow("Dataset Capture", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cam.release()
cv2.destroyAllWindows()

print(f"[SUCCESS] Dataset saved for Roll No {roll_no} with Label {new_label}")
