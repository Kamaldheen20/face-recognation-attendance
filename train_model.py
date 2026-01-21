import cv2
import os
import numpy as np

# Path to dataset
dataset_path = "dataset"

faces = []
labels = []

print("[INFO] Loading dataset...")

for student_id in os.listdir(dataset_path):
    student_folder = os.path.join(dataset_path, student_id)

    if not os.path.isdir(student_folder):
        continue

    for image_name in os.listdir(student_folder):
        image_path = os.path.join(student_folder, image_name)

        # Read image in grayscale
        image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

        if image is None:
            continue

        faces.append(image)
        labels.append(int(student_id))

print("[INFO] Total faces:", len(faces))
print("[INFO] Training model...")

# Convert labels to numpy array
labels = np.array(labels)

# Create LBPH recognizer
recognizer = cv2.face.LBPHFaceRecognizer_create(
    radius=1,
    neighbors=8,
    grid_x=8,
    grid_y=8
)

# Train the model
recognizer.train(faces, labels)

# Save trained model
recognizer.save("trainer.yml")

print("[SUCCESS] Model trained and saved as trainer.yml")
