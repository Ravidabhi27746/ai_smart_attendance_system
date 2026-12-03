import os
import glob
import json
import numpy as np
import db
import face_engine


# --- CONFIGURATION ---
DATASET_DIR = "kaggle_dataset"  # Path to unzipped Kaggle dataset folder
MAX_PEOPLE = 15                 # Number of people to import (increase as needed)
TRAIN_IMAGES_PER_PERSON = 5     # Images used to train/build each student's embedding
TEST_IMAGES_PER_PERSON = 2      # Held-out images used to test accuracy

# Match IDs from your XAMPP database (create at least 1 class in Admin Panel first)
DEPARTMENT_ID = 1
SEMESTER_ID = 1
DIVISION_ID = 1
CLASS_ID = 1

def train_and_evaluate():
    if not os.path.isdir(DATASET_DIR):
        print(f"Error: Folder '{DATASET_DIR}' not found.")
        return

    person_folders = sorted([
        d for d in os.listdir(DATASET_DIR)
        if os.path.isdir(os.path.join(DATASET_DIR, d))
    ])[:MAX_PEOPLE]

    if not person_folders:
        print("No person subfolders found inside", DATASET_DIR)
        return

    test_samples = []
    trained_count = 0

    print(f"Starting training on {len(person_folders)} people from Kaggle dataset...\n")

    for idx, folder_name in enumerate(person_folders, start=1):
        folder_path = os.path.join(DATASET_DIR, folder_name)
        image_paths = sorted(
            glob.glob(os.path.join(folder_path, "*.jpg")) +
            glob.glob(os.path.join(folder_path, "*.jpeg")) +
            glob.glob(os.path.join(folder_path, "*.png"))
        )

        if len(image_paths) < 2:
            continue

        train_paths = image_paths[:TRAIN_IMAGES_PER_PERSON]
        test_paths = image_paths[TRAIN_IMAGES_PER_PERSON:TRAIN_IMAGES_PER_PERSON + TEST_IMAGES_PER_PERSON]

        train_bytes = []
        for p in train_paths:
            with open(p, "rb") as f:
                train_bytes.append(f.read())

        try:
            emb_json = face_engine.extract_student_embedding(train_bytes)
        except Exception as e:
            print(f"[SKIP] {folder_name}: {e}")
            continue

        clean_name = folder_name.replace("pins_", "").replace("_", " ").strip()
        enrollment_no = f"KAG{idx:03d}"
        email = f"kag{idx:03d}@college.edu"

        db.execute(
            """INSERT INTO students
               (full_name, enrollment_no, department_id, semester_id, division_id, class_id, email, face_embedding)
               VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
               ON DUPLICATE KEY UPDATE
                 full_name=VALUES(full_name), face_embedding=VALUES(face_embedding)""",
            (clean_name, enrollment_no, DEPARTMENT_ID, SEMESTER_ID, DIVISION_ID, CLASS_ID, email, emb_json),
        )
        trained_count += 1
        print(f"[TRAINED] {enrollment_no} - {clean_name} ({len(train_paths)} images)")

        for tp in test_paths:
            test_samples.append((enrollment_no, clean_name, tp, emb_json))

    print(f"\nTraining complete! {trained_count} students saved to XAMPP MySQL.")

    # --- EVALUATE ACCURACY ON HELD-OUT KAGGLE TEST IMAGES ---
    if test_samples:
        correct = 0
        total = len(test_samples)
        print(f"\nEvaluating accuracy on {total} unseen Kaggle test images...")
        for enr, name, img_path, stored_emb in test_samples:
            with open(img_path, "rb") as f:
                matched, conf, _, _ = face_engine.verify_single_student(f.read(), stored_emb)
            if matched:
                correct += 1
            print(f"  {name}: {'MATCH' if matched else 'FAIL'} ({conf:.1f}%)")

        accuracy = (correct / total) * 100
        print(f"\nOverall Kaggle Test Accuracy: {correct}/{total} ({accuracy:.2f}%)")

if __name__ == "__main__":
    train_and_evaluate()