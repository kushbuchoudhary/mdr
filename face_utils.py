import face_recognition
import pandas as pd
import os

KNOWN_DIR = "known_faces"
CSV_FILE = "mdr_data.csv"

os.makedirs(KNOWN_DIR, exist_ok=True)

def register_face(patient_id, uploaded_file, mdr_status):
    image_path = f"{KNOWN_DIR}/{patient_id}.jpg"

    # Save image
    with open(image_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    image = face_recognition.load_image_file(image_path)
    encodings = face_recognition.face_encodings(image)

    if len(encodings) == 0:
        os.remove(image_path)
        raise ValueError("No face detected in image")

    # Update CSV
    if os.path.exists(CSV_FILE):
        df = pd.read_csv(CSV_FILE)
    else:
        df = pd.DataFrame(columns=["person_id", "mdr_status"])

    if patient_id not in df["person_id"].values:
        df.loc[len(df)] = [patient_id, mdr_status]
        df.to_csv(CSV_FILE, index=False)

def load_known_faces():
    encodings = []
    names = []

    for file in os.listdir(KNOWN_DIR):
        path = os.path.join(KNOWN_DIR, file)
        image = face_recognition.load_image_file(path)
        encoding = face_recognition.face_encodings(image)[0]
        encodings.append(encoding)
        names.append(file.split(".")[0])

    return encodings, names

def recognize_faces(frame, known_encodings, known_names):
    rgb = frame[:, :, ::-1]
    locations = face_recognition.face_locations(rgb)
    encodings = face_recognition.face_encodings(rgb, locations)

    names = []
    for encoding in encodings:
        matches = face_recognition.compare_faces(known_encodings, encoding)
        name = "Unknown"
        if True in matches:
            name = known_names[matches.index(True)]
        names.append(name)

    return locations, names
