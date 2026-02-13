import cv2
import math

def distance(box1, box2):
    x1 = (box1[1] + box1[3]) // 2
    y1 = (box1[0] + box1[2]) // 2
    x2 = (box2[1] + box2[3]) // 2
    y2 = (box2[0] + box2[2]) // 2
    return math.sqrt((x2 - x1)**2 + (y2 - y1)**2)

def trace_contacts(video_path, known_encodings, known_names, recognize_faces):
    cap = cv2.VideoCapture(video_path)

    contact_frames = 0
    encounters = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        locations, names = recognize_faces(frame, known_encodings, known_names)

        if len(locations) > 1:
            for i in range(len(locations)):
                for j in range(i + 1, len(locations)):
                    d = distance(locations[i], locations[j])
                    if d < 100:
                        contact_frames += 1
                        encounters += 1

    cap.release()

    duration = contact_frames / 30  # seconds (30 FPS)
    frequency = encounters

    return duration, frequency
