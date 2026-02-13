#!/usr/bin/env python
import sys
print("Python executable:", sys.executable)
print("Python version:", sys.version)

try:
    import face_recognition_models
    print("✅ face_recognition_models available")
except ImportError as e:
    print("❌ face_recognition_models not found:", e)

try:
    import face_recognition
    print("✅ face_recognition available")
except ImportError as e:
    print("❌ face_recognition error:", e)

try:
    import cv2
    print("✅ cv2 (OpenCV) available")
except ImportError as e:
    print("❌ cv2 error:", e)

try:
    import streamlit
    print("✅ streamlit available")
except ImportError as e:
    print("❌ streamlit error:", e)

try:
    import numpy
    print("✅ numpy available")
except ImportError as e:
    print("❌ numpy error:", e)
