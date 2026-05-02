import cv2
import numpy as np
from object_detector import *

# Load ArUco detector (UPDATED API)
aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_50)
parameters = cv2.aruco.DetectorParameters()

# Create detector (NEW WAY in latest OpenCV)
aruco_detector = cv2.aruco.ArucoDetector(aruco_dict, parameters)

# Load Object Detector
detector = detectorObj()

# Load Camera
cap = cv2.VideoCapture(0)  # try 0 first (1 may fail on some systems)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

while True:
    ret, img = cap.read()
    if not ret:
        break

    # Detect ArUco markers (UPDATED FUNCTION)
    corners, ids, _ = aruco_detector.detectMarkers(img)

    if corners is not None and len(corners) > 0:

        # Convert corners to int
        int_corners = np.int32(corners)

        # Draw marker boundary
        cv2.polylines(img, int_corners, True, (0, 255, 0), 5)

        # Calculate perimeter
        aruco_perimeter = cv2.arcLength(corners[0], True)

        # REAL MARKER SIZE (IMPORTANT!)
        # If your marker is 5cm x 5cm → perimeter = 20 cm
        pixel_cm_ratio = aruco_perimeter / 20  

        # Detect objects
        contours = detector.detect_objects(img)

        for cnt in contours:
            rect = cv2.minAreaRect(cnt)
            (x, y), (w, h), angle = rect

            # Convert to cm
            object_width = w / pixel_cm_ratio
            object_height = h / pixel_cm_ratio

            # Draw bounding box
            box = cv2.boxPoints(rect)
            box = np.int32(box)

            cv2.circle(img, (int(x), int(y)), 5, (0, 0, 255), -1)
            cv2.polylines(img, [box], True, (255, 0, 0), 2)

            cv2.putText(img, f"Width {round(object_width,1)} cm",
                        (int(x - 100), int(y - 20)),
                        cv2.FONT_HERSHEY_PLAIN, 2, (100, 200, 0), 2)

            cv2.putText(img, f"Height {round(object_height,1)} cm",
                        (int(x - 100), int(y + 15)),
                        cv2.FONT_HERSHEY_PLAIN, 2, (100, 200, 0), 2)

    cv2.imshow("Image", img)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()