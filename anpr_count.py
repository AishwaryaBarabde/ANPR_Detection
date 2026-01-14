import cv2
import numpy as np
from ultralytics import YOLO
import easyocr

# Load ANPR model 
model = YOLO(r"C:\Users\Dell\OneDrive\Desktop\Projects\ANPR_Detection_vehicle_count\license_plate_detector.pt")
ocr_reader = easyocr.Reader(['en'], gpu=False)
# Video input
cap = cv2.VideoCapture(r"C:\Users\Dell\OneDrive\Desktop\Projects\ANPR_Detection_vehicle_count\ANPR_Test2.mp4")

unique_plates = []
plate_texts = []

def iou(boxA, boxB):
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])
    inter = max(0, xB-xA) * max(0, yB-yA)
    areaA = (boxA[2]-boxA[0]) * (boxA[3]-boxA[1])
    areaB = (boxB[2]-boxB[0]) * (boxB[3]-boxB[1])
    return inter / (areaA + areaB - inter + 1e-6)

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    results = plate_model(frame)[0]

    for box in results.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        conf = float(box.conf[0])

        if conf < 0.5:
            continue

        plate_box = [x1, y1, x2, y2]

        # Check uniqueness
        if any(iou(plate_box, saved) > 0.5 for saved in unique_plates):
            continue

        unique_plates.append(plate_box)

        # Crop plate
        plate_crop = frame[y1:y2, x1:x2]

        # OCR
        ocr_result = ocr_reader.readtext(plate_crop)
        plate_number = ocr_result[0][1] if ocr_result else "UNKNOWN"

        plate_texts.append(plate_number)

        # Draw
        cv2.rectangle(frame, (x1,y1), (x2,y2), (255,0,0), 2)
        cv2.putText(frame, plate_number, (x1, y1-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)

    cv2.putText(frame, f"Plates Count: {len(unique_plates)}",
                (20,40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 3)

    cv2.imshow("ANPR with OCR", frame)
    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()

print("Detected Plate Numbers:")
for p in plate_texts:
    print(p)
