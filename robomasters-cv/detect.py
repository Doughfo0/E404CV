from ultralytics import YOLO
import cv2 
import numpy as np 

model = YOLO("runs/detect/runs/robomasters/weights/best.pt")

IMAGE_CENTER_X = 320
IMAGE_CENTER_Y = 240

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

while True:
    ret, frames = cap.read()
    if not ret:
        break

    results = model.predict(source=frames, conf=0.3, verbose=False)
    boxes = results[0].boxes

    # draw image centre crosshairs 
    cv2.drawMarker(frames, (IMAGE_CENTER_X, IMAGE_CENTER_Y),
                   (255, 255, 255), cv2.MARKER_CROSS, 20, 2)

    if boxes is not None and len(boxes) > 0:
        best_box = None
        best_dist = float('inf')

        #box centre closest to image centre
        for box in boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            cx = int((x1 + x2) / 2)
            cy = int((y1 + y2) / 2)
            dist = np.sqrt((cx - IMAGE_CENTER_X)**2 + (cy - IMAGE_CENTER_Y)**2)
            if dist < best_dist:
                best_dist = dist
                best_box = (x1, y1, x2, y2, cx, cy)

        # offset
        x1, y1, x2, y2, cx, cy = best_box
        offset_x = cx - IMAGE_CENTER_X
        offset_y = cy - IMAGE_CENTER_Y

        # Draw crosshair on target center
        cv2.drawMarker(frames, (cx, cy),
                        (0, 0, 255), cv2.MARKER_CROSS, 20, 2)

        # Draw line from image center to target center
        cv2.line(frames, (IMAGE_CENTER_X, IMAGE_CENTER_Y), (cx, cy),
                    (0, 255, 255), 1)

        # Display offset
        cv2.putText(frames, f"Offset: ({offset_x}, {offset_y})",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(frames, f"Dist: {best_dist:.1f}px",
                        (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        print(f"Target: ({cx}, {cy}) | Offset: ({offset_x}, {offset_y})")
    else:
        cv2.putText(frames, "No target detected",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

    cv2.imshow("RoboMasters Detection", frames)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
