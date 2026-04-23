from ultralytics import YOLO
import pyrealsense2 as rs
import cv2 
import numpy as np 

model = YOLO("runs/detect/runs/robomasters/weights/best.pt")

IMAGE_CENTER_X = 320
IMAGE_CENTER_Y = 240

pipeline = rs.pipeline()
config = rs.config()

config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)

pipeline.start(config)

try:
    while True:
        frames = pipeline.wait_for_frames()
        color_frame = frames.get_color_frame()
        depth_frame = frames.get_depth_frame()

        if not color_frame or not depth_frame:
            continue

        color_image = np.asanyarray(color_frame.get_data())
        depth_image = np.asanyarray(depth_frame.get_data())

        results = model.predict(source=color_image, conf=0.5)

        boxes = results[0].boxes
        annotated_frame = results[0].plot()

        # draw image centre crosshairs 
        cv2.drawMarker(annotated_frame, (IMAGE_CENTER_X, IMAGE_CENTER_Y),
                    (255, 255, 255), cv2.MARKER_CROSS, 20, 2)

        if boxes is not None and len(boxes) > 0:
            
            best_box = None
            best_dist = float('inf')

            #box centre closest to image centre
            for box in boxes:
                if int(box.cls.item()) != 1:
                    continue

                x1, y1, x2, y2 = box.xyxy[0].tolist()
                cx = int((x1 + x2) / 2)
                cy = int((y1 + y2) / 2)
                dist = np.sqrt((cx - IMAGE_CENTER_X)**2 + (cy - IMAGE_CENTER_Y)**2)
                if dist < best_dist:
                    best_dist = dist
                    best_box = (x1, y1, x2, y2, cx, cy)

            # offset
            if best_box is not None:
                x1, y1, x2, y2, cx, cy = best_box
                offset_x = cx - IMAGE_CENTER_X
                offset_y = cy - IMAGE_CENTER_Y

                # Draw crosshair on target center
                cv2.drawMarker(annotated_frame, (cx, cy),
                                (0, 0, 255), cv2.MARKER_CROSS, 20, 2)

                # Draw line from image center to target center
                cv2.line(annotated_frame, (IMAGE_CENTER_X, IMAGE_CENTER_Y), (cx, cy),
                            (0, 255, 255), 1)

                # Display offset
                cv2.putText(annotated_frame, f"Offset: ({offset_x}, {offset_y})",
                                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                cv2.putText(annotated_frame, f"Dist: {best_dist:.1f}px",
                                (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

                print(f"Target: ({cx}, {cy}) | Offset: ({offset_x}, {offset_y})")
            else:
                cv2.putText(annotated_frame, "No class 1 target detected",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        else:
            cv2.putText(annotated_frame, "No target detected",
                            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        cv2.imshow("RoboMasters Detection", annotated_frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

except Exception as e:
    print(f"Error: {e}")
finally:
    pipeline.stop()
    cv2.destroyAllWindows()