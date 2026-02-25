import cv2 as cv
from ultralytics import YOLO
import torch
import numpy as np

model = YOLO("yolo26x.pt")

vid_path = "Rec_0016.mp4"
object_classes = [0, 15, 16, 19] # 0-person, 15-cat, 16-dog, 19-cow
start_min = 0.7
end_min = 2.0
# start_min = 2.4

cap = cv.VideoCapture(vid_path)

fps = cap.get(cv.CAP_PROP_FPS)
w = int(cap.get(cv.CAP_PROP_FRAME_WIDTH))
h = int(cap.get(cv.CAP_PROP_FRAME_HEIGHT))

start_frame = int(start_min * 60 * fps)
end_frame = int(end_min * 60 * fps)
cap.set(cv.CAP_PROP_POS_FRAMES, start_frame)

codec = cv.VideoWriter.fourcc(*'mp4v')
out = cv.VideoWriter("output.mp4", codec, fps, (1280, 720))

track_polygon = np.array([
    [200, 720],  # Bottom Left
    [500, 300],  # Top Left
    [600, 300],  # Top Right
    [850, 720]   # Bottom Right
], np.int32)

current_frame = start_frame

while cap.isOpened():
    success, frame = cap.read()
    if not success: break
    
    frame = cv.resize(frame, (1280, 720))

    # gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
    # blurred = cv.GaussianBlur(gray, (19, 19), 1.5)
    # canny = cv.Canny(blurred, 100, 150)

    # canny_color = cv.cvtColor(canny, cv.COLOR_GRAY2BGR)

    # stacked_frame = cv.add(frame, canny_color)
    results = model.predict(source=frame, conf=0.15, classes=object_classes, verbose=False)

    anomaly_on_track = False

    for box in results[0].boxes:
        coords = box.xyxy[0].tolist()
        x_mid = (coords[0] + coords[2]) / 2
        y_mid = (coords[1] + coords[3]) / 2
        
        is_inside = cv.pointPolygonTest(track_polygon, (x_mid, y_mid), False)

        if is_inside >= 0:
            anomaly_on_track = True
            cv.rectangle(frame, (int(coords[0]), int(coords[1])), (int(coords[2]), int(coords[3])), (0, 0, 255), 3)
            cv.putText(frame, "ANOMALY ON TRACK!", (int(coords[0]), int(coords[1]-10)), 
                       cv.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

    cv.polylines(frame, [track_polygon], isClosed=True, color=(255, 255, 0), thickness=2)

    status_text = "DANGER" if anomaly_on_track else "SAFE"
    color = (0, 0, 255) if anomaly_on_track else (0, 255, 0)
    cv.putText(frame, f"Status: {status_text}", (50, 50), cv.FONT_HERSHEY_COMPLEX, 1, color, 3)
    
    # annotated_frame = results[0].plot(img=stacked_frame)
    annotated_frame = results[0].plot(img=frame)

    cv.imshow("Simple Stack", annotated_frame)
    
    if cv.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
out.release()
cv.destroyAllWindows()