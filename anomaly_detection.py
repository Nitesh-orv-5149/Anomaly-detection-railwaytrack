import cv2 as cv
from ultralytics import YOLO
from anomaly_gps import calc_anomaly_gps

curr_roll, curr_yaw, curr_pitch = 0, 45, -90 # Looking straight down
curr_lat, curr_lon, curr_alt = 10.7589, 78.8132, 30.0
CAM_FOV = 84

model = YOLO("yolov8m.pt")
vid_path = "Rec_0016.mp4"
object_classes = [0, 15, 16, 19] 
start_min = 0.7
end_min = 2.0

cap = cv.VideoCapture(vid_path)

fps = cap.get(cv.CAP_PROP_FPS)
w = int(cap.get(cv.CAP_PROP_FRAME_WIDTH)) 
h = int(cap.get(cv.CAP_PROP_FRAME_HEIGHT))

start_frame = int(start_min * 60 * fps)
end_frame = int(end_min * 60 * fps)
cap.set(cv.CAP_PROP_POS_FRAMES, start_frame)

codec = cv.VideoWriter.fourcc(*'mp4v')
out = cv.VideoWriter("output.mp4", codec, fps, (1280, 720))

current_frame = start_frame

while cap.isOpened() and current_frame < end_frame:
    success, frame = cap.read()

    if success:
        frame = cv.resize(frame, (1280, 720))

        # blurred_frame = cv.GaussianBlur(frame, (15, 11), 1)
        # canny_frame = cv.Canny(blurred_frame, 100, 150)
        
        results = model.predict(source=frame, conf=0.15, classes=object_classes, verbose=False)
        annotated_frame = results[0].plot()
        

        if results[0].boxes == None:
            break

        if len(results[0].boxes) > 0 :
            for box in results[0].boxes:
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                bx = (x1 + x2) / 2
                by = y2

                # Calculate GPS
                lat, lon = calc_anomaly_gps(
                    w, h, CAM_FOV, 
                    bx, by, curr_roll, curr_yaw, curr_pitch, 
                    curr_lat, curr_lon, curr_alt
                )

                # Display GPS on frame
                gps_text = f"Lat: {lat:.6f}, Lon: {lon:.6f}"
                cv.putText(annotated_frame, gps_text, (int(x1), int(y1) - 10), 
                        cv.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                print(f"Anomaly at {gps_text}")

                status_text = f"Anomaly at {gps_text}"
                status_color = (0, 0, 255)
        else:
            print("safe")
            status_text = "safe"
            status_color = (0, 255, 0)

        frame_Status = f"{current_frame}/{end_frame}"
        print(frame_Status)
        
        cv.putText(annotated_frame, status_text, (50,50), cv.FONT_HERSHEY_COMPLEX, 1, status_color, 3)
        # cv.imshow("canny", canny_frame)
        cv.imshow("anomaly detection", annotated_frame)
        

        current_frame += 1

        if cv.waitKey(1) & 0xFF == ord("q"):
            break

    else:
        break

cap.release()
cv.destroyAllWindows()


