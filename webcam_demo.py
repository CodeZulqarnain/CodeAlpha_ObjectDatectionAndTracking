import cv2
import time
import numpy as np
from ultralytics import YOLO
from sort import Sort
import tracker_utils as tu

def main():
    print("=" * 60)
    print("      REAL-TIME OBJECT DETECTION & TRACKING SYSTEMS      ")
    print("=" * 60)
    print("Loading AI Model (YOLO11 Nano)... Please wait.")
    
    # Load YOLO model
    # It will automatically download the model file (yolo11n.pt, ~11MB) if not present
    try:
        model = YOLO("yolo11n.pt")
    except Exception as e:
        print(f"Error loading YOLO11. Falling back to YOLOv8. Detail: {e}")
        model = YOLO("yolov8n.pt")
        
    print("Model initialized successfully.")
    
    # Initialize trackers
    # For custom SORT tracker:
    custom_tracker = Sort(max_age=15, min_hits=2, iou_threshold=0.3)
    
    # Available Trackers
    trackers_list = ["custom_sort", "botsort", "bytetrack"]
    tracker_index = 0
    selected_tracker = trackers_list[tracker_index]
    
    # Visual options
    draw_trails = True
    draw_labels = True
    selected_classes = None  # None tracks all classes, e.g., [0, 2] tracks only person & car
    
    # Track path trails history dictionary: {track_id: [(cx, cy), ...]}
    history_dict = {}
    max_trail_len = 30
    
    # Keep track of unique seen track IDs (to count total detected objects)
    seen_track_ids = set()
    
    # Setup OpenCV webcam video capture (index 0 is the default system camera)
    print("\nAttempting to open camera index 0...")
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("[WARNING] Could not open camera at index 0. Trying camera index 1...")
        cap = cv2.VideoCapture(1)
        if not cap.isOpened():
            print("[ERROR] No working camera detected. Running demo using dummy source...")
            print("Please ensure your webcam is connected and not being used by another application.")
            print("Alternatively, you can run Streamlit to upload a video file.")
            cap.release()
            return

    # Set camera resolution (standard HD)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    
    print("\nCamera initialized successfully.")
    print("\nINTERACTIVE HOTKEYS:")
    print("  'q' : Quit/Exit application")
    print("  't' : Toggle motion trails (Currently: ON)")
    print("  'l' : Toggle text labels & confidence (Currently: ON)")
    print("  's' : Switch Tracking Algorithm (SORT / BoT-SORT / ByteTrack)")
    print("  'c' : Reset tracking statistics")
    print("-" * 60)
    print("Starting processing loop. Press 'q' in the camera window to exit.")
    
    prev_time = 0
    fps = 0.0
    
    # OpenCV window settings
    window_name = "AI Real-Time Object Tracker"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    
    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            print("[WARNING] Empty frame received from webcam. Re-trying...")
            continue
            
        current_time = time.time()
        # Smooth FPS calculation
        if prev_time > 0:
            fps = 0.9 * fps + 0.1 * (1.0 / (current_time - prev_time))
        else:
            fps = 30.0
        prev_time = current_time
        
        active_track_ids = []
        
        # 1. Run YOLO inference and tracking
        if selected_tracker == "custom_sort":
            # For custom SORT, we run standard detection first, then feed bounding boxes into our custom tracker
            results = model(frame, conf=0.35, iou=0.45, classes=selected_classes, verbose=False)
            
            if len(results) > 0 and len(results[0].boxes) > 0:
                boxes = results[0].boxes
                
                # Get raw box details
                # convert coordinates to CPU numpy arrays
                xyxy = boxes.xyxy.cpu().numpy()
                scores = boxes.conf.cpu().numpy()
                cls_ids = boxes.cls.cpu().numpy()
                
                # Update our custom SORT tracker
                tracked_objects = custom_tracker.update(xyxy, cls_ids, scores)
                
                # Annotate tracked objects
                for obj in tracked_objects:
                    x1, y1, x2, y2, track_id, class_id, score = obj
                    track_id = int(track_id)
                    class_id = int(class_id)
                    
                    seen_track_ids.add(track_id)
                    active_track_ids.append(track_id)
                    
                    # Store center point for movement trails
                    cx, cy = int((x1 + x2) / 2), int((y1 + y2) / 2)
                    if track_id not in history_dict:
                        history_dict[track_id] = []
                    history_dict[track_id].append((cx, cy))
                    if len(history_dict[track_id]) > max_trail_len:
                        history_dict[track_id].pop(0)
                        
                    # Draw visual items
                    color = tu.get_track_color(track_id)
                    label = model.names.get(class_id, "unknown")
                    
                    # Draw box
                    frame = tu.draw_glowing_bbox(frame, [x1, y1, x2, y2], label, score, track_id, color, draw_labels)
                    
                    # Draw motion trail
                    if draw_trails:
                        frame = tu.draw_motion_trail(frame, track_id, history_dict, color, max_trail_len)
            else:
                # Still call update to advance SORT internal frames
                custom_tracker.update(np.empty((0, 4)))
                
        else:
            # Use Ultralytics built-in tracking (BoT-SORT or ByteTrack)
            tracker_cfg = "botsort.yaml" if selected_tracker == "botsort" else "bytetrack.yaml"
            
            # Run tracker
            results = model.track(frame, persist=True, tracker=tracker_cfg, 
                                  conf=0.35, iou=0.45, classes=selected_classes, verbose=False)
            
            if len(results) > 0 and len(results[0].boxes) > 0:
                boxes = results[0].boxes
                
                # If boxes are tracked, they will have .id attribute
                if boxes.id is not None:
                    xyxy = boxes.xyxy.cpu().numpy()
                    scores = boxes.conf.cpu().numpy()
                    cls_ids = boxes.cls.cpu().numpy()
                    track_ids = boxes.id.cpu().numpy().astype(int)
                    
                    for i in range(len(xyxy)):
                        x1, y1, x2, y2 = xyxy[i]
                        track_id = int(track_ids[i])
                        class_id = int(cls_ids[i])
                        score = float(scores[i])
                        
                        seen_track_ids.add(track_id)
                        active_track_ids.append(track_id)
                        
                        # Store center point for movement trails
                        cx, cy = int((x1 + x2) / 2), int((y1 + y2) / 2)
                        if track_id not in history_dict:
                            history_dict[track_id] = []
                        history_dict[track_id].append((cx, cy))
                        if len(history_dict[track_id]) > max_trail_len:
                            history_dict[track_id].pop(0)
                            
                        # Draw visual items
                        color = tu.get_track_color(track_id)
                        label = model.names.get(class_id, "unknown")
                        
                        # Draw box
                        frame = tu.draw_glowing_bbox(frame, [x1, y1, x2, y2], label, score, track_id, color, draw_labels)
                        
                        # Draw motion trail
                        if draw_trails:
                            frame = tu.draw_motion_trail(frame, track_id, history_dict, color, max_trail_len)
                            
        # Clean up history dict for objects that are no longer active to save memory
        # Only keep trails of tracks that were active recently (within last 30 frames)
        for tid in list(history_dict.keys()):
            if tid not in active_track_ids and len(history_dict[tid]) > 0:
                # Slowly remove history trail elements if inactive
                history_dict[tid].pop(0)
                if len(history_dict[tid]) == 0:
                    del history_dict[tid]
                    
        # Render heads-up dashboard directly on top of frame
        frame = tu.draw_hud(frame, fps, len(active_track_ids), len(seen_track_ids), selected_tracker)
        
        # Display the visual frame window
        cv2.imshow(window_name, frame)
        
        # Capture keyboard triggers
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('t'):
            draw_trails = not draw_trails
            print(f"[INFO] Motion trails toggled: {'ON' if draw_trails else 'OFF'}")
        elif key == ord('l'):
            draw_labels = not draw_labels
            print(f"[INFO] Labels & confidence toggled: {'ON' if draw_labels else 'OFF'}")
        elif key == ord('s'):
            # Cycle through trackers
            tracker_index = (tracker_index + 1) % len(trackers_list)
            selected_tracker = trackers_list[tracker_index]
            history_dict.clear() # clear tracks to prevent ID overlapping between trackers
            print(f"[INFO] Switched to tracker: {selected_tracker.upper()}")
        elif key == ord('c'):
            seen_track_ids.clear()
            history_dict.clear()
            print("[INFO] Reset statistics and unique seen track count.")
            
    # Release camera resource and destroy visual windows
    cap.release()
    cv2.destroyAllWindows()
    print("\nApplication closed successfully.")
    print("=" * 60)

if __name__ == "__main__":
    main()
