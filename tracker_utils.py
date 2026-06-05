import cv2
import numpy as np

# A premium color palette with highly distinct, vibrant colors
COLOR_PALETTE = [
    (0, 240, 255),   # Bright Neon Cyan
    (255, 0, 127),   # Hot Magenta
    (0, 255, 127),   # Electric Lime Green
    (255, 170, 0),   # Neon Orange
    (140, 0, 255),   # Radiant Violet
    (255, 230, 0),   # Yellow Glow
    (0, 102, 255),   # Cyberpunk Blue
    (255, 71, 71),    # Coral Red
    (34, 255, 206),   # Mint Green
    (240, 128, 128)  # Pastel Red
]

def get_track_color(track_id):
    """
    Returns a consistent, beautiful RGB color for a given track ID.
    """
    return COLOR_PALETTE[int(track_id) % len(COLOR_PALETTE)]

def draw_glowing_bbox(img, bbox, label, score, track_id, color, draw_label=True):
    """
    Draws a premium glowing bounding box with rounded corners and a semi-transparent fill.
    img: input OpenCV image (numpy array, BGR)
    bbox: list or array [x1, y1, x2, y2]
    label: string description of the class
    score: confidence score (float)
    track_id: unique ID of the track
    color: BGR tuple for the primary color
    """
    h_img, w_img = img.shape[:2]
    x1, y1, x2, y2 = map(int, bbox)
    
    # Ensure coordinates are within image boundaries
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w_img - 1, x2), min(h_img - 1, y2)
    
    if x2 <= x1 or y2 <= y1:
        return img

    # 1. Semi-transparent background overlay inside the bounding box
    overlay = img.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), color, -1)
    alpha = 0.08  # subtle glow fill
    cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)

    # 2. Glowing outer shadow effect (draw a thicker, highly transparent border)
    glow = img.copy()
    cv2.rectangle(glow, (x1, y1), (x2, y2), color, 4)
    cv2.addWeighted(glow, 0.35, img, 0.65, 0, img)

    # 3. Primary sharp border
    cv2.rectangle(img, (x1, y1), (x2, y2), color, 1)

    # 4. Rounded corner accents for a high-tech premium feel
    corner_len = min(20, int((x2 - x1) * 0.15), int((y2 - y1) * 0.15))
    if corner_len > 3:
        # Top-Left Corner
        cv2.line(img, (x1, y1), (x1 + corner_len, y1), color, 3)
        cv2.line(img, (x1, y1), (x1, y1 + corner_len), color, 3)
        # Top-Right Corner
        cv2.line(img, (x2, y1), (x2 - corner_len, y1), color, 3)
        cv2.line(img, (x2, y1), (x2, y1 + corner_len), color, 3)
        # Bottom-Left Corner
        cv2.line(img, (x1, y2), (x1 + corner_len, y2), color, 3)
        cv2.line(img, (x1, y2), (x1, y2 - corner_len), color, 3)
        # Bottom-Right Corner
        cv2.line(img, (x2, y2), (x2 - corner_len, y2), color, 3)
        cv2.line(img, (x2, y2), (x2, y2 - corner_len), color, 3)

    # 5. Label Rendering (High-contrast tag)
    if draw_label:
        text = f"ID:{track_id} | {label} {score:.0%}"
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.45
        thickness = 1
        
        # Get text dimensions
        (tw, th), baseline = cv2.getTextSize(text, font, font_scale, thickness)
        
        # Position label above the box if there's room, otherwise inside
        label_y1 = max(0, y1 - th - 8)
        label_y2 = label_y1 + th + 8
        label_x1 = x1
        label_x2 = x1 + tw + 10
        
        # Keep label on screen
        if label_x2 > w_img:
            label_x2 = w_img - 2
            label_x1 = max(0, label_x2 - tw - 10)
            
        if y1 - th - 8 < 0:
            label_y1 = y1
            label_y2 = y1 + th + 8
            
        # Draw solid black background tag with a thin colorful border
        cv2.rectangle(img, (label_x1, label_y1), (label_x2, label_y2), (15, 15, 15), -1)
        cv2.rectangle(img, (label_x1, label_y1), (label_x2, label_y2), color, 1)
        
        # Render glowing text
        cv2.putText(img, text, (label_x1 + 5, label_y2 - 5), font, font_scale, (255, 255, 255), thickness, cv2.LINE_AA)

    return img

def draw_motion_trail(img, track_id, history_dict, color, max_trail_len=30):
    """
    Draws a fading movement history trail behind a tracked object.
    history_dict: dictionary mapping track_id to a list of (cx, cy) tuples
    """
    if track_id not in history_dict or len(history_dict[track_id]) < 2:
        return img
        
    pts = history_dict[track_id]
    num_pts = len(pts)
    
    # We draw line segments between historical points, making them thinner and more transparent towards the past
    for i in range(1, num_pts):
        pt1 = pts[i-1]
        pt2 = pts[i]
        
        # Calculate thickness and opacity multiplier
        # 1.0 is current, 0.0 is oldest
        factor = float(i) / num_pts
        thickness = int(max(1, factor * 3))
        
        # Blend the segment color with black or make transparent using weighted sum
        segment_color = tuple([int(c * factor) for c in color])
        
        cv2.line(img, pt1, pt2, segment_color, thickness, cv2.LINE_AA)
        
        # Draw a small indicator circle at the current/newest position
        if i == num_pts - 1:
            cv2.circle(img, pt2, 4, color, -1, cv2.LINE_AA)
            cv2.circle(img, pt2, 6, (255, 255, 255), 1, cv2.LINE_AA)
            
    return img

def draw_hud(img, fps, active_count, cumulative_count, selected_tracker, current_class_distribution=None):
    """
    Renders a premium dashboard HUD (Heads-Up Display) directly on the video frame.
    Suitable for local webcam mode or displaying output with a tech-heavy aesthetic.
    """
    h_img, w_img = img.shape[:2]
    
    # 1. Top HUD bar background (frosted blur effect simulation)
    hud_h = 60
    overlay = img.copy()
    cv2.rectangle(overlay, (0, 0), (w_img, hud_h), (10, 10, 15), -1)
    cv2.addWeighted(overlay, 0.75, img, 0.25, 0, img)
    
    # Top HUD Accent bar
    cv2.line(img, (0, hud_h), (w_img, hud_h), (0, 240, 255), 1)
    
    # 2. Text parameters
    font = cv2.FONT_HERSHEY_SIMPLEX
    
    # Label: FPS
    cv2.putText(img, "FPS", (15, 22), font, 0.4, (120, 120, 120), 1, cv2.LINE_AA)
    fps_color = (0, 255, 127) if fps > 20 else ((0, 255, 255) if fps > 10 else (0, 0, 255))
    cv2.putText(img, f"{fps:.1f}", (15, 45), font, 0.7, fps_color, 2, cv2.LINE_AA)
    
    # Label: ACTIVE OBJECTS
    cv2.putText(img, "ACTIVE OBJECTS", (120, 22), font, 0.4, (120, 120, 120), 1, cv2.LINE_AA)
    cv2.putText(img, f"{active_count:02d}", (120, 45), font, 0.7, (0, 240, 255), 2, cv2.LINE_AA)
    
    # Label: TOTAL TRACKED
    cv2.putText(img, "TOTAL DETECTED", (280, 22), font, 0.4, (120, 120, 120), 1, cv2.LINE_AA)
    cv2.putText(img, f"{cumulative_count:03d}", (280, 45), font, 0.7, (255, 0, 127), 2, cv2.LINE_AA)
    
    # Label: SYSTEM ENGINE
    cv2.putText(img, "TRACKING ENGINE", (w_img - 220, 22), font, 0.4, (120, 120, 120), 1, cv2.LINE_AA)
    cv2.putText(img, selected_tracker.upper(), (w_img - 220, 45), font, 0.6, (255, 170, 0), 2, cv2.LINE_AA)
    
    # Elegant active recording blink indicator (Webcam or running)
    blink = int(cv2.getTickCount() / cv2.getTickFrequency() * 2) % 2
    if blink == 0:
        cv2.circle(img, (w_img - 25, 33), 6, (0, 0, 255), -1, cv2.LINE_AA)
    else:
        cv2.circle(img, (w_img - 25, 33), 6, (50, 50, 80), -1, cv2.LINE_AA)
        
    cv2.circle(img, (w_img - 25, 33), 8, (0, 0, 255), 1, cv2.LINE_AA)
    
    return img
