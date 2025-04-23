import cv2
import numpy as np

def get_roi_central(frame, percent):
    h, w = frame.shape[:2]
    roi_w = int(w * percent ** 0.5)
    roi_h = int(h * percent ** 0.5)
    x = w // 2 - roi_w // 2
    y = h // 2 - roi_h // 2
    return (x, y, roi_w, roi_h)

def get_roi_matrix(frame, shape):
    h, w = frame.shape[:2]
    n_rows, n_cols = shape
    rois = []
    roi_h = h // n_rows
    roi_w = w // n_cols
    for i in range(n_rows):
        for j in range(n_cols):
            x = j * roi_w
            y = i * roi_h
            rois.append((x, y, roi_w, roi_h))
    return rois

def draw_rois_on_frame(frame, rois, max_focus_indices):
    out = frame.copy()
    for idx, (x, y, w, h) in enumerate(rois):
        color = (0,255,0) if idx in max_focus_indices else (0,0,255)
        cv2.rectangle(out, (x, y), (x+w, y+h), color, 2)
    return out

def save_video_with_rois(video_path, rois, metrics, out_path):
    cap = cv2.VideoCapture(video_path)
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    fps = cap.get(cv2.CAP_PROP_FPS)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out = cv2.VideoWriter(out_path, fourcc, fps, (w, h))
    max_idx = np.argmax(metrics)
    idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        # Verde si es el frame de máximo enfoque, rojo si no
        color = (0,255,0) if idx == max_idx else (0,0,255)
        for (x, y, rw, rh) in rois:
            cv2.rectangle(frame, (x, y), (x+rw, y+rh), color, 2)
        out.write(frame)
        idx += 1
    cap.release()
    out.release()
