import cv2
import numpy as np
from focus_metrics import frequency_domain_blur_measure, other_focus_measure, unsharp_mask
from video_utils import get_roi_central, get_roi_matrix, draw_rois_on_frame, save_video_with_rois
from plots import plot_metric_curve

VIDEO_PATH = "focus_video.mov"

# Parámetros de ROI central
ROI_PERCENTS = [0.05, 0.10]  # 5% y 10%

# Parámetros de matrices de enfoque
MATRIX_SHAPES = [(3,3), (5,5), (7,5)]

# Experimentos a realizar
EXPERIMENTS = [
    ("full_frame", "Todo el frame", lambda f, w, h: [(0,0,w,h)]),
    ("roi_central_5", "ROI central 5%", lambda f, w, h: [get_roi_central(f, 0.05)]),
    ("roi_central_10", "ROI central 10%", lambda f, w, h: [get_roi_central(f, 0.10)])
]
for shape in MATRIX_SHAPES:
    EXPERIMENTS.append((f"matrix_{shape[0]}x{shape[1]}", f"Matriz {shape[0]}x{shape[1]}", lambda f, w, h, s=shape: get_roi_matrix(f, s)))

def main():
    cap = cv2.VideoCapture(VIDEO_PATH)
    ret, frame = cap.read()
    if not ret:
        print("No se pudo leer el video.")
        return
    height, width = frame.shape[:2]
    cap.release()

    # Procesar para ambas métricas
    for metric_fn, metric_name in [
        (frequency_domain_blur_measure, "FM (Frequency Domain)"),
        (other_focus_measure, "Tenengrad")
    ]:
        for exp_id, exp_label, roi_func in EXPERIMENTS:
            print(f"Procesando {exp_label} con {metric_name}...")
            metric_vals = process_video(VIDEO_PATH, lambda f: roi_func(f, width, height), metric_fn)
            max_idx = int(np.argmax(metric_vals))
            # Guardar curva
            plot_metric_curve(
                metric_vals,
                f"{exp_label} - {metric_name}",
                save_path=f"curva_{exp_id}_{metric_name.replace(' ', '_').replace('(', '').replace(')', '').lower()}.png",
                highlight_idx=max_idx
            )
            # Guardar video con ROI/matriz superpuesta
            if "matrix" in exp_id:
                rois = roi_func(frame, width, height)
            else:
                rois = roi_func(frame, width, height)
            save_video_with_rois(
                VIDEO_PATH,
                rois,
                metric_vals,
                f"output_{exp_id}_{metric_name.replace(' ', '_').replace('(', '').replace(')', '').lower()}.mp4"
            )
            # Guardar video con unsharp masking
            aplicar_unsharp_masking(
                VIDEO_PATH,
                rois,
                metric_vals,
                f"output_{exp_id}_{metric_name.replace(' ', '_').replace('(', '').replace(')', '').lower()}_unsharp.mp4"
            )

def process_video(video_path, roi_func, metric_fn):
    cap = cv2.VideoCapture(video_path)
    metrics = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        rois = roi_func(frame)
        values = [metric_fn(frame[y:y+h, x:x+w]) for (x,y,w,h) in rois]
        metrics.append(np.mean(values))
    cap.release()
    return metrics

def aplicar_unsharp_masking(video_path, rois, metrics, out_path):
    cap = cv2.VideoCapture(video_path)
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    fps = cap.get(cv2.CAP_PROP_FPS)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out = cv2.VideoWriter(out_path, fourcc, fps, (w, h))
    max_idx = int(np.argmax(metrics))
    idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if idx == max_idx:
            for (x, y, rw, rh) in rois:
                roi = frame[y:y+rh, x:x+rw]
                sharpened = unsharp_mask(roi)
                frame[y:y+rh, x:x+rw] = sharpened
        out.write(frame)
        idx += 1
    cap.release()
    out.release()

if __name__ == "__main__":
    main()
