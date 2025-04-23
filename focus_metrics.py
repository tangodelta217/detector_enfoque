import numpy as np
import cv2

def frequency_domain_blur_measure(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape)==3 else img
    f = np.fft.fft2(gray)
    fshift = np.fft.fftshift(f)
    af = np.abs(fshift)
    M = np.max(af)
    thres = M / 1000
    TH = np.sum(af > thres)
    FM = TH / (gray.shape[0] * gray.shape[1])
    return FM

# Placeholder para otra métrica (por ejemplo, Tenengrad)
def other_focus_measure(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape)==3 else img
    sobel_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    fm = np.mean(sobel_x**2 + sobel_y**2)
    return fm

# Unsharp masking para expandir la zona de enfoque
def unsharp_mask(img, ksize=(5,5), sigma=1.0, amount=1.5, threshold=0):
    blurred = cv2.GaussianBlur(img, ksize, sigma)
    sharpened = float(amount + 1) * img - float(amount) * blurred
    sharpened = np.maximum(sharpened, np.zeros(sharpened.shape))
    sharpened = np.minimum(sharpened, 255 * np.ones(sharpened.shape))
    sharpened = sharpened.round().astype(np.uint8)
    if threshold > 0:
        low_contrast_mask = np.abs(img - blurred) < threshold
        np.copyto(sharpened, img, where=low_contrast_mask)
    return sharpened
