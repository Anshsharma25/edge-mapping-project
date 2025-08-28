# src/pipeline.py
import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.interpolate import UnivariateSpline

def preprocess(img, use_clahe=True, bilateral=True):
    if img is None:
        raise ValueError("img is None")
    if len(img.shape) == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img.copy()
    if use_clahe:
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        gray = clahe.apply(gray)
    if bilateral:
        gray = cv2.bilateralFilter(gray, d=7, sigmaColor=75, sigmaSpace=75)
    return gray

def edge_maps(gray, canny_thresh1=50, canny_thresh2=150):
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.sqrt(gx*gx + gy*gy)
    grad = np.uint8(255.0 * (grad / (grad.max()+1e-8)))
    edges = cv2.Canny(gray, canny_thresh1, canny_thresh2)
    return edges, grad

def per_column_contour(edge_map, mode='bottom'):
    h, w = edge_map.shape
    contour = np.full(w, np.nan, dtype=np.float32)
    for x in range(w):
        ys = np.where(edge_map[:, x] > 0)[0]
        if ys.size:
            contour[x] = ys.max() if mode=='bottom' else ys.min()
    return contour

def fill_and_smooth(contour, smoothing_sigma=3, spline_s=1.0):
    w = contour.size
    xs = np.arange(w)
    valid = ~np.isnan(contour)
    if valid.sum() < 2:
        return np.full_like(contour, np.nanmean(contour) if np.any(valid) else w//2)
    interp = np.interp(xs, xs[valid], contour[valid])
    try:
        spl = UnivariateSpline(xs[valid], contour[valid], s=spline_s)
        smooth_vals = spl(xs)
    except Exception:
        smooth_vals = interp
    return gaussian_filter1d(smooth_vals, sigma=smoothing_sigma)

def crop_between(top_contour, bottom_contour, img):
    h, w = img.shape[:2]
    top = np.clip(np.round(top_contour).astype(int), 0, h-1)
    bottom = np.clip(np.round(bottom_contour).astype(int), 0, h-1)
    top2 = np.minimum(top, bottom)
    bottom2 = np.maximum(top, bottom)
    ymin = max(0, top2.min())
    ymax = min(h-1, bottom2.max())
    return img[ymin:ymax+1, :], ymin, ymax

def denoise_region(region, is_color=False, h_gray=10, h_color=10):
    """
    Denoise region using OpenCV's fastNlMeans functions.
      - is_color: True for BGR color images
      - h_gray: strength for grayscale denoising
      - h_color: strength for color denoising (both luminance and color)
    Returns uint8 image of same shape.
    """
    if region is None or region.size == 0:
        return region
    # ensure contiguous uint8
    region = np.ascontiguousarray(region)
    if is_color and region.ndim == 3:
        # parameters: src, dst, h, hColor, templateWindowSize, searchWindowSize
        # smaller templateWindowSize / searchWindowSize are faster; tweak h/h_color for strength
        den = cv2.fastNlMeansDenoisingColored(region, None, h=h_color, hColor=h_color,
                                              templateWindowSize=7, searchWindowSize=21)
        return den
    else:
        den = cv2.fastNlMeansDenoising(region, None, h=h_gray,
                                       templateWindowSize=7, searchWindowSize=21)
        return den
