# src/run_batch.py
import os
import glob
import cv2
import numpy as np
from pipeline import preprocess, edge_maps, per_column_contour, fill_and_smooth, crop_between, denoise_region

def draw_contour_overlay(img, contour, color=(0,0,255), thickness=2):
    out = img.copy()
    pts = [(int(round(x)), int(round(y))) for x,y in enumerate(contour) if np.isfinite(y)]
    if len(pts) >= 2:
        for i in range(len(pts)-1):
            cv2.line(out, pts[i], pts[i+1], color, thickness, cv2.LINE_AA)
    return out

def process_and_save(path, out_base_dir):
    img = cv2.imread(path)
    if img is None:
        print("WARN: failed to read", path)
        return
    gray = preprocess(img)
    edges, grad = edge_maps(gray, 40, 120)
    bottom_raw = per_column_contour(edges, 'bottom')
    top_raw = per_column_contour(edges, 'top')
    bottom = fill_and_smooth(bottom_raw)
    top = fill_and_smooth(top_raw)
    top = np.minimum(top, bottom - 3)

    overlay = draw_contour_overlay(img, bottom, (0,0,255))
    overlay = draw_contour_overlay(overlay, top, (0,255,0))

    crop, ymin, ymax = crop_between(top, bottom, img)
    den = denoise_region(crop, is_color=(img.ndim==3))

    # create output subfolders
    base = os.path.splitext(os.path.basename(path))[0]
    overlays_dir = os.path.join(out_base_dir, "overlays")
    crops_dir = os.path.join(out_base_dir, "crops")
    denoised_dir = os.path.join(out_base_dir, "denoised")
    os.makedirs(overlays_dir, exist_ok=True)
    os.makedirs(crops_dir, exist_ok=True)
    os.makedirs(denoised_dir, exist_ok=True)

    cv2.imwrite(os.path.join(overlays_dir, base + "_overlay.png"), overlay)
    cv2.imwrite(os.path.join(crops_dir, base + "_crop.png"), crop)
    cv2.imwrite(os.path.join(denoised_dir, base + "_denoised.png"), den)

if __name__ == "__main__":
    # edit this input folder to match your images folder
    in_dir = r"D:\edge-mapping-project\data\raw"

    # compute outputs folder next to project root: D:\edge-mapping-project\outputs
    out_dir = os.path.abspath(os.path.join(os.path.dirname(in_dir), '..', 'outputs'))

    os.makedirs(out_dir, exist_ok=True)
    files = glob.glob(os.path.join(in_dir, "*"))
    if len(files) == 0:
        print("No files found in", in_dir)
    for f in files:
        print("Processing:", f)
        process_and_save(f, out_dir)
    print("Done. Outputs in:", out_dir)
