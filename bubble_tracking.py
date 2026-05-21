"""
Bubble Tracking and Size Estimation
=====================================
Master Thesis: Sedimentation of noble metal fission products
               in Molten Salt Reactors
Author: Letizia Danovi
Institution: TU Delft, Faculty of Applied Physics

Description:
    Processes high-speed video recordings of bubble rise in the
    airlift column riser. For each video, extracts:
      - Bubble equivalent diameter d_eq (mm)
      - Sauter mean diameter d32 (mm)
      - Terminal rise velocity U_T (m/s)

    Results are consistent with the values reported in
    Chapter 4 (Flow Characterisation) of the thesis.

Dependencies:
    opencv-python, numpy, pandas, matplotlib, scipy

Usage:
    Set video_path and salinity_condition in the CONFIGURATION
    section, then run the script.
"""

import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import savgol_filter

# ============================================================
# 0) AUTOMATIC BUBBLE DIRECTION CHECK
# ============================================================

def ensure_bubbles_go_up(video_path, X_START, WIDTH,
                          Y_START, Y_END,
                          frame_skip=5, n_test_frames=30):
    """
    Check whether bubbles rise upward in the video after
    90-degree clockwise rotation. If not, an additional
    180-degree rotation is applied.

    Returns True if bubbles are going DOWN (additional
    rotation needed), False otherwise.
    """
    cap = cv2.VideoCapture(video_path)
    ys = []
    frame_idx = 0
    tested = 0

    while tested < n_test_frames:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % frame_skip == 0:
            frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
            roi = frame[Y_START:Y_END, X_START:X_START + WIDTH]

            gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
            blur = cv2.GaussianBlur(gray, (7, 7), 0)
            _, bw = cv2.threshold(
                blur, 0, 255,
                cv2.THRESH_BINARY + cv2.THRESH_OTSU
            )

            contours, _ = cv2.findContours(
                bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )

            for c in contours:
                if cv2.contourArea(c) > 50:
                    ys.append(np.mean(c[:, 0, 1]))

            tested += 1

        frame_idx += 1

    cap.release()

    if len(ys) < 10:
        return False

    dy = np.diff(ys)
    return np.mean(dy) > 0  # True -> bubbles going down


# ============================================================
# 1) CONFIGURATION
# ============================================================

# ----- Input video -----
video_path = "video.MOV"          # path to input video file
salinity_condition = "0wt%"       # label for output files

# ----- Spatial calibration -----
# Determined from the known inner column diameter (30 mm)
# measured in pixels on a representative video frame.
# See Appendix A (Image Analysis Algorithm) for details.
scale_mm_per_pixel = 0.31         # mm/px  (s in thesis notation)

# ----- Region of Interest -----
# Defines the riser section of the column in pixel coordinates
# after 90-degree clockwise rotation.
X_START = 350
WIDTH   = 230
Y_START = 350
Y_END   = 1810

# ----- Processing parameters -----
frame_skip = 2                    # analyse every 2nd frame (60 fps)

# Canny edge detection fallback thresholds
canny_low  = 40
canny_high = 100

# ----- Bubble detection thresholds -----
# See Table in Appendix A for physical justification
MIN_AREA_PX    = 40               # px^2  minimum contour area
MAX_AREA_PX    = 2500             # px^2  maximum contour area
MAX_AXIS_RATIO = 3.0              # major/minor axis ratio filter

# ----- Tracking thresholds -----
# See Bubble Tracking section in Appendix A for details
MIN_TRACK_LENGTH = 10             # minimum number of points per track
MAX_FRAME_GAP    = 12             # max frames without match before closing
MAX_DIST         = 70             # px   maximum spatial distance for match
MAX_DSIZE_MM     = 4.0            # mm   maximum size difference for match

# ----- d32 filtering -----
D_MAX_PHYS    = 12.0              # mm   maximum physical bubble diameter
EDGE_MARGIN_PX = 15               # px   margin from ROI edges

# ============================================================
# 1.5) VIDEO ORIENTATION CHECK
# ============================================================

rotate_180 = ensure_bubbles_go_up(
    video_path, X_START, WIDTH, Y_START, Y_END
)

if rotate_180:
    print("Bubbles going down -- applying additional 180 deg rotation")
else:
    print("Bubble direction correct")

# ============================================================
# 2) BUBBLE DETECTION
# ============================================================

cap          = cv2.VideoCapture(video_path)
fps          = cap.get(cv2.CAP_PROP_FPS) or 60.0
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

results   = []
frame_idx = 0

print(f"ROI: X[{X_START}:{X_START+WIDTH}] Y[{Y_START}:{Y_END}]")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_video = int(cap.get(cv2.CAP_PROP_POS_FRAMES)) - 1

    if frame_idx % frame_skip == 0:

        # --- Preprocessing ---
        frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
        if rotate_180:
            frame = cv2.rotate(frame, cv2.ROTATE_180)

        roi  = frame[Y_START:Y_END, X_START:X_START + WIDTH]
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (7, 7), 0)   # 7x7 kernel

        # --- Segmentation: Otsu thresholding ---
        _, bw = cv2.threshold(
            blur, 0, 255,
            cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )

        # Morphological closing (3x3 elliptical kernel, 2 iterations)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        bw     = cv2.morphologyEx(
            bw, cv2.MORPH_CLOSE, kernel, iterations=2
        )

        contours, _ = cv2.findContours(
            bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        # --- Fallback: Canny edge detection ---
        if len(contours) < 5:
            edges    = cv2.Canny(blur, canny_low, canny_high)
            edges    = cv2.dilate(edges, np.ones((3, 3), np.uint8))
            contours, _ = cv2.findContours(
                edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
            )

        # --- Bubble detection and size estimation ---
        for c in contours:
            area = cv2.contourArea(c)
            if not (MIN_AREA_PX < area < MAX_AREA_PX):
                continue
            if len(c) < 12:
                continue

            try:
                (x, y), (MA, ma), angle = cv2.fitEllipse(c)
                major = max(MA, ma)
                minor = min(MA, ma)

                if major / minor > MAX_AXIS_RATIO:
                    continue

                # Area-based estimator (Eq. A.1 in thesis)
                d_area = 2 * np.sqrt(area / np.pi)

                # Ellipsoidal estimator (Eq. A.2 in thesis)
                # d_h = major diameter, d_v = minor diameter
                d_ell = (major * minor**2) ** (1 / 3)

                # Volume-equivalent diameter (Eq. A.3 in thesis)
                d_eq = scale_mm_per_pixel * 0.5 * (d_area + d_ell)

                results.append({
                    "frame":       frame_idx,
                    "frame_video": frame_video,
                    "x":           x,
                    "y":           y,
                    "MA":          major,
                    "ma":          minor,
                    "angle":       angle,
                    "d_eq":        d_eq,
                })

            except Exception:
                continue

    frame_idx += 1

cap.release()
df = pd.DataFrame(results)
print(f"Raw bubbles detected: {len(df)}")

# ============================================================
# 3) BUBBLE TRACKING
# ============================================================

tracks = []
active = []

for f_id, f_df in df.groupby("frame"):
    detections = f_df.to_dict("records")

    for tr in active:
        tr["matched"] = False

    for det in detections:
        best      = None
        best_cost = 1e9

        for tr in active:
            # Reject if frame gap exceeds threshold
            if det["frame"] - tr["last_frame"] > MAX_FRAME_GAP:
                continue

            dx   = det["x"] - tr["x"]
            dy   = det["y"] - tr["y"]
            dist = np.hypot(dx, dy)

            if dist > MAX_DIST:
                continue

            dsize = abs(det["d_eq"] - tr["d_eq"])
            if dsize > MAX_DSIZE_MM:
                continue

            # Cost function (Eq. tracking_cost in thesis Appendix A)
            vy_prev = tr.get("vy", dy)
            cost    = dist + 0.25 * abs(dy - vy_prev)

            if cost < best_cost:
                best_cost = cost
                best      = tr

        if best is not None:
            best["pts"].append(det)
            best["x"]          = det["x"]
            best["y"]          = det["y"]
            best["d_eq"]       = det["d_eq"]
            best["vy"]         = dy
            best["last_frame"] = det["frame"]
            best["matched"]    = True
        else:
            active.append({
                "pts":        [det],
                "x":          det["x"],
                "y":          det["y"],
                "d_eq":       det["d_eq"],
                "vy":         0,
                "last_frame": det["frame"],
                "matched":    True,
            })

    finished = [t for t in active if not t["matched"]]
    for t in finished:
        if len(t["pts"]) >= MIN_TRACK_LENGTH:
            tracks.append(t["pts"])
        active.remove(t)

# Close remaining active tracks
for t in active:
    if len(t["pts"]) >= MIN_TRACK_LENGTH:
        tracks.append(t["pts"])

print(f"Valid tracks: {len(tracks)}")

# ============================================================
# 4) TERMINAL RISE VELOCITY EXTRACTION
# ============================================================

vel_data = []

for track in tracks:
    y = np.array([p["y"] for p in track])
    f = np.array([p["frame"] for p in track])

    # Savitzky-Golay smoothing (window=7, poly=2)
    # to suppress frame-to-frame noise before differentiation
    if len(y) >= 7:
        y = savgol_filter(y, 7, 2)

    # Velocity from frame-to-frame displacement (Eq. vel_extraction)
    # y_i - y_{i+1} is positive when bubble rises
    # (pixel coordinates increase downward)
    dy = y[:-1] - y[1:]
    dt = (f[1:] - f[:-1]) / fps

    valid = dt > 0   # exclude duplicate frame detections
    if not np.any(valid):
        continue

    # Convert from mm/s to m/s via calibration factor s
    v      = (dy[valid] / dt[valid]) * scale_mm_per_pixel / 1000.0
    v_mean = np.mean(v)

    # Velocity range filter (Eq. vel_range in thesis Appendix A)
    if 0.02 < v_mean < 0.8:
        vel_data.append({
            "U_T":  v_mean,
            "D_eq": np.mean([p["d_eq"] for p in track]),
        })

vel_df = pd.DataFrame(vel_data)

# ============================================================
# 5) SAUTER MEAN DIAMETER d32
# ============================================================

# Filter: exclude detections near ROI edges and d_eq > D_MAX_PHYS
df_phys = df[
    (df["d_eq"] < D_MAX_PHYS) &
    (df["x"] > EDGE_MARGIN_PX) &
    (df["x"] < WIDTH - EDGE_MARGIN_PX)
]

d32 = np.sum(df_phys["d_eq"]**3) / np.sum(df_phys["d_eq"]**2)

# ============================================================
# 6) RESULTS
# ============================================================

print("\n" + "=" * 55)
print(f"RESULTS — {salinity_condition} NaCl")
print("=" * 55)
print(f"  Mean d_eq  : {df['d_eq'].mean():.3f} mm")
print(f"  d32        : {d32:.3f} mm")
print(f"  Mean U_T   : {vel_df['U_T'].mean():.3f} m/s")
print(f"  Std  U_T   : {vel_df['U_T'].std():.3f} m/s")
print(f"  N tracks   : {len(vel_df)}")
print("=" * 55)

# ============================================================
# 7) FIGURES
# ============================================================

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# -- Equivalent diameter distribution --
d_eq_plot = df["d_eq"].dropna().to_numpy()
d_eq_plot = d_eq_plot[d_eq_plot <= D_MAX_PHYS]

axes[0].hist(d_eq_plot, bins=30, color='steelblue', edgecolor='k',
             linewidth=0.4)
axes[0].axvline(df["d_eq"].mean(), color='red', ls='--', lw=1.5,
                label=f'$\\bar{{d}}_{{eq}}$ = {df["d_eq"].mean():.2f} mm')
axes[0].axvline(d32, color='orange', ls='-.', lw=1.5,
                label=f'$d_{{32}}$ = {d32:.2f} mm')
axes[0].set_xlabel('Equivalent diameter [mm]')
axes[0].set_ylabel('Count')
axes[0].set_title(f'Equivalent diameter distribution — {salinity_condition}')
axes[0].legend(fontsize=9)
axes[0].grid(True, alpha=0.3)

# -- Terminal velocity distribution --
axes[1].hist(vel_df["U_T"].dropna(), bins=25,
             color='coral', edgecolor='k', linewidth=0.4)
axes[1].axvline(vel_df["U_T"].mean(), color='red', ls='--', lw=1.5,
                label=f'$\\bar{{U}}_T$ = {vel_df["U_T"].mean():.3f} m/s')
axes[1].set_xlabel('Terminal velocity [m/s]')
axes[1].set_ylabel('Count')
axes[1].set_title(f'Terminal velocity distribution — {salinity_condition}')
axes[1].legend(fontsize=9)
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(f'bubble_results_{salinity_condition}.png',
            dpi=150, bbox_inches='tight')
plt.show()
print(f"Saved: bubble_results_{salinity_condition}.png")
