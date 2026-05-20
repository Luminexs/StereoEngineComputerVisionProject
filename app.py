import streamlit as st
import cv2
import numpy as np
import os
import time
import threading
import pygame
import open3d as o3d

#DrivingStereo (CVPR 2019) <- ini dataset yang kita pakai jangan lupa ditaruh nanti

# Stereo Engine
class StereoEngine:

    def __init__(self):

        self.stereo = cv2.StereoSGBM_create(
            minDisparity=0,
            numDisparities=64,
            blockSize=5,
            P1=8*3*7**2,
            P2=32*3*7**2,
            uniquenessRatio=10,
            speckleWindowSize=100,
            speckleRange=32
        )

        self.focal = 519.6
        self.baseline = 0.54

    def disparity_depth(self, left, right):

        lg = cv2.cvtColor(left, cv2.COLOR_BGR2GRAY)
        rg = cv2.cvtColor(right, cv2.COLOR_BGR2GRAY)

        disp = self.stereo.compute(lg, rg).astype(np.float32) / 16

        disp[disp <= 0] = 0.1

        depth = (self.focal * self.baseline) / disp

        depth = np.clip(depth, 0, 50)

        return disp, depth

    def pointcloud(self, left, disp):

        h, w = disp.shape

        Q = np.float32([
            [1, 0, 0, -w/2],
            [0, -1, 0, h/2],
            [0, 0, 0, -self.focal],
            [0, 0, 1/self.baseline, 0]
        ])

        pts = cv2.reprojectImageTo3D(disp, Q)

        mask = (disp > 0) & (disp < 100)

        pts = pts[mask]
        colors = left[mask] / 255

        depth = (self.focal * self.baseline) / (disp[mask])

        return pts, colors, depth



# Lane Detection
def lane_detection(img):

    h, w, _ = img.shape

    roi = img[int(h*0.5):h, :]

    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    edges = cv2.Canny(blur, 50, 150)

    lines = cv2.HoughLinesP(edges, 1, np.pi/180, 60, minLineLength=60, maxLineGap=50)

    left_lines = []
    right_lines = []

    if lines is not None:

        for l in lines:

            x1, y1, x2, y2 = l[0]

            if x2 - x1 == 0:
                continue

            slope = (y2 - y1) / (x2 - x1)

            if slope < -0.5:
                left_lines.append(l[0])

            elif slope > 0.5:
                right_lines.append(l[0])

    lane_center = None

    if left_lines and right_lines:

        lx = np.mean([(l[0] + l[2]) / 2 for l in left_lines])
        rx = np.mean([(l[0] + l[2]) / 2 for l in right_lines])

        lane_center = int((lx + rx) / 2)

        cv2.line(img, (int(lx), h), (int(lx), int(h*0.6)), (0, 255, 0), 4)
        cv2.line(img, (int(rx), h), (int(rx), int(h*0.6)), (0, 255, 0), 4)

        cv2.line(img, (lane_center, h), (lane_center, int(h*0.6)), (255, 0, 0), 3)

    return img, lane_center



# Detection Zones
def draw_detection_zones(img):

    h, w, _ = img.shape

    cx = w // 2

    front_w = 300
    front_h = 320

    side_w = 200

    fx1 = cx - front_w // 2
    fx2 = cx + front_w // 2
    fy1 = h - front_h
    fy2 = h

    lx1 = 0
    lx2 = side_w
    ly1 = h - front_h
    ly2 = h

    rx1 = w - side_w
    rx2 = w
    ry1 = h - front_h
    ry2 = h

    cv2.rectangle(img, (fx1, fy1), (fx2, fy2), (0, 255, 0), 3)
    cv2.rectangle(img, (lx1, ly1), (lx2, ly2), (255, 0, 0), 2)
    cv2.rectangle(img, (rx1, ry1), (rx2, ry2), (255, 0, 0), 2)

    return img, (fx1, fx2, fy1, fy2), (lx1, lx2, ly1, ly2), (rx1, rx2, ry1, ry2)



# Collision Detection
def detect_collision(depth, box):

    x1, x2, y1, y2 = box

    roi = depth[y1:y2, x1:x2]

    d = np.percentile(roi, 20)

    return float(d)


def detect_side_collision(depth):

    h, w = depth.shape

    side_width = int(w * 0.2)
    front_height = int(h * 0.6)

    left_roi = depth[front_height:h, 0:side_width]
    right_roi = depth[front_height:h, w-side_width:w]

    left_dist = float(np.percentile(left_roi, 20))
    right_dist = float(np.percentile(right_roi, 20))

    return left_dist, right_dist



# Steering
def steering_decision(lane_center, frame_center):

    steer = "STRAIGHT"

    if lane_center is None:
        return steer

    if lane_center < frame_center - 40:
        steer = "LEFT"

    elif lane_center > frame_center + 40:
        steer = "RIGHT"

    return steer



# Trajectory
def draw_trajectory(img, steer):

    h, w, _ = img.shape
    cx = w // 2

    if steer == "LEFT":
        end = (cx - 100, h - 200)

    elif steer == "RIGHT":
        end = (cx + 100, h - 200)

    else:
        end = (cx, h - 200)

    cv2.arrowedLine(img, (cx, h), end, (255, 255, 0), 4)

    return img

# BEEP
pygame.mixer.init()

def beep():

    fs = 44100
    dur = 0.2

    t = np.linspace(0, dur, int(fs * dur), endpoint=False)

    wave = 0.5 * np.sin(2 * np.pi * 1200 * t)

    audio = np.stack([wave, wave], axis=1)
    audio = (audio * 32767).astype(np.int16)

    sound = pygame.sndarray.make_sound(audio)
    sound.play()


def beep_async():
    threading.Thread(target=beep, daemon=True).start()



# Tampilan kita pakai streamlit :)
st.set_page_config(layout="wide")

st.title("COLSA - COLLISION SAFE AUTONOMOUS SYSTEM")

col1, col2, col3 = st.columns([1, 1, 1])

left_view = col1.empty()
right_view = col2.empty()
cloud_view = col3.empty()

alert_box = st.empty()

dist_metric = st.empty()
steer_metric = st.empty()
status_metric = st.empty()

# Metrics placeholder di bawah — tampil setelah selesai
metrics_placeholder = st.empty()

engine = StereoEngine()

left_frames = sorted(os.listdir("dataset/left"))
right_frames = sorted(os.listdir("dataset/right"))

# ===============================
# OPEN3D <- diaktifkan jika mau dilihat visualisasi 3D nya


# vis = o3d.visualization.Visualizer()
# vis.create_window(width=800, height=600, visible=False)
# vis.get_render_option().background_color = np.array([0, 0, 0])

# ===============================
# METRICS TRACKING
# ===============================

MAX_FRAMES = 500  # <-- Stop di sini untuk pengukuran metrics

depth_list = []
fps_list = []
collision_pred = []
steer_pred = []
lane_detected_count = 0

frame_idx = 0

for lf, rf in zip(left_frames, right_frames):

    # # ====== STOP di 500 frame ======
    # if frame_idx >= MAX_FRAMES:
    #     break

    # ====== START TIMER di awal sebelum semua proses ======
    t_start = time.time()

    left = cv2.imread(f"dataset/left/{lf}")
    right = cv2.imread(f"dataset/right/{rf}")

    disp, depth = engine.disparity_depth(left, right)

    lane_img, lane_center = lane_detection(left)

    lane_img, front_box, left_box, right_box = draw_detection_zones(lane_img)

    frame_center = lane_img.shape[1] // 2

    steer = steering_decision(lane_center, frame_center)

    lane_img = draw_trajectory(lane_img, steer)

    dist_front = detect_collision(depth, front_box)
    dist_left, dist_right = detect_side_collision(depth)

    danger_dist = min(dist_front, dist_left, dist_right)

    status = "SAFE"

    if danger_dist < 5:
        status = "DANGER"
        alert_box.error(f"🚨 COLLISION ALERT {danger_dist:.2f} m")
        beep_async()

    elif danger_dist < 8:
        status = "WARNING"
        alert_box.warning(f"⚠️ Obstacle {danger_dist:.2f} m")

    else:
        alert_box.success("✅ SAFE")

    dist_metric.metric("Front Distance", f"{dist_front:.2f} m")
    steer_metric.metric("Steering", steer)
    status_metric.metric("System Status", status)

    left_view.image(lane_img, channels="BGR")
    right_view.image(right, channels="BGR")

    # diaktifkan jika ingin mengaktifkan visualisasi 3D

    # # Point Cloud
    # pts, colors, _ = engine.pointcloud(left, disp)

    # pcd = o3d.geometry.PointCloud()
    # pcd.points = o3d.utility.Vector3dVector(pts)
    # pcd.colors = o3d.utility.Vector3dVector(colors)

    # vis.clear_geometries()
    # vis.add_geometry(pcd)

    # ctr = vis.get_view_control()

    # if os.path.exists("camera_config.json"):
    #     param = o3d.io.read_pinhole_camera_parameters("camera_config.json")
    #     ctr.convert_from_pinhole_camera_parameters(param)

    # vis.poll_events()
    # vis.update_renderer()

    # cloud_img = (np.asarray(vis.capture_screen_float_buffer(False)) * 255).astype(np.uint8)
    # # cloud_img = cv2.flip(cloud_img, -1)
    # cloud_view.image(cloud_img)

    # ====== CATAT METRICS ======
    depth_list.append(dist_front)
    collision_pred.append(1 if danger_dist < 5 else 0)
    steer_pred.append(steer)

    if lane_center is not None:
        lane_detected_count += 1

    # ====== STOP TIMER di akhir setelah semua proses ======
    t_end = time.time()
    frame_time = t_end - t_start

    if frame_time > 0:
        fps = 1.0 / frame_time
    else:
        fps = 0.0

    fps_list.append(fps)

    frame_idx += 1

    # Tampilkan progress di terminal
    print(f"Frame {frame_idx}/{MAX_FRAMES} | FPS: {fps:.1f} | Front: {dist_front:.2f}m | Status: {status}")

    # Jaga supaya tidak lebih cepat dari FPS target
    sleep_time = max(0, (1/30) - frame_time)
    time.sleep(sleep_time)



# HITUNG & TAMPILKAN METRICS
avg_fps = np.mean(fps_list) if fps_list else 0
min_fps = np.min(fps_list) if fps_list else 0
max_fps = np.max(fps_list) if fps_list else 0

# Depth consistency: apakah depth stabil antar frame (tidak loncat ekstrem)
consistent = 0
for i in range(1, len(depth_list)):
    if abs(depth_list[i] - depth_list[i-1]) < 3.0:  # toleransi 3 meter
        consistent += 1
depth_consistency = (consistent / (len(depth_list) - 1) * 100) if len(depth_list) > 1 else 0

# Lane detection rate
lane_rate = (lane_detected_count / frame_idx * 100) if frame_idx > 0 else 0

# Collision stats
total_danger = sum(collision_pred)
total_warning = sum(1 for d in depth_list if 5 <= d  < 8)
total_safe = frame_idx - total_danger

# Steering distribution
steer_counts = {
    "STRAIGHT": steer_pred.count("STRAIGHT"),
    "LEFT": steer_pred.count("LEFT"),
    "RIGHT": steer_pred.count("RIGHT"),
}

# Print ke terminal
print("\n" + "="*50)
print("EVALUATION RESULTS")
print("="*50)
print(f"Total Frames Processed : {frame_idx}")
print(f"Avg FPS                : {avg_fps:.2f}")
print(f"Min FPS                : {min_fps:.2f}")
print(f"Max FPS                : {max_fps:.2f}")
print(f"Depth Consistency      : {depth_consistency:.1f}%")
print(f"Lane Detection Rate    : {lane_rate:.1f}%")
print(f"DANGER frames          : {total_danger} ({total_danger/frame_idx*100:.1f}%)")
print(f"SAFE frames            : {total_safe} ({total_safe/frame_idx*100:.1f}%)")
print(f"Steering STRAIGHT      : {steer_counts['STRAIGHT']}")
print(f"Steering LEFT          : {steer_counts['LEFT']}")
print(f"Steering RIGHT         : {steer_counts['RIGHT']}")
print("="*50)

