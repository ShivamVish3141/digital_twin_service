# import os
# import cv2
# import json
# import time
# import copy
# import threading
# import numpy as np
# from collections import deque, Counter
# from flask import Flask, jsonify
# from ultralytics import YOLO
# from dotenv import load_dotenv
# from pymongo import MongoClient
# from pymongo.errors import PyMongoError

# load_dotenv()   # reads .env in the current working directory

# # ==========================================================================
# # GLOBAL SHARED STATE (across threads A / B / C)
# # ==========================================================================
# app               = Flask(__name__)
# state_lock         = threading.Lock()
# stop_event         = threading.Event()

# latest_frame_data  = {}     # Thread A writes, Thread C reads (vision snapshot)
# latest_co2_data    = {}     # Thread C writes, Thread B serves (CO2 snapshot)

# # ==========================================================================
# # CONFIGURATION — VISION & 3D GRID
# # ==========================================================================
# BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# # VIDEO_PATH        = os.path.join(BASE_DIR, "cam_view.mp4")
# VIDEO_PATH          = "http://192.168.1.102:81/stream"
# POSE_MODEL_PATH   = os.path.join(BASE_DIR, "yolov8n-pose.pt")
# DOOR_MODEL_PATH   = os.path.join(BASE_DIR, "best_door.pt")
# WINDOW_MODEL_PATH = os.path.join(BASE_DIR, "best_window.pt")

# # 3D Grid dimensions (Layers, Rows, Cols)
# GRID_LAYERS = 2
# GRID_ROWS   = 2
# GRID_COLS   = 2

# MAP_SIZE  = 800
# FLAT_CORNERS = np.array([
#     [0, 0], [MAP_SIZE, 0], [MAP_SIZE, MAP_SIZE], [0, MAP_SIZE]
# ], dtype=np.float32)

# # (Layer, Row, Col) -> Label mapping. Layer 0 = Lower (.1), Layer 1 = Upper (.2)
# GRID_LABEL_MAP = {
#     (0, 0, 0): "grid 3_1", (1, 0, 0): "grid 3_2",
#     (0, 0, 1): "grid 1_1", (1, 0, 1): "grid 1_2",
#     (0, 1, 0): "grid 4_1", (1, 1, 0): "grid 4_2",
#     (0, 1, 1): "grid 2_1", (1, 1, 1): "grid 2_2",
# }
# LABEL_TO_POS = {v: k for k, v in GRID_LABEL_MAP.items()}
# ALL_LABELS   = list(GRID_LABEL_MAP.values())

# DOOR_CROP_W, DOOR_CROP_H = 200, 400
# FLAT_DOOR = np.array([
#     [0, 0], [DOOR_CROP_W, 0], [DOOR_CROP_W, DOOR_CROP_H], [0, DOOR_CROP_H]
# ], dtype=np.float32)

# WINDOW_CROP_W, WINDOW_CROP_H = 300, 300
# FLAT_WINDOW = np.array([
#     [0, 0], [WINDOW_CROP_W, 0], [WINDOW_CROP_W, WINDOW_CROP_H], [0, WINDOW_CROP_H]
# ], dtype=np.float32)

# HISTORY_LEN     = 30
# KP_SMOOTH_LEN   = 5
# WALK_SPREAD_THR = 18.0
# WALK_LENGTH_THR = 40.0
# MIN_HISTORY     = 8

# ACTIVITY_COLORS = {
#     "Standing":   (0, 255, 0),
#     "Walking":    (0, 165, 255),
#     "Sitting":    (255, 0, 0),
#     "Exercising": (0, 255, 255),
#     "Lying":      (0, 0, 255),
#     "Unknown":    (128, 128, 128),
# }
# DOOR_CLASSES = {
#     "Closed": (0, 0, 255),
#     "Open":   (0, 255, 0),
#     "Semi":   (0, 165, 255),
# }
# WINDOW_CLASSES = {
#     "open":  (0, 255, 0),
#     "close": (0, 0, 255),
# }
# DEFAULT_COLOR = (128, 128, 128)

# NOSE       = 0
# L_SHOULDER = 5;  R_SHOULDER = 6
# L_HIP      = 11; R_HIP      = 12
# L_KNEE     = 13; R_KNEE     = 14
# L_ANKLE    = 15; R_ANKLE    = 16

# path_history = {}
# kp_history   = {}
# act_history  = {}

# # ==========================================================================
# # CONFIGURATION — CO2 PHYSICS
# # ==========================================================================
# C_ext               = 450.0     
# dt                  = 0.2       
# MACRO_INTERVAL_SEC  = 5.0       
# MICRO_STEPS_PER_TICK = int(MACRO_INTERVAL_SEC / dt)   
# ACH_BASE             = 0.5

# ACTIVITY_MULTIPLIER = {
#     "Sitting":    1.0,
#     "Standing":   1.0,
#     "Walking":    2.0,
#     "Exercising": 4.0,
#     "Lying":      0.8,
#     "Unknown":    1.0,
# }

# DOOR_STATE_VALUE = {"Closed": 0.0, "Semi": 0.5, "Open": 1.0}
# WINDOW_STATE_VALUE = {"close": 0.0, "open": 1.0}

# AC_PRESENCE  = np.zeros((GRID_LAYERS, GRID_ROWS, GRID_COLS), dtype=bool)
# FAN_PRESENCE = np.zeros((GRID_LAYERS, GRID_ROWS, GRID_COLS), dtype=bool)

# V_cell           = None
# P_ppm_baseline   = None
# C                = None

# # ==========================================================================
# # MONGODB CONNECTION
# # ==========================================================================
# MONGODB_URI = os.getenv("MONGODB_URI")
# MONGODB_DATABASE   = "test"
# MONGODB_COLLECTION = "digitalsockets"

# NODE_VALUE_AC  = 103
# NODE_VALUE_FAN = 104
# WATT_ON_THRESHOLD = 5.0   
# MONGO_TIMEOUT_MS  = 5000  

# _last_known_status = {"ac": "off", "fan": "off"}
# _mongo_client     = None
# _mongo_collection = None

# def _get_mongo_collection():
#     global _mongo_client, _mongo_collection
#     if _mongo_collection is not None:
#         return _mongo_collection
#     if not MONGODB_URI:
#         return None
#     try:
#         _mongo_client = MongoClient(
#             MONGODB_URI,
#             serverSelectionTimeoutMS=MONGO_TIMEOUT_MS,
#             connectTimeoutMS=MONGO_TIMEOUT_MS,
#         )
#         _mongo_client.admin.command("ping")   
#         _mongo_collection = _mongo_client[MONGODB_DATABASE][MONGODB_COLLECTION]
#         return _mongo_collection
#     except PyMongoError:
#         _mongo_client     = None
#         _mongo_collection = None
#         return None

# def _fetch_latest_socket_doc(node_value):
#     collection = _get_mongo_collection()
#     if collection is None:
#         return None
#     try:
#         return collection.find_one(
#             {"nodeValue": node_value, "isDeleted": False},
#             sort=[("updatedAt", -1)],   
#         )
#     except PyMongoError:
#         return None

# def _doc_to_on_off(doc):
#     if doc is None:
#         return None
#     watt = doc.get("activityData", {}).get("watt", 0.0)
#     return "on" if watt > WATT_ON_THRESHOLD else "off"

# def get_appliance_status_from_db():
#     global _last_known_status
#     ac_doc  = _fetch_latest_socket_doc(NODE_VALUE_AC)
#     fan_doc = _fetch_latest_socket_doc(NODE_VALUE_FAN)

#     ac_status  = _doc_to_on_off(ac_doc)
#     fan_status = _doc_to_on_off(fan_doc)

#     if ac_status is not None:
#         _last_known_status["ac"] = ac_status
#     if fan_status is not None:
#         _last_known_status["fan"] = fan_status

#     return dict(_last_known_status)

# # ==========================================================================
# # VISION HELPERS
# # ==========================================================================
# def select_4_points(window_name, image, prompt_text):
#     pts      = []
#     img_copy = image.copy()

#     def cb(event, x, y, flags, param):
#         if event == cv2.EVENT_LBUTTONDOWN and len(pts) < 4:
#             pts.append([x, y])
#             cv2.circle(img_copy, (x, y), 5, (0, 0, 255), -1)
#             if len(pts) > 1:
#                 cv2.line(img_copy, tuple(pts[-2]), tuple(pts[-1]), (0, 255, 0), 2)
#             if len(pts) == 4:
#                 cv2.line(img_copy, tuple(pts[-1]), tuple(pts[0]), (0, 255, 0), 2)
#             cv2.imshow(window_name, img_copy)

#     cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
#     cv2.resizeWindow(window_name, 960, 540)
#     cv2.imshow(window_name, img_copy)
#     cv2.setMouseCallback(window_name, cb)

#     print(f"\nINSTRUCTIONS: {prompt_text}")
#     print("Click 4 points: 1.Top-Left -> 2.Top-Right -> 3.Bottom-Right -> 4.Bottom-Left")

#     while len(pts) < 4:
#         cv2.waitKey(10)

#     cv2.destroyWindow(window_name)
#     return np.array(pts, dtype=np.float32)

# def prompt_multiple_grid_labels(prompt_text):
#     """Prompts the user to select one or more layers/cells by their index."""
#     print(f"\n{prompt_text}")
#     for idx, label in enumerate(ALL_LABELS, start=1):
#         print(f"  {idx}. {label}")
#     while True:
#         choices = input(f"  Choose one or more (comma-separated, e.g. 1,2): ")
#         try:
#             indices = [int(c.strip()) for c in choices.split(',')]
#             valid_labels = []
#             for idx in indices:
#                 if 1 <= idx <= len(ALL_LABELS):
#                     valid_labels.append(ALL_LABELS[idx - 1])
#             if valid_labels:
#                 return valid_labels
#         except ValueError:
#             pass
#         print("  Invalid input, try again.")

# def map_to_grid(x, y, matrix, cell_w, cell_h, cols, rows):
#     pt       = np.array([[[x, y]]], dtype=np.float32)
#     tx, ty   = cv2.perspectiveTransform(pt, matrix)[0][0]
#     col, row = int(tx // cell_w), int(ty // cell_h)
#     if 0 <= col < cols and 0 <= row < rows:
#         return row, col
#     return None

# def draw_perspective_grid_and_counts(frame, counts_3d, room_corners,
#                                       inv_matrix, cell_w, cell_h, cols, rows):
#     for i in range(1, rows):
#         s = cv2.perspectiveTransform(
#             np.array([[[0, i*cell_h]]], dtype=np.float32), inv_matrix)[0][0].astype(int)
#         e = cv2.perspectiveTransform(
#             np.array([[[MAP_SIZE, i*cell_h]]], dtype=np.float32), inv_matrix)[0][0].astype(int)
#         cv2.line(frame, tuple(s), tuple(e), (255, 255, 255), 2)

#     for i in range(1, cols):
#         s = cv2.perspectiveTransform(
#             np.array([[[i*cell_w, 0]]], dtype=np.float32), inv_matrix)[0][0].astype(int)
#         e = cv2.perspectiveTransform(
#             np.array([[[i*cell_w, MAP_SIZE]]], dtype=np.float32), inv_matrix)[0][0].astype(int)
#         cv2.line(frame, tuple(s), tuple(e), (255, 255, 255), 2)

#     cv2.polylines(frame, [room_corners.astype(int)], isClosed=True,
#                   color=(0, 255, 0), thickness=3)

#     for row in range(rows):
#         for col in range(cols):
#             cx  = (col * cell_w) + (cell_w / 2)
#             cy  = (row * cell_h) + (cell_h / 2)
#             cam = cv2.perspectiveTransform(
#                 np.array([[[cx, cy]]], dtype=np.float32), inv_matrix)[0][0].astype(int)
            
#             grid_base_name = GRID_LABEL_MAP.get((0, row, col), "").split(".")[0].upper()
#             # Show occupancy in format: LOWER / UPPER
#             lower_cnt = counts_3d[0, row, col]
#             upper_cnt = counts_3d[1, row, col]
#             txt = f"{grid_base_name}: {lower_cnt}/{upper_cnt}"
            
#             cv2.putText(frame, txt, (cam[0]-60, cam[1]+10),
#                         cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4)
#             cv2.putText(frame, txt, (cam[0]-60, cam[1]+10),
#                         cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1)

# def draw_polygon_label(frame, pts_array, label, color):
#     int_pts = pts_array.astype(int)
#     cv2.polylines(frame, [int_pts], isClosed=True, color=color, thickness=3)
#     tx, ty      = int_pts[0][0], int_pts[0][1]
#     (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.75, 2)
#     cv2.rectangle(frame, (tx, ty-th-12), (tx+tw+8, ty), color, -1)
#     cv2.putText(frame, label, (tx+4, ty-6),
#                 cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)

# def get_best_detection(model, crop):
#     if crop.size == 0: return "error", 0.0
#     results = model(crop, verbose=False)
#     boxes   = results[0].boxes
#     if boxes is None or len(boxes) == 0: return "Unknown", 0.0
#     confs = boxes.conf.cpu().numpy()
#     best  = int(np.argmax(confs))
#     state = model.names[int(boxes.cls[best].cpu().numpy())]
#     return state, float(confs[best])

# def update_path(track_id, cx, cy):
#     if track_id not in path_history: path_history[track_id] = deque(maxlen=HISTORY_LEN)
#     path_history[track_id].append((cx, cy))

# def get_path_spread(track_id):
#     pts = path_history.get(track_id)
#     if pts is None or len(pts) < MIN_HISTORY: return 0.0
#     arr = np.array(pts)
#     return float(np.std(arr[:, 0]) + np.std(arr[:, 1]))

# def get_path_length(track_id):
#     pts = path_history.get(track_id)
#     if pts is None or len(pts) < 2: return 0.0
#     arr = np.array(pts)
#     return float(np.sum(np.linalg.norm(np.diff(arr, axis=0), axis=1)))

# def is_walking(track_id):
#     return (get_path_spread(track_id) > WALK_SPREAD_THR and
#             get_path_length(track_id) > WALK_LENGTH_THR)

# def draw_path_trail(frame, track_id, color):
#     pts = path_history.get(track_id)
#     if pts is None or len(pts) < 2: return
#     pts_list = list(pts)
#     n        = len(pts_list)
#     for i in range(1, n):
#         alpha = i / n
#         faded = tuple(int(c * alpha) for c in color)
#         pt1   = (int(pts_list[i-1][0]), int(pts_list[i-1][1]))
#         pt2   = (int(pts_list[i][0]),   int(pts_list[i][1]))
#         cv2.line(frame, pt1, pt2, faded, 1 if alpha < 0.6 else 2)
#     cv2.circle(frame, (int(pts_list[-1][0]), int(pts_list[-1][1])), 5, color, -1)

# def smooth_keypoints(track_id, kp_raw):
#     if track_id not in kp_history: kp_history[track_id] = deque(maxlen=KP_SMOOTH_LEN)
#     kp_history[track_id].append(kp_raw)
#     return np.mean(np.array(kp_history[track_id]), axis=0)

# def smooth_activity(track_id, new_label):
#     if track_id not in act_history: act_history[track_id] = deque(maxlen=HISTORY_LEN)
#     act_history[track_id].append(new_label)
#     return Counter(act_history[track_id]).most_common(1)[0][0]

# def get_angle(a, b, c):
#     a, b, c = np.array(a), np.array(b), np.array(c)
#     ba, bc  = a - b, c - b
#     cos     = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-6)
#     return np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))

# def classify_pose(kp, bbox_h):
#     l_shoulder = kp[L_SHOULDER]; r_shoulder = kp[R_SHOULDER]
#     l_hip      = kp[L_HIP];      r_hip      = kp[R_HIP]
#     l_knee     = kp[L_KNEE];     r_knee     = kp[R_KNEE]
#     l_ankle    = kp[L_ANKLE];    r_ankle    = kp[R_ANKLE]
#     nose       = kp[NOSE]

#     mid_shoulder = (l_shoulder + r_shoulder) / 2
#     mid_hip      = (l_hip      + r_hip)      / 2
#     mid_knee     = (l_knee     + r_knee)     / 2
#     mid_ankle    = (l_ankle    + r_ankle)    / 2

#     bbox_h        = max(bbox_h, 1)
#     vertical_span = abs(nose[1]      - mid_ankle[1]) / bbox_h
#     hip_knee_gap  = abs(mid_hip[1]   - mid_knee[1])  / bbox_h

#     avg_knee = (get_angle(l_hip, l_knee, l_ankle) +
#                 get_angle(r_hip, r_knee, r_ankle)) / 2
#     avg_hip  = (get_angle(l_shoulder, l_hip, l_knee) +
#                 get_angle(r_shoulder, r_hip, r_knee)) / 2

#     if vertical_span < 0.35: return "Lying"
#     if avg_knee < 110 and hip_knee_gap < 0.18: return "Sitting"
#     if avg_knee < 145 and avg_hip < 160 and vertical_span > 0.45: return "Exercising"
#     if avg_knee > 155 and vertical_span > 0.65: return "Standing"
#     return "Unknown"

# def draw_skeleton(frame, kp, color):
#     connections = [(0,1),(0,2),(1,3),(2,4),(5,6),(5,7),(7,9),(6,8),(8,10),(5,11),(6,12),(11,12),(11,13),(13,15),(12,14),(14,16)]
#     for i, j in connections:
#         x1, y1 = int(kp[i][0]), int(kp[i][1])
#         x2, y2 = int(kp[j][0]), int(kp[j][1])
#         if x1 > 0 and y1 > 0 and x2 > 0 and y2 > 0:
#             cv2.line(frame, (x1, y1), (x2, y2), color, 2)
#     for i in range(17):
#         x, y = int(kp[i][0]), int(kp[i][1])
#         if x > 0 and y > 0:
#             cv2.circle(frame, (x, y), 4, (0, 255, 255), -1)

# def draw_box_label(frame, label, x1, y1, color):
#     (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.75, 2)
#     cv2.rectangle(frame, (x1, y1-th-12), (x1+tw+8, y1), color, -1)
#     cv2.putText(frame, label, (x1+4, y1-6), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)

# # ==========================================================================
# # CO2 PHYSICS FUNCTIONS  (3D Adapted)
# # ==========================================================================
# def calculate_ventilation_rate(window_frac, door_frac, ac_on, fan_on, base_ach):
#     ach = base_ach
#     ach += window_frac * 20.0
#     ach += door_frac   * 20.0
#     if ac_on: ach += 0.05
#     if fan_on: ach += 0.05
#     return min(ach, 40.0)

# def calculate_global_interaction(WINDOW_frac, DOOR_frac, AC, FAN):
#     ach_global = 0.0
#     any_window = np.any(WINDOW_frac > 0)
#     any_door   = np.any(DOOR_frac   > 0)
#     any_fan    = np.any(FAN)
#     any_ac     = np.any(AC)

#     if any_window and any_fan: ach_global += 35.0
#     if any_window and any_door: ach_global += 35.0
#     if any_door and any_fan: ach_global += 35.0
#     if any_ac and any_fan: ach_global += 0.5
#     if any_window and any_fan and any_door: ach_global += 40.0
#     if any_window and any_fan and any_door and any_ac: ach_global += 40.0

#     return min(ach_global, 40.0)

# def calculate_mixing_coefficient(fan_on, ac_on, window_frac, door_frac):
#     kappa = 0.02
#     if fan_on: kappa += 0.03
#     if ac_on: kappa += 0.03
#     kappa += window_frac * 0.03
#     kappa += door_frac   * 0.03
#     if fan_on:
#         kappa += 0.10 * window_frac
#         kappa += 0.10 * door_frac
#     if ac_on:
#         kappa += 0.08 * window_frac
#         kappa += 0.08 * door_frac
#     return min(kappa, 0.5)

# def get_neighbors_with_weights_3d(z, y, x, layers, rows, cols):
#     neighbors = []
#     # Horizontal (x, y) 
#     if x > 0: neighbors.append((z, y, x-1, 0.5))
#     if x < cols-1: neighbors.append((z, y, x+1, 1.5))
#     if y > 0: neighbors.append((z, y-1, x, 1.0))
#     if y < rows-1: neighbors.append((z, y+1, x, 1.0))
#     # Vertical (z)
#     if z > 0: neighbors.append((z-1, y, x, 1.0))
#     if z < layers-1: neighbors.append((z+1, y, x, 1.0))
#     return neighbors

# def run_co2_micro_step(C, current_n, generation_grid, WINDOW_frac, DOOR_frac, AC, FAN):
#     layers, rows, cols = C.shape
#     C_new = np.copy(C)

#     global_ach = calculate_global_interaction(WINDOW_frac, DOOR_frac, AC, FAN)

#     ventilation_grid = np.zeros((layers, rows, cols))
#     mixing_grid      = np.zeros((layers, rows, cols))
#     for z in range(layers):
#         for y in range(rows):
#             for x in range(cols):
#                 local_ach = calculate_ventilation_rate(
#                     WINDOW_frac[z, y, x], DOOR_frac[z, y, x], AC[z, y, x], FAN[z, y, x], ACH_BASE
#                 )
#                 ventilation_grid[z, y, x] = min(local_ach + global_ach, 40.0)
#                 mixing_grid[z, y, x] = calculate_mixing_coefficient(
#                     FAN[z, y, x], AC[z, y, x], WINDOW_frac[z, y, x], DOOR_frac[z, y, x]
#                 )

#     for z in range(layers):
#         for y in range(rows):
#             for x in range(cols):
#                 ACH_total = ventilation_grid[z, y, x]
#                 lambda_v  = ACH_total / 3600
#                 ventilation = lambda_v * (C_ext - C[z, y, x])

#                 generation = generation_grid[z, y, x]

#                 kappa = mixing_grid[z, y, x]
#                 mixing = 0.0
#                 neighbors = get_neighbors_with_weights_3d(z, y, x, layers, rows, cols)
#                 for nz, ny, nx, weight in neighbors:
#                     if z == 1 and nz == 0 and current_n[0, y, x] > 0:
#                         weight *= 2.5
#                     if np.sum(FAN) == 0 and (ny != y or nx != x):
#                         weight *= 0.4
#                     mixing += kappa * weight * (C[nz, ny, nx] - C[z, y, x])

#                 # Buoyancy (heat plume) — z=0 is lower layer, z=1 is upper layer
#                 buoyancy = 0.0
#                 if z == 1:
#                     people_below = current_n[0, y, x]
#                     if people_below > 0:
#                         buoyancy = (0.3 * people_below * (C[0, y, x] - C[1, y, x])) + (0.05 * people_below)
#                 elif z == 0:
#                     if current_n[0, y, x] > 0:
#                         buoyancy = -0.3 * current_n[0, y, x] * (C[0, y, x] - C[1, y, x])

#                 dCdt = generation + ventilation + mixing + buoyancy
#                 C_new[z, y, x] = C[z, y, x] + dCdt * dt
#                 C_new[z, y, x] = max(C_new[z, y, x], C_ext * 0.95)

#     return C_new

# # ==========================================================================
# # SNAPSHOT -> GRID CONVERSION
# # ==========================================================================
# def build_grids_from_snapshot(snapshot):
#     current_n         = np.zeros((GRID_LAYERS, GRID_ROWS, GRID_COLS))
#     DOOR_frac         = np.zeros((GRID_LAYERS, GRID_ROWS, GRID_COLS))
#     WINDOW_frac       = np.zeros((GRID_LAYERS, GRID_ROWS, GRID_COLS))
#     generation_grid   = np.zeros((GRID_LAYERS, GRID_ROWS, GRID_COLS))

#     if not snapshot:
#         return current_n, DOOR_frac, WINDOW_frac, generation_grid

#     occ = snapshot.get("occupancy_matrix", {})
#     for label, count in occ.items():
#         if label in LABEL_TO_POS:
#             z, y, x = LABEL_TO_POS[label]
#             current_n[z, y, x] = count

#     for door in snapshot.get("doors", []):
#         for label in door.get("grid_cells", []):
#             if label in LABEL_TO_POS:
#                 z, y, x = LABEL_TO_POS[label]
#                 frac = DOOR_STATE_VALUE.get(door.get("state"), 0.0)
#                 DOOR_frac[z, y, x] = max(DOOR_frac[z, y, x], frac)

#     for window in snapshot.get("windows", []):
#         for label in window.get("grid_cells", []):
#             if label in LABEL_TO_POS:
#                 z, y, x = LABEL_TO_POS[label]
#                 frac = WINDOW_STATE_VALUE.get(window.get("state"), 0.0)
#                 WINDOW_frac[z, y, x] = max(WINDOW_frac[z, y, x], frac)

#     for person in snapshot.get("people", []):
#         labels = person.get("grid_cells", [])
#         if labels:
#             multiplier = ACTIVITY_MULTIPLIER.get(person.get("activity"), 1.0)
#             # Divide generation by number of cells occupied to maintain mass balance
#             gen_per_cell = (P_ppm_baseline * multiplier) / len(labels)
#             for label in labels:
#                 if label in LABEL_TO_POS:
#                     z, y, x = LABEL_TO_POS[label]
#                     generation_grid[z, y, x] += gen_per_cell

#     return current_n, DOOR_frac, WINDOW_frac, generation_grid

# # ==========================================================================
# # THREAD C — CO2 ENGINE
# # ==========================================================================
# def co2_engine_loop():
#     global C, latest_co2_data
#     print(f"\n✅ CO2 engine started — updating every {MACRO_INTERVAL_SEC:.0f}s\n")
#     next_tick = time.time()

#     while not stop_event.is_set():
#         next_tick += MACRO_INTERVAL_SEC

#         with state_lock:
#             snapshot = copy.deepcopy(latest_frame_data)

#         appliance_status = get_appliance_status_from_db()
#         ac_on  = (appliance_status.get("ac")  == "on")
#         fan_on = (appliance_status.get("fan") == "on")
#         AC  = AC_PRESENCE  & ac_on
#         FAN = FAN_PRESENCE & fan_on

#         current_n, DOOR_frac, WINDOW_frac, generation_grid = build_grids_from_snapshot(snapshot)

#         for _ in range(MICRO_STEPS_PER_TICK):
#             C = run_co2_micro_step(C, current_n, generation_grid, WINDOW_frac, DOOR_frac, AC, FAN)

#         co2_payload = {label: round(float(C[pos]), 1) for label, pos in LABEL_TO_POS.items()}
#         with state_lock:
#             latest_co2_data = {
#                 "timestamp":  time.time(),
#                 "co2_ppm":    co2_payload,
#                 "max_ppm":    round(float(np.max(C)), 1),
#                 "min_ppm":    round(float(np.min(C)), 1),
#                 "ac_on":      bool(ac_on),
#                 "fan_on":     bool(fan_on),
#             }

#         tick_time = time.strftime("%H:%M:%S")
#         print(f"\n{'='*72}")
#         print(f"CO2 TICK @ {tick_time}  (window: {MACRO_INTERVAL_SEC:.0f}s, {MICRO_STEPS_PER_TICK} micro-steps of dt={dt}s)")
#         print(f"{'-'*72}")
#         for label in ALL_LABELS:
#             z, y, x  = LABEL_TO_POS[label]
#             print(f"  {label.upper():10s} | People: {int(current_n[z, y, x]):2d} | "
#                   f"Door: {DOOR_frac[z, y, x]:.1f} | Window: {WINDOW_frac[z, y, x]:.1f} | "
#                   f"AC: {'ON ' if AC[z, y, x] else 'off'} | Fan: {'ON ' if FAN[z, y, x] else 'off'} | "
#                   f"Gen: {generation_grid[z, y, x]:7.3f} ppm/s | CO2: {C[z, y, x]:7.1f} ppm")

#         print(f"{'-'*72}")
#         print(f"  Room totals -> People (Base): {int(np.sum(current_n[0]))} | "
#               f"ACs ON: {int(np.sum(AC))}/{int(np.sum(AC_PRESENCE))} | "
#               f"Fans ON: {int(np.sum(FAN))}/{int(np.sum(FAN_PRESENCE))} | "
#               f"Min CO2: {np.min(C):.1f} ppm | Max CO2: {np.max(C):.1f} ppm")
#         print(f"{'='*72}")

#         sleep_time = next_tick - time.time()
#         if sleep_time > 0:
#             time.sleep(sleep_time)
#         else:
#             next_tick = time.time() 

# # ==========================================================================
# # THREAD B — FLASK API
# # ==========================================================================
# @app.route("/api/vision-data", methods=["GET"])
# def api_vision_data():
#     with state_lock:
#         return jsonify(latest_frame_data)

# @app.route("/api/co2-data", methods=["GET"])
# def api_co2_data():
#     with state_lock:
#         return jsonify(latest_co2_data)

# def run_flask_server():
#     app.run(host="0.0.0.0", port=5000, debug=False, use_reloader=False)

# # ==========================================================================
# # SETUP
# # ==========================================================================
# def setup():
#     global V_cell, P_ppm_baseline, C, AC_PRESENCE, FAN_PRESENCE

#     print("--- SETUP ---")
#     try:
#         num_doors   = int(input("Doors to monitor?   (0 = none): "))
#         num_windows = int(input("Windows to monitor? (0 = none): "))
#         num_ac      = int(input("How many AC units in the room?   (0 = none): "))
#         num_fans    = int(input("How many fans in the room?       (0 = none): "))
#     except ValueError:
#         print("Invalid input — defaulting to 0 for all.")
#         num_doors = num_windows = num_ac = num_fans = 0

#     cell_w = MAP_SIZE / GRID_COLS
#     cell_h = MAP_SIZE / GRID_ROWS

#     cap = cv2.VideoCapture(VIDEO_PATH)
#     ret, first_frame = cap.read()
#     if not ret:
#         print("❌ CRITICAL ERROR: Failed to load video at '{VIDEO_PATH}'!")
#         return None

#     # 1. Floor Map
#     room_corners = select_4_points("Setup Floor", first_frame, "Define the room floor.")
#     matrix       = cv2.getPerspectiveTransform(room_corners, FLAT_CORNERS)
#     inv_matrix   = cv2.getPerspectiveTransform(FLAT_CORNERS, room_corners)

#     # 2. Doors (Automatically applies to both lower .1 and upper .2 layers)
#     door_regions, door_cells = [], []
#     for i in range(num_doors):
#         pts = select_4_points(f"Setup Door {i+1}", first_frame, f"Define 4 corners of Door {i+1}.")
#         door_regions.append(pts)
#         base_x = (pts[2][0] + pts[3][0]) / 2.0
#         base_y = (pts[2][1] + pts[3][1]) / 2.0
#         grid_pos = map_to_grid(base_x, base_y, matrix, cell_w, cell_h, GRID_COLS, GRID_ROWS)
#         if grid_pos:
#             r, c = grid_pos
#             labels = [GRID_LABEL_MAP[(0, r, c)], GRID_LABEL_MAP[(1, r, c)]]
#         else:
#             labels = []
#         door_cells.append(labels)
#         print(f"  Door {i+1} saved inside: {', '.join(labels)}")

#     # 3. Windows (Prompt user for which vertical layers it affects)
#     window_regions, window_cells = [], []
#     for i in range(num_windows):
#         pts = select_4_points(f"Setup Window {i+1}", first_frame, f"Define 4 corners of Window {i+1}.")
#         window_regions.append(pts)
#         labels = prompt_multiple_grid_labels(f"Window {i+1} — which grid cells does it affect?")
#         window_cells.append(labels)
#         print(f"  Window {i+1} assigned to: {', '.join(labels)}")

#     # 4. AC Units
#     for i in range(num_ac):
#         labels = prompt_multiple_grid_labels(f"AC unit #{i+1} — which grid cells does it affect?")
#         for label in labels:
#             z, y, x = LABEL_TO_POS[label]
#             AC_PRESENCE[z, y, x] = True
#         print(f"  AC {i+1} placed in: {', '.join(labels)}")

#     # 5. Fan Units
#     for i in range(num_fans):
#         labels = prompt_multiple_grid_labels(f"Fan #{i+1} — which grid cells does it affect?")
#         for label in labels:
#             z, y, x = LABEL_TO_POS[label]
#             FAN_PRESENCE[z, y, x] = True
#         print(f"  Fan {i+1} placed in: {', '.join(labels)}")

#     print("\n--- Room Dimensions ---")
#     while True:
#         try:
#             room_L_ft = float(input("Room length (feet): "))
#             room_W_ft = float(input("Room width  (feet): "))
#             room_H_ft = float(input("Room height (feet): "))
#             if room_L_ft > 0 and room_W_ft > 0 and room_H_ft > 0: break
#         except ValueError: pass
#         print("  Please enter valid positive numbers.")

#     room_L = room_L_ft * 0.3048
#     room_W = room_W_ft * 0.3048
#     room_H = room_H_ft * 0.3048
#     V_total = room_L * room_W * room_H
#     V_cell  = V_total / (GRID_LAYERS * GRID_ROWS * GRID_COLS)

#     baseline_generation_m3_per_sec = 0.004 / 1000
#     P_ppm_baseline = (baseline_generation_m3_per_sec * 1e6) / V_cell

#     print(f"\nRoom volume: {V_total:.2f} m³  |  Per-cell volume: {V_cell:.2f} m³")

#     while True:
#         try:
#             start_co2 = float(input("\nStarting CO2 level for all cells (ppm): "))
#             break
#         except ValueError:
#             print("  Please enter a valid number.")

#     C = np.ones((GRID_LAYERS, GRID_ROWS, GRID_COLS)) * start_co2
#     print("\n✅ Setup complete.\n")

#     return {
#         "cap": cap, "matrix": matrix, "inv_matrix": inv_matrix, "room_corners": room_corners, 
#         "cell_w": cell_w, "cell_h": cell_h, "door_regions": door_regions, "door_cells": door_cells,
#         "window_regions": window_regions, "window_cells": window_cells, 
#         "num_doors": num_doors, "num_windows": num_windows,
#     }

# # ==========================================================================
# # THREAD A — MAIN VIDEO LOOP
# # ==========================================================================
# def main():
#     cfg = setup()
#     if cfg is None: return

#     cap, matrix, inv_matrix, room_corners = cfg["cap"], cfg["matrix"], cfg["inv_matrix"], cfg["room_corners"]
#     cell_w, cell_h = cfg["cell_w"], cfg["cell_h"]
#     door_regions, door_cells = cfg["door_regions"], cfg["door_cells"]
#     window_regions, window_cells = cfg["window_regions"], cfg["window_cells"]
#     num_doors, num_windows = cfg["num_doors"], cfg["num_windows"]

#     print("Loading models...")
#     pose_model   = YOLO(POSE_MODEL_PATH)
#     door_model   = YOLO(DOOR_MODEL_PATH)   if num_doors   > 0 else None
#     window_model = YOLO(WINDOW_MODEL_PATH) if num_windows > 0 else None
#     print("✅ All models loaded\n")

#     print("Starting CO2 engine thread...")
#     threading.Thread(target=co2_engine_loop, daemon=True).start()

#     cv2.namedWindow("Spatial Occupancy Mapper", cv2.WINDOW_NORMAL)
#     cv2.resizeWindow("Spatial Occupancy Mapper", 960, 540)

#     frame_counter = 0
#     show_debug    = False

#     while cap.isOpened():
#         ret, frame = cap.read()
#         if not ret: break

#         frame_counter += 1
#         grid_counts_3d = np.zeros((GRID_LAYERS, GRID_ROWS, GRID_COLS), dtype=int)

#         # ── People + Pose ───────────────────────────────────────────────────
#         results    = pose_model.track(frame, persist=True, verbose=False)
#         people_out = []

#         for r in results:
#             if r.boxes is None: continue
#             boxes  = r.boxes.xyxy.cpu().numpy()
#             kps_xy = r.keypoints.xy.cpu().numpy() if r.keypoints is not None else None
#             track_ids = (r.boxes.id.int().cpu().numpy() if r.boxes.id is not None else list(range(len(boxes))))

#             for idx, (box, track_id) in enumerate(zip(boxes, track_ids)):
#                 x1, y1, x2, y2 = map(int, box)
#                 bbox_h = max(y2 - y1, 1)
#                 cx, cy = (x1 + x2) / 2, (y1 + y2) / 2

#                 grid_pos = map_to_grid(cx, float(y2), matrix, cell_w, cell_h, GRID_COLS, GRID_ROWS)
#                 assigned_labels = []
                
#                 activity = "Unknown"
#                 if kps_xy is not None and idx < len(kps_xy):
#                     kp_smooth = smooth_keypoints(int(track_id), kps_xy[idx])
#                     update_path(int(track_id), cx, cy)
#                     raw_act = "Walking" if is_walking(int(track_id)) else classify_pose(kp_smooth, bbox_h)
#                     activity = smooth_activity(int(track_id), raw_act)
#                     draw_skeleton(frame, kp_smooth, ACTIVITY_COLORS.get(activity, DEFAULT_COLOR))
#                     draw_path_trail(frame, int(track_id), ACTIVITY_COLORS.get(activity, DEFAULT_COLOR))
                
#                 if grid_pos is not None:
#                     row, col = grid_pos
#                     # Assign to lower layer (.1)
#                     grid_counts_3d[0, row, col] += 1
#                     assigned_labels.append(GRID_LABEL_MAP[(0, row, col)])
#                     # Assign to upper layer (.2) if standing/walking/exercising
#                     if activity in ["Standing", "Walking", "Exercising"]:
#                         grid_counts_3d[1, row, col] += 1
#                         assigned_labels.append(GRID_LABEL_MAP[(1, row, col)])

#                 color = ACTIVITY_COLORS.get(activity, DEFAULT_COLOR)
#                 cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
#                 label = f"ID{track_id}: {activity}"
#                 if show_debug:
#                     label += f" | sprd:{get_path_spread(int(track_id)):.1f} len:{get_path_length(int(track_id)):.1f}"
#                 draw_box_label(frame, label, x1, y1, color)

#                 people_out.append({"track_id": int(track_id), "activity": activity, "grid_cells": assigned_labels})

#         # ── Doors ────────────────────────────────────────────────────────────
#         door_states = []
#         for i, door_pts in enumerate(door_regions):
#             dm   = cv2.getPerspectiveTransform(door_pts, FLAT_DOOR)
#             crop = cv2.warpPerspective(frame, dm, (DOOR_CROP_W, DOOR_CROP_H))
#             state, conf = get_best_detection(door_model, crop)
#             color = DOOR_CLASSES.get(state, DEFAULT_COLOR)
#             d_labels = door_cells[i]
#             cell_str = f" | {','.join(d_labels)}" if d_labels else " | OUT"
#             draw_polygon_label(frame, door_pts, f"D{i+1}: {state.upper()} ({conf:.0%}){cell_str}", color)
#             door_states.append({"door_id": i+1, "state": state, "confidence": round(conf, 3), "grid_cells": d_labels})

#         # ── Windows ───────────────────────────────────────────────────────────
#         window_states = []
#         for i, win_pts in enumerate(window_regions):
#             wm   = cv2.getPerspectiveTransform(win_pts, FLAT_WINDOW)
#             crop = cv2.warpPerspective(frame, wm, (WINDOW_CROP_W, WINDOW_CROP_H))
#             state, conf = get_best_detection(window_model, crop)
#             color = WINDOW_CLASSES.get(state, DEFAULT_COLOR)
#             w_labels = window_cells[i]
#             cell_str = f" | {','.join(w_labels)}" if w_labels else " | OUT"
#             draw_polygon_label(frame, win_pts, f"W{i+1}: {state.upper()} ({conf:.0%}){cell_str}", color)
#             window_states.append({"window_id": i+1, "state": state, "confidence": round(conf, 3), "grid_cells": w_labels})

#         matrix_payload = {label: int(grid_counts_3d[pos]) for pos, label in GRID_LABEL_MAP.items()}

#         with state_lock:
#             global latest_frame_data
#             latest_frame_data = {
#                 "frame_id":         frame_counter,
#                 "grid_dimensions":  {"layers": GRID_LAYERS, "rows": GRID_ROWS, "cols": GRID_COLS},
#                 "total_occupancy":  int(np.sum(grid_counts_3d)),
#                 "occupancy_matrix": matrix_payload,
#                 "people":           people_out,
#                 "doors":            door_states,
#                 "windows":          window_states,
#             }

#         draw_perspective_grid_and_counts(frame, grid_counts_3d, room_corners, inv_matrix,
#                                           cell_w, cell_h, GRID_COLS, GRID_ROWS)

#         y_off = 30
#         for lbl, col in ACTIVITY_COLORS.items():
#             cv2.rectangle(frame, (10, y_off-12), (25, y_off+2), col, -1)
#             cv2.putText(frame, lbl, (32, y_off), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 2)
#             y_off += 20

#         cv2.imshow("Spatial Occupancy Mapper", frame)

#         key = cv2.waitKey(1) & 0xFF
#         if key == ord('q'):
#             print("Stopped by user.")
#             break
#         elif key == ord('d'):
#             show_debug = not show_debug
#             print(f"Debug HUD: {'ON' if show_debug else 'OFF'}")

#     stop_event.set()
#     cap.release()
#     cv2.destroyAllWindows()

# if __name__ == "__main__":
#     main()


import os
import cv2
import json
import time
import copy
import threading
import numpy as np
from collections import deque, Counter
from flask import Flask, jsonify
from ultralytics import YOLO
from dotenv import load_dotenv
from pymongo import MongoClient
from pymongo.errors import PyMongoError
from .camera import Camera

load_dotenv()   # reads .env in the current working directory

# ==========================================================================
# GLOBAL SHARED STATE (across threads A / B / C)
# ==========================================================================
app               = Flask(__name__)
state_lock         = threading.Lock()
stop_event         = threading.Event()

latest_frame_data  = {}     # Thread A writes, Thread C reads (vision snapshot)
latest_co2_data    = {}     # Thread C writes, Thread B serves (CO2 snapshot)

# ==========================================================================
# CONFIGURATION — VISION & 3D GRID
# ==========================================================================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# VIDEO_PATH        = os.path.join(BASE_DIR, "cam_view.mp4")
# VIDEO_PATH          = "http://192.168.137.14:81/stream"
POSE_MODEL_PATH   = os.path.join(BASE_DIR, "yolov8n-pose.pt")
DOOR_MODEL_PATH   = os.path.join(BASE_DIR, "best_door.pt")
WINDOW_MODEL_PATH = os.path.join(BASE_DIR, "best_window.pt")

# 3D Grid dimensions (Layers, Rows, Cols)
GRID_LAYERS = 2
GRID_ROWS   = 2
GRID_COLS   = 2

MAP_SIZE  = 800
FLAT_CORNERS = np.array([
    [0, 0], [MAP_SIZE, 0], [MAP_SIZE, MAP_SIZE], [0, MAP_SIZE]
], dtype=np.float32)

# (Layer, Row, Col) -> Label mapping. Layer 0 = Lower (.1), Layer 1 = Upper (.2)
GRID_LABEL_MAP = {
    (0, 0, 0): "grid 3_1", (1, 0, 0): "grid 3_2",
    (0, 0, 1): "grid 1_1", (1, 0, 1): "grid 1_2",
    (0, 1, 0): "grid 4_1", (1, 1, 0): "grid 4_2",
    (0, 1, 1): "grid 2_1", (1, 1, 1): "grid 2_2",
}
LABEL_TO_POS = {v: k for k, v in GRID_LABEL_MAP.items()}
ALL_LABELS   = list(GRID_LABEL_MAP.values())

DOOR_CROP_W, DOOR_CROP_H = 200, 400
FLAT_DOOR = np.array([
    [0, 0], [DOOR_CROP_W, 0], [DOOR_CROP_W, DOOR_CROP_H], [0, DOOR_CROP_H]
], dtype=np.float32)

WINDOW_CROP_W, WINDOW_CROP_H = 300, 300
FLAT_WINDOW = np.array([
    [0, 0], [WINDOW_CROP_W, 0], [WINDOW_CROP_W, WINDOW_CROP_H], [0, WINDOW_CROP_H]
], dtype=np.float32)

HISTORY_LEN     = 30
KP_SMOOTH_LEN   = 5
WALK_SPREAD_THR = 18.0
WALK_LENGTH_THR = 40.0
MIN_HISTORY     = 8

ACTIVITY_COLORS = {
    "Standing":   (0, 255, 0),
    "Walking":    (0, 165, 255),
    "Sitting":    (255, 0, 0),
    "Exercising": (0, 255, 255),
    "Lying":      (0, 0, 255),
    "Unknown":    (128, 128, 128),
}
DOOR_CLASSES = {
    "Closed": (0, 0, 255),
    "Open":   (0, 255, 0),
    "Semi":   (0, 165, 255),
}
WINDOW_CLASSES = {
    "open":  (0, 255, 0),
    "close": (0, 0, 255),
}
DEFAULT_COLOR = (128, 128, 128)

NOSE       = 0
L_SHOULDER = 5;  R_SHOULDER = 6
L_HIP      = 11; R_HIP      = 12
L_KNEE     = 13; R_KNEE     = 14
L_ANKLE    = 15; R_ANKLE    = 16

path_history = {}
kp_history   = {}
act_history  = {}

# ==========================================================================
# CONFIGURATION — CO2 PHYSICS
# ==========================================================================
C_ext               = 450.0     
dt                  = 0.2       
MACRO_INTERVAL_SEC  = 5.0       
MICRO_STEPS_PER_TICK = int(MACRO_INTERVAL_SEC / dt)   
ACH_BASE             = 0.5

ACTIVITY_MULTIPLIER = {
    "Sitting":    1.0,
    "Standing":   1.0,
    "Walking":    2.0,
    "Exercising": 4.0,
    "Lying":      0.8,
    "Unknown":    1.0,
}

DOOR_STATE_VALUE = {"Closed": 0.0, "Semi": 0.5, "Open": 1.0}
WINDOW_STATE_VALUE = {"close": 0.0, "open": 1.0}

AC_PRESENCE  = np.zeros((GRID_LAYERS, GRID_ROWS, GRID_COLS), dtype=bool)
FAN_PRESENCE = np.zeros((GRID_LAYERS, GRID_ROWS, GRID_COLS), dtype=bool)

V_cell           = None
P_ppm_baseline   = None
C                = None

# ==========================================================================
# MONGODB CONNECTION
# ==========================================================================
MONGODB_URI = os.getenv("MONGODB_URI")
MONGODB_DATABASE   = "test"
MONGODB_COLLECTION = "digitalsockets"

NODE_VALUE_AC  = 103
NODE_VALUE_FAN = 104
WATT_ON_THRESHOLD = 5.0   
MONGO_TIMEOUT_MS  = 5000  

_last_known_status = {"ac": "off", "fan": "off"}
_mongo_client     = None
_mongo_collection = None

def _get_mongo_collection():
    global _mongo_client, _mongo_collection
    if _mongo_collection is not None:
        return _mongo_collection
    if not MONGODB_URI:
        return None
    try:
        _mongo_client = MongoClient(
            MONGODB_URI,
            serverSelectionTimeoutMS=MONGO_TIMEOUT_MS,
            connectTimeoutMS=MONGO_TIMEOUT_MS,
        )
        _mongo_client.admin.command("ping")   
        _mongo_collection = _mongo_client[MONGODB_DATABASE][MONGODB_COLLECTION]
        return _mongo_collection
    except PyMongoError:
        _mongo_client     = None
        _mongo_collection = None
        return None

def _fetch_latest_socket_doc(node_value):
    collection = _get_mongo_collection()
    if collection is None:
        return None
    try:
        return collection.find_one(
            {"nodeValue": node_value, "isDeleted": False},
            sort=[("updatedAt", -1)],   
        )
    except PyMongoError:
        return None

def _doc_to_on_off(doc):
    if doc is None:
        return None
    watt = doc.get("activityData", {}).get("watt", 0.0)
    return "on" if watt > WATT_ON_THRESHOLD else "off"

def get_appliance_status_from_db():
    global _last_known_status
    ac_doc  = _fetch_latest_socket_doc(NODE_VALUE_AC)
    fan_doc = _fetch_latest_socket_doc(NODE_VALUE_FAN)

    ac_status  = _doc_to_on_off(ac_doc)
    fan_status = _doc_to_on_off(fan_doc)

    if ac_status is not None:
        _last_known_status["ac"] = ac_status
    if fan_status is not None:
        _last_known_status["fan"] = fan_status

    return dict(_last_known_status)

# ==========================================================================
# VISION HELPERS
# ==========================================================================
def select_4_points(window_name, image, prompt_text):
    pts      = []
    img_copy = image.copy()

    def cb(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(pts) < 4:
            pts.append([x, y])
            cv2.circle(img_copy, (x, y), 2, (0, 0, 255), -1)
            if len(pts) > 1:
                cv2.line(img_copy, tuple(pts[-2]), tuple(pts[-1]), (0, 255, 0), 1)
            if len(pts) == 4:
                cv2.line(img_copy, tuple(pts[-1]), tuple(pts[0]), (0, 255, 0), 1)
            cv2.imshow(window_name, img_copy)

    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, 960, 540)
    cv2.imshow(window_name, img_copy)
    cv2.setMouseCallback(window_name, cb)

    print(f"\nINSTRUCTIONS: {prompt_text}")
    print("Click 4 points: 1.Top-Left -> 2.Top-Right -> 3.Bottom-Right -> 4.Bottom-Left")

    while len(pts) < 4:
        cv2.waitKey(10)

    cv2.destroyWindow(window_name)
    return np.array(pts, dtype=np.float32)

def prompt_multiple_grid_labels(prompt_text):
    """Prompts the user to select one or more layers/cells by their index."""
    print(f"\n{prompt_text}")
    for idx, label in enumerate(ALL_LABELS, start=1):
        print(f"  {idx}. {label}")
    while True:
        choices = input(f"  Choose one or more (comma-separated, e.g. 1,2): ")
        try:
            indices = [int(c.strip()) for c in choices.split(',')]
            valid_labels = []
            for idx in indices:
                if 1 <= idx <= len(ALL_LABELS):
                    valid_labels.append(ALL_LABELS[idx - 1])
            if valid_labels:
                return valid_labels
        except ValueError:
            pass
        print("  Invalid input, try again.")

def map_to_grid(x, y, matrix, cell_w, cell_h, cols, rows):
    pt       = np.array([[[x, y]]], dtype=np.float32)
    tx, ty   = cv2.perspectiveTransform(pt, matrix)[0][0]
    col, row = int(tx // cell_w), int(ty // cell_h)
    if 0 <= col < cols and 0 <= row < rows:
        return row, col
    return None

def draw_perspective_grid_and_counts(frame, counts_3d, room_corners,
                                      inv_matrix, cell_w, cell_h, cols, rows):
    # Grid lines — single pixel, semi-transparent feel via alpha blend
    overlay = frame.copy()
    for i in range(1, rows):
        s = cv2.perspectiveTransform(
            np.array([[[0, i*cell_h]]], dtype=np.float32), inv_matrix)[0][0].astype(int)
        e = cv2.perspectiveTransform(
            np.array([[[MAP_SIZE, i*cell_h]]], dtype=np.float32), inv_matrix)[0][0].astype(int)
        cv2.line(overlay, tuple(s), tuple(e), (200, 200, 200), 1)
    for i in range(1, cols):
        s = cv2.perspectiveTransform(
            np.array([[[i*cell_w, 0]]], dtype=np.float32), inv_matrix)[0][0].astype(int)
        e = cv2.perspectiveTransform(
            np.array([[[i*cell_w, MAP_SIZE]]], dtype=np.float32), inv_matrix)[0][0].astype(int)
        cv2.line(overlay, tuple(s), tuple(e), (200, 200, 200), 1)

    # Floor boundary — thin dashed-look via color only
    cv2.polylines(overlay, [room_corners.astype(int)], isClosed=True,
                  color=(0, 220, 0), thickness=1)

    # Blend grid onto frame at 60% opacity — looks clean, costs ~0ms
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

    # Cell labels — small, clean, no heavy shadow
    for row in range(rows):
        for col in range(cols):
            cx  = (col * cell_w) + (cell_w / 2)
            cy  = (row * cell_h) + (cell_h / 2)
            cam = cv2.perspectiveTransform(
                np.array([[[cx, cy]]], dtype=np.float32), inv_matrix)[0][0].astype(int)

            label_key = GRID_LABEL_MAP.get((0, row, col), "")
            lower_cnt = counts_3d[0, row, col]
            upper_cnt = counts_3d[1, row, col]
            txt = f"{label_key.upper()}: {lower_cnt}/{upper_cnt}"

            # Thin dark outline then coloured text — no thick shadow stroke
            cv2.putText(frame, txt, (cam[0]-55, cam[1]+8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 2)
            cv2.putText(frame, txt, (cam[0]-55, cam[1]+8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 230, 230), 1)

def draw_polygon_label(frame, pts_array, label, color):
    int_pts = pts_array.astype(int)

    # Thin semi-transparent filled polygon interior
    overlay = frame.copy()
    cv2.fillPoly(overlay, [int_pts], color=(color[0]//6, color[1]//6, color[2]//6))
    cv2.addWeighted(overlay, 0.25, frame, 0.75, 0, frame)

    # Thin outline
    cv2.polylines(frame, [int_pts], isClosed=True, color=color, thickness=1)

    # Compact pill label
    tx, ty      = int_pts[0][0], int_pts[0][1]
    fs          = 0.55
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, fs, 1)
    pad         = 4
    cv2.rectangle(frame, (tx, ty-th-pad*2), (tx+tw+pad*2, ty), color, -1)
    cv2.rectangle(frame, (tx, ty-th-pad*2), (tx+tw+pad*2, ty), (0,0,0), 1)  # thin border
    cv2.putText(frame, label, (tx+pad, ty-pad),
                cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), 1)

def get_best_detection(model, crop):
    if crop.size == 0: return "error", 0.0
    results = model(crop, verbose=False)
    boxes   = results[0].boxes
    if boxes is None or len(boxes) == 0: return "Unknown", 0.0
    confs = boxes.conf.cpu().numpy()
    best  = int(np.argmax(confs))
    state = model.names[int(boxes.cls[best].cpu().numpy())]
    return state, float(confs[best])

def update_path(track_id, cx, cy):
    if track_id not in path_history: path_history[track_id] = deque(maxlen=HISTORY_LEN)
    path_history[track_id].append((cx, cy))

def get_path_spread(track_id):
    pts = path_history.get(track_id)
    if pts is None or len(pts) < MIN_HISTORY: return 0.0
    arr = np.array(pts)
    return float(np.std(arr[:, 0]) + np.std(arr[:, 1]))

def get_path_length(track_id):
    pts = path_history.get(track_id)
    if pts is None or len(pts) < 2: return 0.0
    arr = np.array(pts)
    return float(np.sum(np.linalg.norm(np.diff(arr, axis=0), axis=1)))

def is_walking(track_id):
    return (get_path_spread(track_id) > WALK_SPREAD_THR and
            get_path_length(track_id) > WALK_LENGTH_THR)

def draw_path_trail(frame, track_id, color):
    pts = path_history.get(track_id)
    if pts is None or len(pts) < 2:
        return
    pts_list = list(pts)
    n        = len(pts_list)
    for i in range(1, n):
        alpha = i / n
        faded = tuple(int(c * alpha) for c in color)
        pt1   = (int(pts_list[i-1][0]), int(pts_list[i-1][1]))
        pt2   = (int(pts_list[i][0]),   int(pts_list[i][1]))
        cv2.line(frame, pt1, pt2, faded, 1)   # always 1px — was 2 at end
    # Current position — small filled dot with thin ring
    last = (int(pts_list[-1][0]), int(pts_list[-1][1]))
    cv2.circle(frame, last, 3, color, -1)
    cv2.circle(frame, last, 4, (255,255,255), 1)

def smooth_keypoints(track_id, kp_raw):
    if track_id not in kp_history: kp_history[track_id] = deque(maxlen=KP_SMOOTH_LEN)
    kp_history[track_id].append(kp_raw)
    return np.mean(np.array(kp_history[track_id]), axis=0)

def smooth_activity(track_id, new_label):
    if track_id not in act_history: act_history[track_id] = deque(maxlen=HISTORY_LEN)
    act_history[track_id].append(new_label)
    return Counter(act_history[track_id]).most_common(1)[0][0]

def get_angle(a, b, c):
    a, b, c = np.array(a), np.array(b), np.array(c)
    ba, bc  = a - b, c - b
    cos     = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-6)
    return np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))

def classify_pose(kp, bbox_h):
    l_shoulder = kp[L_SHOULDER]; r_shoulder = kp[R_SHOULDER]
    l_hip      = kp[L_HIP];      r_hip      = kp[R_HIP]
    l_knee     = kp[L_KNEE];     r_knee     = kp[R_KNEE]
    l_ankle    = kp[L_ANKLE];    r_ankle    = kp[R_ANKLE]
    nose       = kp[NOSE]

    mid_shoulder = (l_shoulder + r_shoulder) / 2
    mid_hip      = (l_hip      + r_hip)      / 2
    mid_knee     = (l_knee     + r_knee)     / 2
    mid_ankle    = (l_ankle    + r_ankle)    / 2

    bbox_h        = max(bbox_h, 1)
    vertical_span = abs(nose[1]      - mid_ankle[1]) / bbox_h
    hip_knee_gap  = abs(mid_hip[1]   - mid_knee[1])  / bbox_h

    avg_knee = (get_angle(l_hip, l_knee, l_ankle) +
                get_angle(r_hip, r_knee, r_ankle)) / 2
    avg_hip  = (get_angle(l_shoulder, l_hip, l_knee) +
                get_angle(r_shoulder, r_hip, r_knee)) / 2

    if vertical_span < 0.35: return "Lying"
    if avg_knee < 110 and hip_knee_gap < 0.18: return "Sitting"
    if avg_knee < 145 and avg_hip < 160 and vertical_span > 0.45: return "Exercising"
    if avg_knee > 155 and vertical_span > 0.65: return "Standing"
    return "Unknown"

def draw_skeleton(frame, kp, color):
    connections = [
        (0,1),(0,2),(1,3),(2,4),
        (5,6),(5,7),(7,9),(6,8),(8,10),
        (5,11),(6,12),(11,12),
        (11,13),(13,15),(12,14),(14,16),
    ]
    # Dimmed bone lines — slightly transparent version of activity color
    bone_color = tuple(int(c * 0.7) for c in color)
    for i, j in connections:
        x1, y1 = int(kp[i][0]), int(kp[i][1])
        x2, y2 = int(kp[j][0]), int(kp[j][1])
        if x1 > 0 and y1 > 0 and x2 > 0 and y2 > 0:
            cv2.line(frame, (x1, y1), (x2, y2), bone_color, 1)
    # Small bright joints
    for i in range(17):
        x, y = int(kp[i][0]), int(kp[i][1])
        if x > 0 and y > 0:
            cv2.circle(frame, (x, y), 2, (255, 255, 255), -1)  # white dot
            cv2.circle(frame, (x, y), 2, color, 1)              # colored ring

def draw_box_label(frame, label, x1, y1, color):
    fs          = 0.50
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, fs, 1)
    pad         = 3
    # Semi-transparent pill via overlay
    overlay = frame.copy()
    cv2.rectangle(overlay, (x1, y1-th-pad*2), (x1+tw+pad*2, y1), color, -1)
    cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)
    cv2.rectangle(frame, (x1, y1-th-pad*2), (x1+tw+pad*2, y1), color, 1)
    cv2.putText(frame, label, (x1+pad, y1-pad),
                cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), 1)

# ==========================================================================
# CO2 PHYSICS FUNCTIONS  (3D Adapted)
# ==========================================================================
def calculate_ventilation_rate(window_frac, door_frac, ac_on, fan_on, base_ach):
    ach = base_ach
    ach += window_frac * 20.0
    ach += door_frac   * 20.0
    if ac_on: ach += 0.05
    if fan_on: ach += 0.05
    return min(ach, 40.0)

def calculate_global_interaction(WINDOW_frac, DOOR_frac, AC, FAN):
    ach_global = 0.0
    any_window = np.any(WINDOW_frac > 0)
    any_door   = np.any(DOOR_frac   > 0)
    any_fan    = np.any(FAN)
    any_ac     = np.any(AC)

    if any_window and any_fan: ach_global += 35.0
    if any_window and any_door: ach_global += 35.0
    if any_door and any_fan: ach_global += 35.0
    if any_ac and any_fan: ach_global += 0.5
    if any_window and any_fan and any_door: ach_global += 40.0
    if any_window and any_fan and any_door and any_ac: ach_global += 40.0

    return min(ach_global, 40.0)

def calculate_mixing_coefficient(fan_on, ac_on, window_frac, door_frac):
    kappa = 0.02
    if fan_on: kappa += 0.03
    if ac_on: kappa += 0.03
    kappa += window_frac * 0.03
    kappa += door_frac   * 0.03
    if fan_on:
        kappa += 0.10 * window_frac
        kappa += 0.10 * door_frac
    if ac_on:
        kappa += 0.08 * window_frac
        kappa += 0.08 * door_frac
    return min(kappa, 0.5)

def get_neighbors_with_weights_3d(z, y, x, layers, rows, cols):
    neighbors = []
    # Horizontal (x, y) 
    if x > 0: neighbors.append((z, y, x-1, 0.5))
    if x < cols-1: neighbors.append((z, y, x+1, 1.5))
    if y > 0: neighbors.append((z, y-1, x, 1.0))
    if y < rows-1: neighbors.append((z, y+1, x, 1.0))
    # Vertical (z)
    if z > 0: neighbors.append((z-1, y, x, 1.0))
    if z < layers-1: neighbors.append((z+1, y, x, 1.0))
    return neighbors

def run_co2_micro_step(C, current_n, generation_grid, WINDOW_frac, DOOR_frac, AC, FAN):
    layers, rows, cols = C.shape
    C_new = np.copy(C)

    global_ach = calculate_global_interaction(WINDOW_frac, DOOR_frac, AC, FAN)

    ventilation_grid = np.zeros((layers, rows, cols))
    mixing_grid      = np.zeros((layers, rows, cols))
    for z in range(layers):
        for y in range(rows):
            for x in range(cols):
                local_ach = calculate_ventilation_rate(
                    WINDOW_frac[z, y, x], DOOR_frac[z, y, x], AC[z, y, x], FAN[z, y, x], ACH_BASE
                )
                ventilation_grid[z, y, x] = min(local_ach + global_ach, 40.0)
                mixing_grid[z, y, x] = calculate_mixing_coefficient(
                    FAN[z, y, x], AC[z, y, x], WINDOW_frac[z, y, x], DOOR_frac[z, y, x]
                )

    for z in range(layers):
        for y in range(rows):
            for x in range(cols):
                ACH_total = ventilation_grid[z, y, x]
                lambda_v  = ACH_total / 3600
                ventilation = lambda_v * (C_ext - C[z, y, x])

                generation = generation_grid[z, y, x]

                kappa = mixing_grid[z, y, x]
                mixing = 0.0
                neighbors = get_neighbors_with_weights_3d(z, y, x, layers, rows, cols)
                for nz, ny, nx, weight in neighbors:
                    if z == 1 and nz == 0 and current_n[0, y, x] > 0:
                        weight *= 2.5
                    if np.sum(FAN) == 0 and (ny != y or nx != x):
                        weight *= 0.4
                    mixing += kappa * weight * (C[nz, ny, nx] - C[z, y, x])

                # Buoyancy (heat plume) — z=0 is lower layer, z=1 is upper layer
                buoyancy = 0.0
                if z == 1:
                    people_below = current_n[0, y, x]
                    if people_below > 0:
                        buoyancy = (0.3 * people_below * (C[0, y, x] - C[1, y, x])) + (0.05 * people_below)
                elif z == 0:
                    if current_n[0, y, x] > 0:
                        buoyancy = -0.3 * current_n[0, y, x] * (C[0, y, x] - C[1, y, x])

                dCdt = generation + ventilation + mixing + buoyancy
                C_new[z, y, x] = C[z, y, x] + dCdt * dt
                C_new[z, y, x] = max(C_new[z, y, x], C_ext * 0.95)

    return C_new

# ==========================================================================
# SNAPSHOT -> GRID CONVERSION
# ==========================================================================
def build_grids_from_snapshot(snapshot):
    current_n         = np.zeros((GRID_LAYERS, GRID_ROWS, GRID_COLS))
    DOOR_frac         = np.zeros((GRID_LAYERS, GRID_ROWS, GRID_COLS))
    WINDOW_frac       = np.zeros((GRID_LAYERS, GRID_ROWS, GRID_COLS))
    generation_grid   = np.zeros((GRID_LAYERS, GRID_ROWS, GRID_COLS))

    if not snapshot:
        return current_n, DOOR_frac, WINDOW_frac, generation_grid

    occ = snapshot.get("occupancy_matrix", {})
    for label, count in occ.items():
        if label in LABEL_TO_POS:
            z, y, x = LABEL_TO_POS[label]
            current_n[z, y, x] = count

    for door in snapshot.get("doors", []):
        for label in door.get("grid_cells", []):
            if label in LABEL_TO_POS:
                z, y, x = LABEL_TO_POS[label]
                frac = DOOR_STATE_VALUE.get(door.get("state"), 0.0)
                DOOR_frac[z, y, x] = max(DOOR_frac[z, y, x], frac)

    for window in snapshot.get("windows", []):
        for label in window.get("grid_cells", []):
            if label in LABEL_TO_POS:
                z, y, x = LABEL_TO_POS[label]
                frac = WINDOW_STATE_VALUE.get(window.get("state"), 0.0)
                WINDOW_frac[z, y, x] = max(WINDOW_frac[z, y, x], frac)

    for person in snapshot.get("people", []):
        labels = person.get("grid_cells", [])
        if labels:
            multiplier = ACTIVITY_MULTIPLIER.get(person.get("activity"), 1.0)
            # Divide generation by number of cells occupied to maintain mass balance
            gen_per_cell = (P_ppm_baseline * multiplier) / len(labels)
            for label in labels:
                if label in LABEL_TO_POS:
                    z, y, x = LABEL_TO_POS[label]
                    generation_grid[z, y, x] += gen_per_cell

    return current_n, DOOR_frac, WINDOW_frac, generation_grid

# ==========================================================================
# THREAD C — CO2 ENGINE
# ==========================================================================
def co2_engine_loop():
    global C, latest_co2_data
    print(f"\n✅ CO2 engine started — updating every {MACRO_INTERVAL_SEC:.0f}s\n")
    next_tick = time.time()

    while not stop_event.is_set():
        next_tick += MACRO_INTERVAL_SEC

        with state_lock:
            snapshot = copy.deepcopy(latest_frame_data)

        appliance_status = get_appliance_status_from_db()
        ac_on  = (appliance_status.get("ac")  == "on")
        fan_on = (appliance_status.get("fan") == "on")
        AC  = AC_PRESENCE  & ac_on
        FAN = FAN_PRESENCE & fan_on

        current_n, DOOR_frac, WINDOW_frac, generation_grid = build_grids_from_snapshot(snapshot)

        for _ in range(MICRO_STEPS_PER_TICK):
            C = run_co2_micro_step(C, current_n, generation_grid, WINDOW_frac, DOOR_frac, AC, FAN)

        co2_payload = {label: round(float(C[pos]), 1) for label, pos in LABEL_TO_POS.items()}
        with state_lock:
            latest_co2_data = {
                "timestamp":  time.time(),
                "co2_ppm":    co2_payload,
                "max_ppm":    round(float(np.max(C)), 1),
                "min_ppm":    round(float(np.min(C)), 1),
                "ac_on":      bool(ac_on),
                "fan_on":     bool(fan_on),
            }

        tick_time = time.strftime("%H:%M:%S")
        print(f"\n{'='*72}")
        print(f"CO2 TICK @ {tick_time}  (window: {MACRO_INTERVAL_SEC:.0f}s, {MICRO_STEPS_PER_TICK} micro-steps of dt={dt}s)")
        print(f"{'-'*72}")
        for label in ALL_LABELS:
            z, y, x  = LABEL_TO_POS[label]
            print(f"  {label.upper():10s} | People: {int(current_n[z, y, x]):2d} | "
                  f"Door: {DOOR_frac[z, y, x]:.1f} | Window: {WINDOW_frac[z, y, x]:.1f} | "
                  f"AC: {'ON ' if AC[z, y, x] else 'off'} | Fan: {'ON ' if FAN[z, y, x] else 'off'} | "
                  f"Gen: {generation_grid[z, y, x]:7.3f} ppm/s | CO2: {C[z, y, x]:7.1f} ppm")

        print(f"{'-'*72}")
        print(f"  Room totals -> People (Base): {int(np.sum(current_n[0]))} | "
              f"ACs ON: {int(np.sum(AC))}/{int(np.sum(AC_PRESENCE))} | "
              f"Fans ON: {int(np.sum(FAN))}/{int(np.sum(FAN_PRESENCE))} | "
              f"Min CO2: {np.min(C):.1f} ppm | Max CO2: {np.max(C):.1f} ppm")
        print(f"{'='*72}")

        sleep_time = next_tick - time.time()
        if sleep_time > 0:
            time.sleep(sleep_time)
        else:
            next_tick = time.time() 

# ==========================================================================
# THREAD B — FLASK API
# ==========================================================================
@app.route("/api/vision-data", methods=["GET"])
def api_vision_data():
    with state_lock:
        return jsonify(latest_frame_data)

@app.route("/api/co2-data", methods=["GET"])
def api_co2_data():
    with state_lock:
        return jsonify(latest_co2_data)

def run_flask_server():
    app.run(host="0.0.0.0", port=5000, debug=False, use_reloader=False)

# ==========================================================================
# SETUP
# ==========================================================================
# def setup():
    # global V_cell, P_ppm_baseline, C, AC_PRESENCE, FAN_PRESENCE

    # print("--- SETUP ---")
    # try:
    #     num_doors   = int(input("Doors to monitor?   (0 = none): "))
    #     num_windows = int(input("Windows to monitor? (0 = none): "))
    #     num_ac      = int(input("How many AC units in the room?   (0 = none): "))
    #     num_fans    = int(input("How many fans in the room?       (0 = none): "))
    # except ValueError:
    #     print("Invalid input — defaulting to 0 for all.")
    #     num_doors = num_windows = num_ac = num_fans = 0

    # cell_w = MAP_SIZE / GRID_COLS
    # cell_h = MAP_SIZE / GRID_ROWS

    # # cap = cv2.VideoCapture(VIDEO_PATH)
    # cam = Camera()
    # cam.start()
    # ret, first_frame = cap.read()
    # if not ret:
    #     print("❌ CRITICAL ERROR: Failed to load video at '{VIDEO_PATH}'!")
    #     return None

    # # 1. Floor Map
    # room_corners = select_4_points("Setup Floor", first_frame, "Define the room floor.")
    # matrix       = cv2.getPerspectiveTransform(room_corners, FLAT_CORNERS)
    # inv_matrix   = cv2.getPerspectiveTransform(FLAT_CORNERS, room_corners)

    # # 2. Doors (Automatically applies to both lower .1 and upper .2 layers)
    # door_regions, door_cells = [], []
    # for i in range(num_doors):
    #     pts = select_4_points(f"Setup Door {i+1}", first_frame, f"Define 4 corners of Door {i+1}.")
    #     door_regions.append(pts)
    #     base_x = (pts[2][0] + pts[3][0]) / 2.0
    #     base_y = (pts[2][1] + pts[3][1]) / 2.0
    #     grid_pos = map_to_grid(base_x, base_y, matrix, cell_w, cell_h, GRID_COLS, GRID_ROWS)
    #     if grid_pos:
    #         r, c = grid_pos
    #         labels = [GRID_LABEL_MAP[(0, r, c)], GRID_LABEL_MAP[(1, r, c)]]
    #     else:
    #         labels = []
    #     door_cells.append(labels)
    #     print(f"  Door {i+1} saved inside: {', '.join(labels)}")

    # # 3. Windows (Prompt user for which vertical layers it affects)
    # window_regions, window_cells = [], []
    # for i in range(num_windows):
    #     pts = select_4_points(f"Setup Window {i+1}", first_frame, f"Define 4 corners of Window {i+1}.")
    #     window_regions.append(pts)
    #     labels = prompt_multiple_grid_labels(f"Window {i+1} — which grid cells does it affect?")
    #     window_cells.append(labels)
    #     print(f"  Window {i+1} assigned to: {', '.join(labels)}")

    # # 4. AC Units
    # for i in range(num_ac):
    #     labels = prompt_multiple_grid_labels(f"AC unit #{i+1} — which grid cells does it affect?")
    #     for label in labels:
    #         z, y, x = LABEL_TO_POS[label]
    #         AC_PRESENCE[z, y, x] = True
    #     print(f"  AC {i+1} placed in: {', '.join(labels)}")

    # # 5. Fan Units
    # for i in range(num_fans):
    #     labels = prompt_multiple_grid_labels(f"Fan #{i+1} — which grid cells does it affect?")
    #     for label in labels:
    #         z, y, x = LABEL_TO_POS[label]
    #         FAN_PRESENCE[z, y, x] = True
    #     print(f"  Fan {i+1} placed in: {', '.join(labels)}")

    # print("\n--- Room Dimensions ---")
    # while True:
    #     try:
    #         room_L_ft = float(input("Room length (feet): "))
    #         room_W_ft = float(input("Room width  (feet): "))
    #         room_H_ft = float(input("Room height (feet): "))
    #         if room_L_ft > 0 and room_W_ft > 0 and room_H_ft > 0: break
    #     except ValueError: pass
    #     print("  Please enter valid positive numbers.")

    # room_L = room_L_ft * 0.3048
    # room_W = room_W_ft * 0.3048
    # room_H = room_H_ft * 0.3048
    # V_total = room_L * room_W * room_H
    # V_cell  = V_total / (GRID_LAYERS * GRID_ROWS * GRID_COLS)

    # baseline_generation_m3_per_sec = 0.004 / 1000
    # P_ppm_baseline = (baseline_generation_m3_per_sec * 1e6) / V_cell

    # print(f"\nRoom volume: {V_total:.2f} m³  |  Per-cell volume: {V_cell:.2f} m³")

    # while True:
    #     try:
    #         start_co2 = float(input("\nStarting CO2 level for all cells (ppm): "))
    #         break
    #     except ValueError:
    #         print("  Please enter a valid number.")

    # C = np.ones((GRID_LAYERS, GRID_ROWS, GRID_COLS)) * start_co2
    # print("\n✅ Setup complete.\n")

    # return {
    #     "cap": cap, "matrix": matrix, "inv_matrix": inv_matrix, "room_corners": room_corners, 
    #     "cell_w": cell_w, "cell_h": cell_h, "door_regions": door_regions, "door_cells": door_cells,
    #     "window_regions": window_regions, "window_cells": window_cells, 
    #     "num_doors": num_doors, "num_windows": num_windows,
    # }
def setup():
    global V_cell, P_ppm_baseline, C, AC_PRESENCE, FAN_PRESENCE

    print("--- SETUP ---")

    try:
        num_doors = int(input("Doors to monitor?   (0 = none): "))
        num_windows = int(input("Windows to monitor? (0 = none): "))
        num_ac = int(input("How many AC units in the room?   (0 = none): "))
        num_fans = int(input("How many fans in the room?       (0 = none): "))
    except ValueError:
        print("Invalid input — defaulting to 0 for all.")
        num_doors = num_windows = num_ac = num_fans = 0

    cell_w = MAP_SIZE / GRID_COLS
    cell_h = MAP_SIZE / GRID_ROWS

    # -------------------------------------------------
    # Start RTSP Camera
    # -------------------------------------------------

    cam = Camera()
    cam.start()

    print("Waiting for first camera frame...")

    first_frame = None

    while first_frame is None:
        first_frame = cam.get_frame()
        time.sleep(0.01)

    print("Camera Ready")

    # -------------------------------------------------
    # Floor Map
    # -------------------------------------------------

    room_corners = select_4_points(
        "Setup Floor",
        first_frame,
        "Define the room floor."
    )

    matrix = cv2.getPerspectiveTransform(room_corners, FLAT_CORNERS)
    inv_matrix = cv2.getPerspectiveTransform(FLAT_CORNERS, room_corners)

    # -------------------------------------------------
    # Doors
    # -------------------------------------------------

    door_regions = []
    door_cells = []

    for i in range(num_doors):

        pts = select_4_points(
            f"Setup Door {i+1}",
            first_frame,
            f"Define 4 corners of Door {i+1}."
        )

        door_regions.append(pts)

        base_x = (pts[2][0] + pts[3][0]) / 2.0
        base_y = (pts[2][1] + pts[3][1]) / 2.0

        grid_pos = map_to_grid(
            base_x,
            base_y,
            matrix,
            cell_w,
            cell_h,
            GRID_COLS,
            GRID_ROWS
        )

        if grid_pos:
            r, c = grid_pos
            labels = [
                GRID_LABEL_MAP[(0, r, c)],
                GRID_LABEL_MAP[(1, r, c)]
            ]
        else:
            labels = []

        door_cells.append(labels)

        print(f"Door {i+1} saved inside: {', '.join(labels)}")

    # -------------------------------------------------
    # Windows
    # -------------------------------------------------

    window_regions = []
    window_cells = []

    for i in range(num_windows):

        pts = select_4_points(
            f"Setup Window {i+1}",
            first_frame,
            f"Define 4 corners of Window {i+1}."
        )

        window_regions.append(pts)

        labels = prompt_multiple_grid_labels(
            f"Window {i+1} — which grid cells does it affect?"
        )

        window_cells.append(labels)

        print(f"Window {i+1} assigned to: {', '.join(labels)}")

    # -------------------------------------------------
    # AC
    # -------------------------------------------------

    for i in range(num_ac):

        labels = prompt_multiple_grid_labels(
            f"AC unit #{i+1} — which grid cells does it affect?"
        )

        for label in labels:
            z, y, x = LABEL_TO_POS[label]
            AC_PRESENCE[z, y, x] = True

        print(f"AC {i+1} placed in: {', '.join(labels)}")

    # -------------------------------------------------
    # Fan
    # -------------------------------------------------

    for i in range(num_fans):

        labels = prompt_multiple_grid_labels(
            f"Fan #{i+1} — which grid cells does it affect?"
        )

        for label in labels:
            z, y, x = LABEL_TO_POS[label]
            FAN_PRESENCE[z, y, x] = True

        print(f"Fan {i+1} placed in: {', '.join(labels)}")

    print("\n--- Room Dimensions ---")

    while True:

        try:

            room_L_ft = float(input("Room length (feet): "))
            room_W_ft = float(input("Room width  (feet): "))
            room_H_ft = float(input("Room height (feet): "))

            if room_L_ft > 0 and room_W_ft > 0 and room_H_ft > 0:
                break

        except ValueError:
            pass

        print("Please enter valid positive numbers.")

    room_L = room_L_ft * 0.3048
    room_W = room_W_ft * 0.3048
    room_H = room_H_ft * 0.3048

    V_total = room_L * room_W * room_H
    V_cell = V_total / (GRID_LAYERS * GRID_ROWS * GRID_COLS)

    baseline_generation_m3_per_sec = 0.004 / 1000
    P_ppm_baseline = (baseline_generation_m3_per_sec * 1e6) / V_cell

    print(f"\nRoom volume: {V_total:.2f} m³")
    print(f"Per-cell volume: {V_cell:.2f} m³")

    while True:

        try:
            start_co2 = float(input("\nStarting CO2 level for all cells (ppm): "))
            break

        except ValueError:
            print("Please enter a valid number.")

    C = np.ones((GRID_LAYERS, GRID_ROWS, GRID_COLS)) * start_co2

    print("\nSetup complete.\n")

    return {
        "cam": cam,
        "matrix": matrix,
        "inv_matrix": inv_matrix,
        "room_corners": room_corners,
        "cell_w": cell_w,
        "cell_h": cell_h,
        "door_regions": door_regions,
        "door_cells": door_cells,
        "window_regions": window_regions,
        "window_cells": window_cells,
        "num_doors": num_doors,
        "num_windows": num_windows,
    }
# ==========================================================================
# THREAD A — MAIN VIDEO LOOP
# ==========================================================================
def main():
    cfg = setup()
    if cfg is None: return

    # cap, matrix, inv_matrix, room_corners = cfg["cap"], cfg["matrix"], cfg["inv_matrix"], cfg["room_corners"]
    cam, matrix, inv_matrix, room_corners = (cfg["cam"],cfg["matrix"],cfg["inv_matrix"],cfg["room_corners"],)
    cell_w, cell_h = cfg["cell_w"], cfg["cell_h"]
    door_regions, door_cells = cfg["door_regions"], cfg["door_cells"]
    window_regions, window_cells = cfg["window_regions"], cfg["window_cells"]
    num_doors, num_windows = cfg["num_doors"], cfg["num_windows"]

    print("Loading models...")
    pose_model   = YOLO(POSE_MODEL_PATH)
    door_model   = YOLO(DOOR_MODEL_PATH)   if num_doors   > 0 else None
    window_model = YOLO(WINDOW_MODEL_PATH) if num_windows > 0 else None
    print("✅ All models loaded\n")

    print("Starting CO2 engine thread...")
    threading.Thread(target=co2_engine_loop, daemon=True).start()

    cv2.namedWindow("Spatial Occupancy Mapper", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Spatial Occupancy Mapper", 960, 540)

    frame_counter = 0
    show_debug    = False

    # while cap.isOpened():
    #     ret, frame = cap.read()
    while True:
        frame = cam.get_frame()

        if frame is None:
            time.sleep(0.005)
            continue
        frame_counter += 1
        grid_counts_3d = np.zeros((GRID_LAYERS, GRID_ROWS, GRID_COLS), dtype=int)

        # ── People + Pose ───────────────────────────────────────────────────
        results    = pose_model.track(frame, persist=True, verbose=False)
        people_out = []

        for r in results:
            if r.boxes is None: continue
            boxes  = r.boxes.xyxy.cpu().numpy()
            kps_xy = r.keypoints.xy.cpu().numpy() if r.keypoints is not None else None
            track_ids = (r.boxes.id.int().cpu().numpy() if r.boxes.id is not None else list(range(len(boxes))))

            for idx, (box, track_id) in enumerate(zip(boxes, track_ids)):
                x1, y1, x2, y2 = map(int, box)
                bbox_h = max(y2 - y1, 1)
                cx, cy = (x1 + x2) / 2, (y1 + y2) / 2

                grid_pos = map_to_grid(cx, float(y2), matrix, cell_w, cell_h, GRID_COLS, GRID_ROWS)
                assigned_labels = []
                
                activity = "Unknown"
                if kps_xy is not None and idx < len(kps_xy):
                    kp_smooth = smooth_keypoints(int(track_id), kps_xy[idx])
                    update_path(int(track_id), cx, cy)
                    raw_act = "Walking" if is_walking(int(track_id)) else classify_pose(kp_smooth, bbox_h)
                    activity = smooth_activity(int(track_id), raw_act)
                    draw_skeleton(frame, kp_smooth, ACTIVITY_COLORS.get(activity, DEFAULT_COLOR))
                    draw_path_trail(frame, int(track_id), ACTIVITY_COLORS.get(activity, DEFAULT_COLOR))
                
                if grid_pos is not None:
                    row, col = grid_pos
                    # Assign to lower layer (.1)
                    grid_counts_3d[0, row, col] += 1
                    assigned_labels.append(GRID_LABEL_MAP[(0, row, col)])
                    # Assign to upper layer (.2) if standing/walking/exercising
                    if activity in ["Standing", "Walking", "Exercising"]:
                        grid_counts_3d[1, row, col] += 1
                        assigned_labels.append(GRID_LABEL_MAP[(1, row, col)])

                color = ACTIVITY_COLORS.get(activity, DEFAULT_COLOR)
                # cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 1)   # was 2

                label = f"ID{track_id}: {activity}"
                if show_debug:
                    label += f" | sprd:{get_path_spread(int(track_id)):.1f} len:{get_path_length(int(track_id)):.1f}"
                draw_box_label(frame, label, x1, y1, color)

                people_out.append({"track_id": int(track_id), "activity": activity, "grid_cells": assigned_labels})

        # ── Doors ────────────────────────────────────────────────────────────
        door_states = []
        for i, door_pts in enumerate(door_regions):
            dm   = cv2.getPerspectiveTransform(door_pts, FLAT_DOOR)
            crop = cv2.warpPerspective(frame, dm, (DOOR_CROP_W, DOOR_CROP_H))
            state, conf = get_best_detection(door_model, crop)
            color = DOOR_CLASSES.get(state, DEFAULT_COLOR)
            d_labels = door_cells[i]
            cell_str = f" | {','.join(d_labels)}" if d_labels else " | OUT"
            draw_polygon_label(frame, door_pts, f"D{i+1}: {state.upper()} ({conf:.0%}){cell_str}", color)
            door_states.append({"door_id": i+1, "state": state, "confidence": round(conf, 3), "grid_cells": d_labels})

        # ── Windows ───────────────────────────────────────────────────────────
        window_states = []
        for i, win_pts in enumerate(window_regions):
            wm   = cv2.getPerspectiveTransform(win_pts, FLAT_WINDOW)
            crop = cv2.warpPerspective(frame, wm, (WINDOW_CROP_W, WINDOW_CROP_H))
            state, conf = get_best_detection(window_model, crop)
            color = WINDOW_CLASSES.get(state, DEFAULT_COLOR)
            w_labels = window_cells[i]
            cell_str = f" | {','.join(w_labels)}" if w_labels else " | OUT"
            draw_polygon_label(frame, win_pts, f"W{i+1}: {state.upper()} ({conf:.0%}){cell_str}", color)
            window_states.append({"window_id": i+1, "state": state, "confidence": round(conf, 3), "grid_cells": w_labels})

        matrix_payload = {label: int(grid_counts_3d[pos]) for pos, label in GRID_LABEL_MAP.items()}

        with state_lock:
            global latest_frame_data
            latest_frame_data = {
                "frame_id":         frame_counter,
                "grid_dimensions":  {"layers": GRID_LAYERS, "rows": GRID_ROWS, "cols": GRID_COLS},
                "total_occupancy":  int(np.sum(grid_counts_3d)),
                "occupancy_matrix": matrix_payload,
                "people":           people_out,
                "doors":            door_states,
                "windows":          window_states,
            }

        draw_perspective_grid_and_counts(frame, grid_counts_3d, room_corners, inv_matrix,
                                          cell_w, cell_h, GRID_COLS, GRID_ROWS)

        # y_off = 30
        # for lbl, col in ACTIVITY_COLORS.items():
        #     cv2.rectangle(frame, (10, y_off-12), (25, y_off+2), col, -1)
        #     cv2.putText(frame, lbl, (32, y_off), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 2)
        #     y_off += 20
        # ── Legend (bottom-left, compact) ────────────────────────────────
        y_off = frame.shape[0] - (len(ACTIVITY_COLORS) * 18) - 10
        for lbl, col in ACTIVITY_COLORS.items():
            cv2.rectangle(frame, (10, y_off-10), (20, y_off), col, -1)
            cv2.rectangle(frame, (10, y_off-10), (20, y_off), (0,0,0), 1)
            cv2.putText(frame, lbl, (24, y_off),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, (230,230,230), 1)
            y_off += 18
        
        cv2.imshow("Spatial Occupancy Mapper", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            print("Stopped by user.")
            break
        elif key == ord('d'):
            show_debug = not show_debug
            print(f"Debug HUD: {'ON' if show_debug else 'OFF'}")

    stop_event.set()
    # cap.release()
    cam.stop()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()