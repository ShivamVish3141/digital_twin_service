"""
Configuration file for ESP32 RTSP + YOLO
"""

# ==========================
# RTSP STREAM
# ==========================

RTSP_URL = "rtsp://192.168.137.222:554/"

# ==========================
# YOLO
# ==========================

# YOLO model
MODEL = "yolo11n.pt"
# MODEL = "yolov8n.pt"

# CPU for now
DEVICE = "cpu"

# Later, change to:
# DEVICE = 0

# Half precision (only for GPU)
HALF = False

# Confidence threshold
CONFIDENCE = 0.40

# Input image size
IMG_SIZE = 320

# ==========================
# Display
# ==========================

WINDOW_NAME = "ESP32 RTSP YOLO"

SHOW_FPS = True
SHOW_INFERENCE_TIME = True

# ==========================
# Capture
# ==========================

QUEUE_SIZE = 1

RECONNECT_DELAY = 2

# ==========================
# Misc
# ==========================

PRINT_STATISTICS = True