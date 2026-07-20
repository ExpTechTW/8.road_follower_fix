import cv2
import numpy as np

# ---- HSV 顏色範圍 ----
LOW_YELLOW = np.array([26, 77, 100])
HIGH_YELLOW = np.array([34, 255, 255])

LOW_WHITE = np.array([0, 0, 221])
HIGH_WHITE = np.array([180, 15, 255])

# ---- 影像尺寸 ----
FRAME_W = 320
FRAME_H = 240

# 只看畫面下半部的梯形道路區域
INTEREST_VERTICES = [np.array([
    [0, 240], [0, 200], [80, 120], [240, 120], [320, 200], [320, 240]
])]


def region_of_interest(img, vertices=INTEREST_VERTICES):
    mask = np.zeros_like(img)
    cv2.fillPoly(mask, vertices, (255, 255, 255))
    return cv2.bitwise_and(img, mask)


def get_masks(frame):
    """回傳 (white_mask, yellow_mask)，只在道路 ROI 內。"""
    cropped = region_of_interest(frame)
    hsv = cv2.cvtColor(cropped, cv2.COLOR_BGR2HSV)
    white_mask = cv2.inRange(hsv, LOW_WHITE, HIGH_WHITE)
    yellow_mask = cv2.inRange(hsv, LOW_YELLOW, HIGH_YELLOW)
    return white_mask, yellow_mask


def mask_centroid(mask):
    """回傳遮罩的重心 (cx, cy) 與像素量 area；沒偵測到回傳 None。"""
    M = cv2.moments(mask, binaryImage=True)
    if M["m00"] == 0:
        return None
    cx = int(M["m10"] / M["m00"])
    cy = int(M["m01"] / M["m00"])
    area = M["m00"] / 255.0  # 大約等於白/黃像素數
    return cx, cy, area
