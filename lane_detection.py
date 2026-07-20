import cv2
import numpy as np
import time
from OminiBot_HV import ominibothv

def region_of_interest(img, vertices):
    mask = np.zeros_like(img)
    cv2.fillPoly(mask, vertices, (255, 255, 255))
    return cv2.bitwise_and(img, mask)

# hsv color
low_yellow = np.array([26, 77, 100])
high_yellow = np.array([34, 255, 255])
low_white = np.array([0, 0, 221])
high_white = np.array([180, 15, 255])

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc('M', 'J', 'P', 'G'))
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 320)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 240)

robot_control = ominibothv('/dev/ominibot', 115200)
time.sleep(3)

CENTER_X = 160
BASE_SPEED = 0.15
TURN_GAIN = BASE_SPEED / 80.0
SMOOTH = 0.5
HALF_LANE = 70            # px offset when following a single wall
MARGIN = 20               # dead zone around center for left/right classing
Y0, Y1 = 145, 205         # lookahead scan band
CORR_MAX = 0.16
MAX_STEP = 35             # max target move per frame (anti-runaway / anti-jump)
LOST_STOP = 40
MIN_AREA = 25             # ignore tiny noise blobs

interest_vertices = [np.array([
    [0, 240], [0, 200], [80, 120], [240, 120], [320, 200], [320, 240]
])]

def blob_centroids(band):
    num, _, stats, cents = cv2.connectedComponentsWithStats(band, connectivity=8)
    return [cents[i][0] for i in range(1, num) if stats[i, cv2.CC_STAT_AREA] >= MIN_AREA]

show_ok = True
prev_correction = 0.0
prev_target = CENTER_X
lost = 0

try:
    while True:
        ret, frame = cap.read()
        if not ret or frame is None:
            robot_control.motor_speed(0.0, 0.0, 0.0, 0.0)
            continue

        cropped = region_of_interest(frame.copy(), interest_vertices)
        hsv = cv2.cvtColor(cropped, cv2.COLOR_BGR2HSV)
        yellow_mask = cv2.inRange(hsv, low_yellow, high_yellow)
        white_mask = cv2.inRange(hsv, low_white, high_white)

        # ---- yellow walls: classify blobs by side, take the inner one each side
        yblobs = blob_centroids(yellow_mask[Y0:Y1, :])
        left_side = [x for x in yblobs if x < CENTER_X - MARGIN]
        right_side = [x for x in yblobs if x > CENTER_X + MARGIN]
        left_wall = max(left_side) if left_side else None       # rightmost left blob
        right_wall = min(right_side) if right_side else None     # leftmost right blob

        # ---- white center line: the white blob nearest to image center
        wblobs = blob_centroids(white_mask[Y0:Y1, :])
        white_x = min(wblobs, key=lambda x: abs(x - CENTER_X)) if wblobs else None

        # ---- choose target ----
        if left_wall is not None and right_wall is not None:
            target_x = int((left_wall + right_wall) / 2)
            src = "walls"
        elif white_x is not None:
            target_x = int(white_x)
            src = "white"
        elif left_wall is not None:
            target_x = int(left_wall + HALF_LANE)
            src = "Lwall"
        elif right_wall is not None:
            target_x = int(right_wall - HALF_LANE)
            src = "Rwall"
        else:
            target_x = prev_target
            src = "hold"

        have_signal = (left_wall is not None) or (right_wall is not None) or (white_x is not None)
        lost = 0 if have_signal else lost + 1

        # rate limit: target can only move so far per frame
        target_x = max(prev_target - MAX_STEP, min(prev_target + MAX_STEP, target_x))
        target_x = max(0, min(319, target_x))
        prev_target = target_x
        target_y = (Y0 + Y1) // 2

        # ---- steering ----
        error = target_x - CENTER_X
        correction = error * TURN_GAIN
        correction = SMOOTH * correction + (1 - SMOOTH) * prev_correction
        correction = max(min(correction, CORR_MAX), -CORR_MAX)
        prev_correction = correction

        forward = max(0.07, BASE_SPEED - 0.6 * abs(correction))
        if lost > LOST_STOP:
            forward = 0.0
            correction = 0.0
            src = "STOP"

        robot_speed_l = max(min(forward + correction, 0.30), -0.12)
        robot_speed_r = max(min(forward - correction, 0.30), -0.12)

        print("{:>5} L:{} R:{} w:{} tgt:{:>3} corr:{:+.3f} l:{:.2f} r:{:.2f}".format(
            src, None if left_wall is None else int(left_wall),
            None if right_wall is None else int(right_wall),
            white_x if white_x is None else int(white_x),
            target_x, correction, robot_speed_l, robot_speed_r))

        robot_control.motor_speed(robot_speed_l * -1, robot_speed_r, 0.0, 0.0)

        # ---- visualization ----
        cv2.rectangle(frame, (0, Y0), (319, Y1), (80, 80, 80), 1)
        if left_wall is not None:
            cv2.circle(frame, (int(left_wall), target_y), 6, (255, 0, 0), -1)
        if right_wall is not None:
            cv2.circle(frame, (int(right_wall), target_y), 6, (255, 0, 0), -1)
        if white_x is not None:
            cv2.circle(frame, (int(white_x), target_y), 6, (0, 255, 0), -1)
        cv2.line(frame, (CENTER_X, 0), (CENTER_X, 240), (0, 0, 255), 1)
        cv2.arrowedLine(frame, (CENTER_X, 240), (target_x, target_y), (0, 255, 255), 3, tipLength=0.3)
        cv2.circle(frame, (target_x, target_y), 6, (255, 0, 255), -1)
        cv2.imwrite('debug_live.jpg', frame)
        if show_ok:
            try:
                cv2.imshow('frame', frame)
                if (cv2.waitKey(1) & 0xFF) == ord('q'):
                    break
            except cv2.error:
                show_ok = False

except KeyboardInterrupt:
    pass
finally:
    robot_control.motor_speed(0.0, 0.0, 0.0, 0.0)
    cap.release()
    cv2.destroyAllWindows()
