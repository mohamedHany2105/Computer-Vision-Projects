"""
Generate lightweight synthetic test inputs for verifying all projects
in the CSE381/CSE5635 Computer Vision Portfolio repository.
"""

import os
import cv2
import numpy as np

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sample_inputs")
os.makedirs(OUT_DIR, exist_ok=True)
rng = np.random.default_rng(42)


def make_lane_road():
    img = np.full((360, 640, 3), (70, 70, 75), dtype=np.uint8)
    # Sky
    img[:170, :] = (195, 160, 120)
    # Road trapezoid
    road = np.array([[0, 360], [230, 175], [410, 175], [640, 360]], np.int32)
    cv2.fillPoly(img, [road], (55, 55, 58))
    # Lane markings
    cv2.line(img, (110, 355), (275, 185), (255, 255, 255), 7)
    cv2.line(img, (530, 355), (365, 185), (255, 255, 255), 7)
    for y in range(200, 360, 45):
        cv2.line(img, (320, y), (320, min(y + 22, 359)), (0, 220, 255), 4)
    cv2.imwrite(os.path.join(OUT_DIR, "02_lane_road.png"), img)


def make_document_scanner_sample():
    img = np.full((520, 720, 3), (74, 82, 95), dtype=np.uint8)
    document = np.array([[145, 72], [570, 130], [525, 470], [105, 410]], np.int32)
    cv2.fillPoly(img, [document], (248, 248, 244))
    cv2.polylines(img, [document], True, (20, 20, 20), 3)
    cv2.putText(img, "CSE381 PORTFOLIO", (180, 155), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (30, 30, 30), 2)
    cv2.line(img, (185, 190), (500, 220), (90, 90, 90), 2)
    cv2.line(img, (180, 225), (485, 255), (90, 90, 90), 2)
    cv2.line(img, (175, 260), (475, 290), (90, 90, 90), 2)
    for y in range(300, 390, 30):
        cv2.line(img, (170, y), (455, y + 18), (110, 110, 110), 2)
    cv2.imwrite(os.path.join(OUT_DIR, "01_document_id_scan.png"), img)


def make_panorama_pair():
    canvas = np.full((320, 720, 3), (220, 200, 175), dtype=np.uint8)
    # Horizon / desert ground
    canvas[200:, :] = (165, 185, 210)
    # Geometric landmark shapes for rich SIFT/ORB keypoints
    pts1 = np.array([[120, 220], [220, 90], [320, 220]], np.int32)
    pts2 = np.array([[280, 230], [410, 75], [540, 230]], np.int32)
    cv2.fillPoly(canvas, [pts1], (110, 145, 185))
    cv2.fillPoly(canvas, [pts2], (100, 135, 175))
    for i in range(0, 720, 40):
        cv2.circle(canvas, (i, 195 + (i % 3) * 6), 5, (70, 70, 90), -1)
    cv2.putText(canvas, "MSA CAMPUS", (235, 55), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (40, 40, 120), 2)
    left = canvas[:, :460]
    right = canvas[:, 260:]
    cv2.imwrite(os.path.join(OUT_DIR, "03_panorama_left.png"), left)
    cv2.imwrite(os.path.join(OUT_DIR, "03_panorama_right.png"), right)


def make_egyptian_coins():
    img = np.full((400, 600, 3), (242, 240, 236), dtype=np.uint8)
    coins = [(140, 160, 48, (170, 185, 200)), (290, 150, 42, (120, 175, 210)),
             (440, 175, 36, (185, 190, 195)), (215, 285, 48, (170, 185, 200)),
             (375, 285, 32, (130, 180, 215))]
    for x, y, r, color in coins:
        cv2.circle(img, (x, y), r, color, -1)
        cv2.circle(img, (x, y), r, (80, 80, 80), 2)
        cv2.circle(img, (x, y), int(r * 0.72), (100, 100, 100), 1)
    cv2.imwrite(os.path.join(OUT_DIR, "04_egyptian_coins.png"), img)


def make_bubble_sheet():
    img = np.full((520, 400, 3), 255, dtype=np.uint8)
    # 4 corner alignment squares
    for (x, y) in [(18, 18), (362, 18), (18, 482), (362, 482)]:
        cv2.rectangle(img, (x, y), (x + 20, y + 20), (0, 0, 0), -1)
    cv2.putText(img, "CSE381 QUIZ", (130, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 0), 2)
    answers = [1, 3, 0, 2, 1]
    for q, ans in enumerate(answers):
        y = 120 + q * 65
        cv2.putText(img, f"Q{q+1}", (55, y + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1)
        for opt in range(4):
            x = 120 + opt * 60
            cv2.circle(img, (x, y), 14, (0, 0, 0), 2)
            if opt == ans:
                cv2.circle(img, (x, y), 10, (25, 25, 25), -1)
    cv2.imwrite(os.path.join(OUT_DIR, "05_bubble_sheet.png"), img)


def make_parking_lot():
    img = np.full((360, 640, 3), (85, 85, 85), dtype=np.uint8)
    for i in range(6):
        x0 = 40 + i * 95
        cv2.rectangle(img, (x0, 90), (x0 + 82, 260), (235, 235, 235), 2)
        if i in (0, 2, 4):  # occupied bays
            cv2.rectangle(img, (x0 + 12, 115), (x0 + 70, 235), (45, 75, 165), -1)
    cv2.imwrite(os.path.join(OUT_DIR, "07_parking_lot.png"), img)


def make_produce_and_ref():
    img = np.full((400, 600, 3), (240, 240, 240), dtype=np.uint8)
    # Reference card (85.6mm x 54mm ratio)
    cv2.rectangle(img, (50, 120), (210, 221), (200, 140, 50), -1)
    cv2.putText(img, "REF CARD", (72, 176), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
    # Synthetic tomatoes / produce
    cv2.circle(img, (350, 190), 52, (40, 40, 200), -1)
    cv2.circle(img, (480, 220), 42, (50, 90, 210), -1)
    cv2.imwrite(os.path.join(OUT_DIR, "08_produce_and_ref.png"), img)


def make_pilgrim_id_card():
    img = np.full((360, 580, 3), (230, 230, 230), dtype=np.uint8)
    # Skewed ID card quad
    pts = np.array([[75, 70], [490, 45], [520, 295], [55, 315]], np.int32)
    cv2.fillPoly(img, [pts], (245, 248, 252))
    cv2.polylines(img, [pts], True, (60, 60, 60), 3)
    cv2.putText(img, "PILGRIM ID: 2026-0419", (110, 165), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (20, 20, 20), 2)
    cv2.putText(img, "GATE: A-12  MSA DEMO", (110, 225), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (40, 40, 40), 2)
    cv2.imwrite(os.path.join(OUT_DIR, "09_pilgrim_id_card.png"), img)


def make_tier3_samples():
    # 13: Leaf sample
    leaf = np.full((224, 224, 3), (235, 235, 235), dtype=np.uint8)
    cv2.ellipse(leaf, (112, 112), (55, 85), 25, 0, 360, (45, 145, 55), -1)
    cv2.circle(leaf, (125, 95), 10, (35, 75, 130), -1)
    cv2.imwrite(os.path.join(OUT_DIR, "13_crop_leaf_sample.png"), leaf)

    # 14: Character sample (grayscale)
    ch = np.full((64, 64), 255, dtype=np.uint8)
    cv2.line(ch, (32, 12), (32, 50), 0, 4)
    cv2.circle(ch, (32, 52), 4, 0, -1)
    cv2.imwrite(os.path.join(OUT_DIR, "14_arabic_char_sample.png"), ch)

    # 15: Face frame sample
    face = np.full((224, 224, 3), (210, 210, 215), dtype=np.uint8)
    cv2.ellipse(face, (112, 112), (55, 72), 0, 0, 360, (180, 198, 228), -1)
    cv2.circle(face, (92, 96), 6, (40, 40, 40), -1)
    cv2.circle(face, (132, 96), 6, (40, 40, 40), -1)
    cv2.ellipse(face, (112, 136), (20, 8), 0, 0, 180, (60, 60, 140), 2)
    cv2.imwrite(os.path.join(OUT_DIR, "15_face_frame_sample.png"), face)

    # 16: Cairo junction frame
    junc = np.full((360, 640, 3), (78, 78, 82), dtype=np.uint8)
    cv2.line(junc, (0, 240), (640, 240), (0, 220, 255), 3)
    cv2.rectangle(junc, (160, 170), (240, 220), (190, 90, 60), -1)
    cv2.rectangle(junc, (380, 130), (490, 210), (70, 130, 200), -1)
    cv2.imwrite(os.path.join(OUT_DIR, "16_cairo_junction.png"), junc)

    # 18: Medical X-ray synthetic sample
    xray = np.full((224, 224), 30, dtype=np.uint8)
    cv2.ellipse(xray, (82, 115), (32, 65), 0, 0, 360, 155, -1)
    cv2.ellipse(xray, (142, 115), (32, 65), 0, 0, 360, 155, -1)
    cv2.GaussianBlur(xray, (15, 15), 5, dst=xray)
    cv2.imwrite(os.path.join(OUT_DIR, "18_medical_xray_sample.png"), xray)


if __name__ == "__main__":
    make_document_scanner_sample()
    make_lane_road()
    make_panorama_pair()
    make_egyptian_coins()
    make_bubble_sheet()
    make_parking_lot()
    make_produce_and_ref()
    make_pilgrim_id_card()
    make_tier3_samples()
    print(f"Generated {len(os.listdir(OUT_DIR))} sample input images in {OUT_DIR}")
