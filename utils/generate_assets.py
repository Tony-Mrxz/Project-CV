"""
Asset Generation Script for Campus Vision AI
Generates realistic CCTV frame previews, detection crops, and campus floorplan blueprints.
"""
import os
import math
import numpy as np
from PIL import Image, ImageDraw, ImageFont

def ensure_dirs():
    os.makedirs("assets/images", exist_ok=True)

def create_cctv_frame(filename, camera_id="CAM_01_DOME_70DEG", timestamp_str="2026-11-29 13:14:22"):
    width, height = 960, 540
    # Create dark surveillance backdrop with subtle hallway perspective lines
    img = Image.new("RGB", (width, height), (15, 18, 24))
    draw = ImageDraw.Draw(img)

    # Draw perspective vanishing lines for surveillance corridor
    vanishing_point = (width // 2, int(height * 0.38))
    # Ceiling & wall lines
    draw.line([0, 0, vanishing_point[0], vanishing_point[1]], fill=(35, 42, 55), width=2)
    draw.line([width, 0, vanishing_point[0], vanishing_point[1]], fill=(35, 42, 55), width=2)
    draw.line([0, height, vanishing_point[0], vanishing_point[1]], fill=(40, 50, 68), width=2)
    draw.line([width, height, vanishing_point[0], vanishing_point[1]], fill=(40, 50, 68), width=2)

    # Floor tiles perspective grid
    for y_frac in [0.5, 0.62, 0.75, 0.88]:
        y = int(height * y_frac)
        draw.line([0, y, width, y], fill=(26, 32, 44), width=1)
    for x_frac in [0.2, 0.35, 0.65, 0.8]:
        x = int(width * x_frac)
        draw.line([vanishing_point[0], vanishing_point[1], x, height], fill=(26, 32, 44), width=1)

    # Draw doorway / intersection markers in the background
    draw.rectangle([vanishing_point[0] - 60, vanishing_point[1] - 40, vanishing_point[0] + 60, vanishing_point[1] + 80],
                   outline=(50, 65, 85), width=2, fill=(18, 22, 30))

    # Add simulated detected people with bounding boxes and ground contact points
    detections = [
        {"bbox": [420, 220, 485, 360], "conf": 0.94, "label": "PERSON", "occl": "None", "foot": (452, 360), "color": (0, 230, 118)},
        {"bbox": [470, 240, 525, 370], "conf": 0.88, "label": "PERSON", "occl": "Medium", "foot": (497, 370), "color": (255, 145, 0)},
        {"bbox": [330, 260, 400, 410], "conf": 0.92, "label": "PERSON", "occl": "None", "foot": (365, 410), "color": (0, 229, 255)},
        {"bbox": [550, 280, 630, 435], "conf": 0.86, "label": "PERSON", "occl": "Low", "foot": (590, 435), "color": (0, 230, 118)},
        {"bbox": [210, 310, 295, 480], "conf": 0.96, "label": "PERSON", "occl": "None", "foot": (252, 480), "color": (0, 229, 255)},
    ]

    for det in detections:
        b = det["bbox"]
        c = det["color"]
        # Draw silhouette figure
        cx = (b[0] + b[2]) // 2
        cy_head = b[1] + int((b[3] - b[1]) * 0.18)
        r_head = int((b[2] - b[0]) * 0.22)
        draw.ellipse([cx - r_head, cy_head - r_head, cx + r_head, cy_head + r_head], fill=(55, 70, 90))
        # Torso
        draw.polygon([(cx - r_head * 1.3, cy_head + r_head), (cx + r_head * 1.3, cy_head + r_head),
                      (b[2] - 4, b[3] - 10), (b[0] + 4, b[3] - 10)], fill=(45, 58, 75))

        # Bounding box
        draw.rectangle(b, outline=c, width=2)
        # Corner brackets accent
        corner_len = 10
        draw.line([b[0], b[1], b[0] + corner_len, b[1]], fill=(255, 255, 255), width=2)
        draw.line([b[0], b[1], b[0], b[1] + corner_len], fill=(255, 255, 255), width=2)
        draw.line([b[2], b[1], b[2] - corner_len, b[1]], fill=(255, 255, 255), width=2)
        draw.line([b[2], b[1], b[2], b[1] + corner_len], fill=(255, 255, 255), width=2)

        # Label tag
        tag_text = f"{det['label']} {det['conf']:.2f}"
        draw.rectangle([b[0], b[1] - 18, b[0] + 90, b[1]], fill=c)
        draw.text((b[0] + 4, b[1] - 16), tag_text, fill=(0, 0, 0))

        # Occlusion badge if applicable
        if det["occl"] != "None":
            draw.rectangle([b[0], b[3], b[0] + 75, b[3] + 16], fill=(255, 82, 82))
            draw.text((b[0] + 4, b[3] + 2), f"OCCL: {det['occl'][:3]}", fill=(255, 255, 255))

        # Ground contact point (footfall coordinate projection)
        fx, fy = det["foot"]
        draw.ellipse([fx - 5, fy - 3, fx + 5, fy + 3], fill=(0, 229, 255), outline=(255, 255, 255))
        draw.line([cx, b[3] - 10, fx, fy], fill=(0, 229, 255), width=1)

    # CCTV OSD Overlays (Top Banner)
    draw.rectangle([0, 0, width, 32], fill=(10, 12, 16, 200))
    rec_indicator = "● REC"
    draw.text((15, 8), rec_indicator, fill=(255, 23, 68))
    draw.text((80, 8), f"ID: {camera_id}", fill=(0, 229, 255))
    draw.text((320, 8), f"UTC: {timestamp_str}", fill=(220, 225, 235))
    draw.text((640, 8), "AI-SURV: YOLOv8-X + DeepSORT", fill=(0, 230, 118))
    draw.text((860, 8), "FPS: 29.9", fill=(180, 190, 205))

    # Bottom status bar
    draw.rectangle([0, height - 24, width, height], fill=(10, 12, 16))
    draw.text((15, height - 18), "GROUND PLANE CALIBRATION: ACTIVE [HOMOGRAPHY MATRIX H_3x3]", fill=(120, 140, 165))
    draw.text((width - 240, height - 18), f"TOTAL TARGETS: {len(detections)}", fill=(0, 230, 118))

    img.save(filename, quality=90)
    print(f"Created CCTV frame: {filename}")

def create_detection_crop(filename, person_id, conf, zone, occl="None"):
    width, height = 220, 280
    img = Image.new("RGB", (width, height), (18, 22, 30))
    draw = ImageDraw.Draw(img)

    # Subtle background texture
    for y in range(0, height, 15):
        draw.line([0, y, width, y], fill=(24, 29, 40), width=1)

    # Figure silhouette
    cx = width // 2
    r_head = 26
    cy_head = 65
    color_accent = (0, 230, 118) if occl == "None" else (255, 145, 0)

    # Head
    draw.ellipse([cx - r_head, cy_head - r_head, cx + r_head, cy_head + r_head], fill=(65, 80, 105))
    # Body
    draw.polygon([(cx - 36, cy_head + 26), (cx + 36, cy_head + 26),
                  (cx + 48, height - 40), (cx - 48, height - 40)], fill=(50, 65, 88))

    # Bounding box border
    draw.rectangle([10, 10, width - 10, height - 10], outline=color_accent, width=2)

    # Header badge
    draw.rectangle([10, 10, width - 10, 36], fill=(28, 35, 48))
    draw.text((18, 16), f"TARGET #{person_id:04d} | {conf:.2f}", fill=color_accent)

    # Info footer
    draw.rectangle([10, height - 55, width - 10, height - 10], fill=(14, 17, 24))
    draw.text((18, height - 50), f"ZONE: {zone}", fill=(200, 215, 230))
    occl_color = (0, 230, 118) if occl == "None" else (255, 82, 82)
    draw.text((18, height - 32), f"OCCLUSION: {occl.upper()}", fill=occl_color)

    img.save(filename, quality=90)
    print(f"Created detection crop: {filename}")

def create_floorplan_blueprint(filename):
    width, height = 800, 800
    img = Image.new("RGB", (width, height), (13, 17, 23))
    draw = ImageDraw.Draw(img)

    # Draw grid
    for x in range(0, width, 40):
        draw.line([x, 0, x, height], fill=(22, 27, 34), width=1)
    for y in range(0, height, 40):
        draw.line([0, y, width, y], fill=(22, 27, 34), width=1)

    # Floorplan zones definitions
    # Intersection_A: Center (300, 300) to (500, 500)
    # Corridor_North: (300, 60) to (500, 300)
    # Dining_Hall: (500, 380) to (750, 720)
    zones = [
        {"name": "Intersection_A", "rect": [300, 300, 500, 500], "fill": (25, 36, 50), "outline": (0, 229, 255), "label_pos": (330, 390)},
        {"name": "Corridor_North", "rect": [300, 60, 500, 300], "fill": (20, 30, 45), "outline": (0, 230, 118), "label_pos": (330, 170)},
        {"name": "Dining_Hall", "rect": [500, 380, 750, 720], "fill": (30, 25, 45), "outline": (255, 145, 0), "label_pos": (550, 540)},
        {"name": "West_Wing_Entry", "rect": [60, 350, 300, 450], "fill": (18, 24, 34), "outline": (80, 100, 130), "label_pos": (120, 390)},
        {"name": "South_Exit", "rect": [300, 500, 500, 740], "fill": (18, 24, 34), "outline": (80, 100, 130), "label_pos": (340, 610)}
    ]

    for z in zones:
        draw.rectangle(z["rect"], fill=z["fill"], outline=z["outline"], width=2)
        draw.text(z["label_pos"], z["name"], fill=z["outline"])

    # Architectural walls
    draw.rectangle([50, 50, 760, 750], outline=(100, 120, 150), width=3)

    # Title
    draw.text((60, 65), "CAMPUS LEVEL 1 FLOORPLAN - SPATIAL COORDINATE SPACE (0-100)", fill=(160, 180, 205))

    img.save(filename, quality=90)
    print(f"Created floorplan blueprint: {filename}")

if __name__ == "__main__":
    ensure_dirs()
    create_cctv_frame("assets/images/cam_01_frame.jpg", "CAM_01_DOME_70DEG", "2026-11-29 13:14:22")
    create_cctv_frame("assets/images/cam_02_frame.jpg", "CAM_02_WALL_20DEG", "2026-11-29 13:14:25")

    create_detection_crop("assets/images/crop_person_1.jpg", 101, 0.94, "Intersection_A", "None")
    create_detection_crop("assets/images/crop_person_2.jpg", 102, 0.88, "Intersection_A", "Medium")
    create_detection_crop("assets/images/crop_person_3.jpg", 103, 0.92, "Corridor_North", "None")
    create_detection_crop("assets/images/crop_person_4.jpg", 104, 0.86, "Dining_Hall", "Low")
    create_detection_crop("assets/images/crop_person_5.jpg", 105, 0.96, "Intersection_A", "None")
    create_detection_crop("assets/images/crop_person_6.jpg", 106, 0.79, "Dining_Hall", "High")

    create_floorplan_blueprint("assets/images/floorplan_blueprint.png")
    print("All mock visual assets created successfully!")
