import os
import numpy as np
import cv2

# Create output folder for test inputs
OUTPUT_DIR = "./inputs/images"
os.makedirs(OUTPUT_DIR, exist_ok=True)

IMG_SIZE = (512, 512)

def save_img(filename, img):
    filepath = os.path.join(OUTPUT_DIR, filename)
    cv2.imwrite(filepath, img)
    print(f"Saved: {filepath}")

# =====================================================================
# PART A: ACHROMATIC (luminance) stimuli  --  test the DoG / center-surround
# =====================================================================

# Helper: Add single or multiple dots (grayscale)
def add_dots(img, mode="single", color=255):
    h, w = img.shape
    if mode == "single":
        cv2.circle(img, (w // 2, h // 2), 10, color, -1)
    elif mode == "multiple":
        cv2.circle(img, (w // 4, h // 4), 5, color, -1)
        cv2.circle(img, (3 * w // 4, h // 4), 15, color, -1)
        cv2.circle(img, (w // 2, 3 * h // 4), 25, color, -1)
    return img

# Helper: Draw random geometric shapes (grayscale)
def draw_shapes(img, color=255):
    h, w = img.shape
    pts = np.array([[100, 150], [50, 250], [150, 250]], np.int32)
    cv2.fillPoly(img, [pts], color)
    cv2.rectangle(img, (300, 100), (420, 220), color, -1)
    cv2.circle(img, (200, 380), 60, color, -1)
    return img

print("--- Generating ACHROMATIC test patterns ---")

# 1. Black background with white dots
img_bg_black = np.zeros(IMG_SIZE, dtype=np.uint8)
save_img("01_black_bg_single_dot.png", add_dots(img_bg_black.copy(), "single", 255))
save_img("01_black_bg_multi_dots.png", add_dots(img_bg_black.copy(), "multiple", 255))

# 2. White background with black dots
img_bg_white = np.ones(IMG_SIZE, dtype=np.uint8) * 255
save_img("02_white_bg_single_dot.png", add_dots(img_bg_white.copy(), "single", 0))
save_img("02_white_bg_multi_dots.png", add_dots(img_bg_white.copy(), "multiple", 0))

# 3. Half black / Half white (Step Edge) -> tests lateral inhibition (Mach bands)
step_edge = np.zeros(IMG_SIZE, dtype=np.uint8)
step_edge[:, IMG_SIZE[1] // 2:] = 255
save_img("03_step_edge_simple.png", step_edge.copy())
save_img("03_step_edge_single_dot.png", add_dots(step_edge.copy(), "single", 128))
save_img("03_step_edge_multi_dots.png", add_dots(step_edge.copy(), "multiple", 128))

# 4. Sinusoidal Spatial Gratings -> tests spatial frequency response
x = np.linspace(0, 10 * np.pi, IMG_SIZE[1])
sin_pattern = np.tile((np.sin(x) * 127.5 + 127.5).astype(np.uint8), (IMG_SIZE[0], 1))
save_img("04_sin_gratings_simple.png", sin_pattern.copy())
save_img("04_sin_gratings_single_dot.png", add_dots(sin_pattern.copy(), "single", 255))
save_img("04_sin_gratings_multi_dots.png", add_dots(sin_pattern.copy(), "multiple", 255))

# 5. Geometric Shapes
shapes_bg_black = np.zeros(IMG_SIZE, dtype=np.uint8)
shapes_base = draw_shapes(shapes_bg_black, 255)
save_img("05_shapes_simple.png", shapes_base.copy())
save_img("05_shapes_single_dot.png", add_dots(shapes_base.copy(), "single", 128))
save_img("05_shapes_multi_dots.png", add_dots(shapes_base.copy(), "multiple", 128))

# =====================================================================
# PART B: CHROMATIC (color) stimuli  --  test the opponent channels
# NOTE: images are saved as BGR (OpenCV order).
# =====================================================================
# Design principle: for each colour stimulus we KNOW the expected response.
#   - A colour spot on a same-brightness (isoluminant) background makes the
#     ACHROMATIC channel stay quiet while the OPPONENT channel lights up.
#   - Colour step edges produce colour lateral inhibition (colour Mach bands).

def bgr_canvas(b, g, r):
    """Solid colour canvas in BGR."""
    img = np.zeros((IMG_SIZE[0], IMG_SIZE[1], 3), dtype=np.uint8)
    img[:] = (b, g, r)
    return img

print("--- Generating CHROMATIC test patterns ---")

# 6. Red spot on green background (classic red-green opponency)
img = bgr_canvas(0, 180, 0)                       # green bg
cv2.circle(img, (256, 256), 60, (0, 0, 200), -1)  # red spot (BGR)
save_img("06_red_spot_on_green.png", img)

# 7. TRUE isoluminant red-on-grey: the grey background is chosen so its luminance
#    (L+M in the model's colour space) matches the red disc's luminance. The red
#    should therefore be almost INVISIBLE in the achromatic channel but clearly
#    visible in the red-green channel -- the cleanest test that the luminance and
#    colour pathways are separated. Grey=114 matches red BGR=(40,40,210): the two
#    differ in L+M by <0.002 (see code_01 derivation).
img = bgr_canvas(114, 114, 114)                    # luminance-matched grey bg
cv2.circle(img, (256, 256), 70, (40, 40, 210), -1) # isoluminant red disc
save_img("07_isolum_red_on_grey.png", img)

# 8. Red / green vertical step edge (colour Mach bands in R-G channel)
img = np.zeros((IMG_SIZE[0], IMG_SIZE[1], 3), dtype=np.uint8)
img[:, :IMG_SIZE[1] // 2] = (0, 180, 0)            # left green
img[:, IMG_SIZE[1] // 2:] = (0, 0, 180)            # right red
save_img("08_red_green_edge.png", img)

# 9. Blue / yellow vertical step edge (tests blue-yellow opponent channel)
img = np.zeros((IMG_SIZE[0], IMG_SIZE[1], 3), dtype=np.uint8)
img[:, :IMG_SIZE[1] // 2] = (180, 0, 0)            # left blue (BGR)
img[:, IMG_SIZE[1] // 2:] = (0, 180, 180)          # right yellow
save_img("09_blue_yellow_edge.png", img)

# 10. Multi-colour dots on grey (mixed opponent response)
img = bgr_canvas(100, 100, 100)
cv2.circle(img, (128, 128), 40, (0, 0, 200), -1)   # red
cv2.circle(img, (384, 128), 40, (0, 200, 0), -1)   # green
cv2.circle(img, (256, 384), 40, (200, 0, 0), -1)   # blue
save_img("10_color_dots_on_grey.png", img)

print("All test input images generated successfully!")