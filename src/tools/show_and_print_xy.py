import cv2

SCALE = 0.2  # 显示为原图的 40%

def show_and_print_xy(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN:
        # 显示窗口坐标 → 原图坐标
        orig_x = int(x / SCALE)
        orig_y = int(y / SCALE)
        print(f"window: ({x}, {y}) -> original: ({orig_x}, {orig_y})")

img = cv2.imread("E:/develop/code/anomalib/datasets/a_dataset/good/IMG_8027.jpg")

h, w = img.shape[:2]
img_small = cv2.resize(img, (int(w * SCALE), int(h * SCALE)))

cv2.imshow("img", img_small)
cv2.setMouseCallback("img", show_and_print_xy)
cv2.waitKey(0)
cv2.destroyAllWindows()
