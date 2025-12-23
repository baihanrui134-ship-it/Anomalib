import cv2
import numpy as np

def create_polygon_mask(image_shape, polygon):
    h, w = image_shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(mask, [polygon], 255)
    return mask

def apply_polygon_roi(image):
    ROI_POLYGON = np.array([
        [470, 675],
        [1130, 570],
        [1715, 720],
        [2415, 725],
        [2765, 1050],
        [2750, 1750],
        [2765, 2830],
        [1810, 3355],
        [680, 3715],
        [460, 3390],
    ], dtype=np.int32)

    mask = create_polygon_mask(image.shape, ROI_POLYGON)
    return image * (mask[..., None] > 0)

img = cv2.imread("E:/develop/code/anomalib/datasets/a_dataset/good/IMG_8027.jpg")
roi_img = apply_polygon_roi(img)
cv2.imwrite("roi_check.png", roi_img)
