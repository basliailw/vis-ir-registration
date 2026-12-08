import cv2
import numpy as np

def resize_image(image, target_width, target_height):
    
    height, width = image.shape

    # determine uniform scaling factor 
    scale = min(target_width / width, target_height / height)

    resized_width = max(1, round(width * scale))
    resized_height = max(1, round(height * scale))

    # select interpolation method
    if scale < 1:
        interpolation = cv2.INTER_AREA
    else:
        interpolation = cv2.INTER_LINEAR
    
    resized = cv2.resize(image, (resized_width, resized_height), interpolation=interpolation)

    return resized, scale

def pad_image(image, target_width, target_height):

    height, width = image.shape

    # calculate padding on each side
    left = (target_width - width) // 2
    top = (target_height - height) // 2

    right = target_width - width - left
    bottom = target_height - height - top

    padded = cv2.copyMakeBorder(image, top, bottom, left, right, cv2.BORDER_CONSTANT, value=0)

    return padded, left, top

def compute_gradient_magnitude(image):

    image = image.astype(np.float32)

    gx = cv2.Sobel(image, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(image, cv2.CV_32F, 0, 1, ksize=3)

    magnitude = cv2.magnitude(gx, gy)

    return magnitude