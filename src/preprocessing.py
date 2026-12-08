import cv2
import numpy as np

# step 1: resize the phase correlation's requirements that each image must have the 
# same dimensions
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

# step 2: since we perform uniform resizing in step 1, the images may not have identical dimensions
# at this point. so, zero-pad the relevant borders to correct this
def pad_image(image, target_width, target_height):

    height, width = image.shape

    # calculate padding on each side
    left = (target_width - width) // 2
    top = (target_height - height) // 2

    right = target_width - width - left
    bottom = target_height - height - top

    padded = cv2.copyMakeBorder(image, top, bottom, left, right, cv2.BORDER_CONSTANT, value=0)

    return padded, left, top

# account for spectral differences between RGB and IR, since visible and thermal intensities
# will make it difficult to make an apples-to-apples comparison otherwise
def compute_gradient_magnitude(image):

    image = image.astype(np.float32)

    gx = cv2.Sobel(image, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(image, cv2.CV_32F, 0, 1, ksize=3)

    magnitude = cv2.magnitude(gx, gy)

    return magnitude

# describe geometric transformation introduced by preprocessing
def get_preprocessing_transform(original_shape, resized_shape, left, top):

    original_height, original_width = original_shape
    resized_height, resized_width = resized_shape

    sx = resized_width / original_width
    sy = resized_height / original_height

    # account for padding and pixel-center convention
    tx = left + (sx - 1) / 2
    ty = top + (sy - 1) / 2

    P = np.array([
        [sx, 0, tx],
        [0, sy, ty],
        [0, 0, 1]
    ], dtype=np.float64)

    return P