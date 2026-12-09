import cv2
import numpy as np

# reference_img (RGB) - the image we assume to be stationary
# moving_img (IR) - the image that we want to geometrically transform to align with the reference image
def estimate_translation(reference, moving):

    reference = reference.astype(np.float32)
    moving = moving.astype(np.float32)

    # estimate the translational displacement between two images using their Fourier transforms, from moving image to reference
    # (so we're transforming IR image into the RGB coordinate system)
    # shift: estimated horizontal and vertical translation
    # response: strength of the correlation peak
    shift, response = cv2.phaseCorrelate(moving, reference)

    dx, dy = shift

    return dx, dy, response

def compute_fft_magnitude(image):

    image = image.astype(np.float32)

    height, width = image.shape
    image = image * np.outer(np.hanning(height), np.hanning(width))

    fft = np.fft.fft2(image)

    # shift zero-frequency to the center as discussed in class
    fft = np.fft.fftshift(fft)

    # extract magnitude
    magnitude = np.abs(fft)

    # compress dynamic range
    magnitude = np.log1p(magnitude)

    return magnitude.astype(np.float32)

# log-polar transformation: instead of representing an image in (x, y) Cartesian, we use rho = ln(sqrt(x^2+y^2)) and phi = atan2(y, x)
# where rho is the logarithmic distance from the center and phi is the angle around the center. this is attractive because
# rotation and scaling become translation displacements in log-polar coordinates. this allows us to use 
def compute_log_polar(magnitude):

    height, width = magnitude.shape

    center = (width // 2, height // 2)
    radius = min(width, height) / 2

    # per https://shimat.github.io/opencvsharp_docs/html/ccfcbe3b-f6b2-8903-c74e-0119e0f24b9c.htm
    # - magnitude: input image to be transformed, as a centered Fourier magnitude spectrum
    # - (256, 360): domensions of the output log-polar image, as (width, height), since there are 360 angular samples
    # - center: origin of polar coordinate system
    # - radius: maximum radial distance from the center that will be sampled, use half of the smaller image diemsnions so sampling circle fits
    log_polar = cv2.warpPolar(magnitude, (256, 360), center, radius, cv2.WARP_POLAR_LOG | cv2.INTER_LINEAR | cv2.WARP_FILL_OUTLIERS)

    return log_polar, radius

def estimate_rotation_scale(reference, moving):

    # compute Fourier magnitude spectra
    reference_magnitude = compute_fft_magnitude(reference)
    moving_magnitude = compute_fft_magnitude(moving)

    # convert to log-polar coords
    reference_polar, radius = compute_log_polar(reference_magnitude)
    moving_polar, _ = compute_log_polar(moving_magnitude)

    # estimate displacement in the log-polar domain
    dx, dy, response = estimate_translation(reference_polar, moving_polar)

    # get log-polar dimensions
    height, width = reference_polar.shape

    # convert anglular displacement to rotation
    # opencv has a different rotation convention to the angular direction in the log-polar image, so we add a negative
    angle = -dy * 360 / height
    
    # convert radial displacement to spatial scale
    # essentially, we recover the corrective spatial scaling from opencv's mapping
    k_log = width / np.log(radius)
    scale = np.exp(-dx / k_log)

    return angle, scale, response

def register_fourier_mellin(reference, moving):

    if reference.shape != moving.shape:
        raise ValueError("Image dimensions must match")
    
    height, width = reference.shape
    center = (width / 2, height / 2)

    # estimate corrective rotation and scale
    angle, scale, rs_response = estimate_rotation_scale(reference, moving)

    # account for observed 180-degree rotation ambiguity
    candidate_angles = [angle, angle + 180]
    best_response = -np.inf
    best_T = None

    diagnostics = {
        "estimated_angle": angle,
        "estimated_scale": scale,
        "rotation_scale_response": rs_response
    }

    for candidate_angle in candidate_angles:

        # rotation and scale transformation
        # this constructs a 2 x 3 affine transformation matrix that rotates and scales the image around its center
        T_rs = cv2.getRotationMatrix2D(center, candidate_angle, scale)

        # correct rotation and scale
        # actually apply the transformation matrix
        corrected = cv2.warpAffine(moving, T_rs, (width, height))

        # at this point, the moving image should have (approximately) the correct orientation and scale, but it may
        # be *spatially* displaced. so, we need to account for it!

        # estimate remaining transformation
        # an application of phase correlation
        dx, dy, response = estimate_translation(reference, corrected)

        # translation transformation
        T_trans = np.array([
            [1, 0, dx],
            [0, 1, dy],
            [0, 0, 1]
        ], dtype=np.float64)

        # correct rotation-scale matrix to 3d
        # make T_rs a 3x3 matrix, so we can multiply the rotation-scale matrix and translation matrix together
        T_rs = np.vstack([T_rs, [0, 0, 1]])

        # compute transformations
        T = T_trans @ T_rs

        # retain strongest candidate
        if response > best_response:
            best_response = response
            best_T = T

            diagnostics["selected_angle"] = candidate_angle
            diagnostics["estimated_dx"] = dx
            diagnostics["estimated_dy"] = dy
        
    # apply final transformation to original moving image
    # why do this? we apply the combined transformation to the original image to avoid interpolation artifacts
    # also makes it compatible with SIFT + RANSAC
    registered = cv2.warpAffine(moving, best_T[:2], (width, height))

    return registered, best_T, best_response, diagnostics

# OpenCV actually already does this, but we're interested in seeing the competing peaks, rather than just
# the estimated shift and response
def compute_phase_correlation_surface(reference, moving):

    reference = reference.astype(np.float32)
    moving = moving.astype(np.float32)

    # compute fourier transforms
    F_reference = np.fft.fft2(reference)
    F_moving = np.fft.fft2(moving)

    # computer cross-power spectrum
    # essentially, we multiply the FT of the reference image by the complex conjugate of the Fourier transform
    # of the moving image
    cross_power = F_reference * np.conj(F_moving)

    # normalize cross-power spectrum
    # we divide the difference between the phases of the two Fourier transforms by the magnitude
    # Dr. Wyatt would be proud!
    magnitude = np.abs(cross_power)
    cross_power = cross_power / np.maximum(magnitude, 1e-12)

    # compute correlation surface
    # this is an array where each of its locations represents a possible displacement
    # a strong peak indicates a likely displacement between the two inputs
    correlation = np.fft.ifft2(cross_power)
    correlation = np.real(correlation)

    # center zero displacement
    correlation = np.fft.fftshift(correlation)

    return correlation
