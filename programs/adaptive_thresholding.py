# instead of having one threshold for the whole image 
# we have thresholds for regions of the image 
import cv2
import numpy as np
import matplotlib.pyplot as plt

img = cv2.imread('image2.jpg',cv2.IMREAD_GRAYSCALE)

# the real workers are below
adaptive_mean = cv2.adaptiveThreshold(
    img, 255,
    cv2.ADAPTIVE_THRESH_MEAN_C,   # local threshold = mean of neighborhood - C
    cv2.THRESH_BINARY,
    blockSize=11,   # size of neighborhood (must be odd)
    C=2             # constant subtracted from the mean
)

adaptive_gaussian = cv2.adaptiveThreshold(
    img, 255,
    cv2.ADAPTIVE_THRESH_GAUSSIAN_C,  # weighted mean (closer pixels matter more)
    cv2.THRESH_BINARY,
    blockSize=11,
    C=2
)

plt.imshow(adaptive_mean, cmap='gray')
plt.imshow(adaptive_gaussian, cmap = 'gray')
plt.title('adaptive thresholding')
plt.show()
