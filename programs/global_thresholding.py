# global thresholding : one cutoff for whole image 
import cv2
import numpy as np
import matplotlib.pyplot as plt

img = cv2.imread("image2.jpg",cv2.IMREAD_GRAYSCALE)

T = 127 # setting a manual threshold value
_, global_thresh = cv2.threshold(img,T,255,cv2.THRESH_BINARY)

plt.imshow(global_thresh,cmap = 'gray')
plt.title("Global Thresholding")
plt.show()