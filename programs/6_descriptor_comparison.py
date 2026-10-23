import cv2
import time
import numpy as np
import matplotlib.pyplot as plt
from skimage import feature

def simple_feature_comparison(image_path):
    img_bgr = cv2.imread(image_path)
    if img_bgr is None:
        print(f"Error: Cannot load {image_path}")
        return
        
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    
    names = ['ORB', 'SIFT', 'HOG', 'LBP']
    times = []
    sizes = []

    start = time.time()
    orb = cv2.ORB_create()
    kp_orb, des_orb = orb.detectAndCompute(img_gray, None)
    times.append(time.time() - start)
    sizes.append(des_orb.shape[1] if des_orb is not None else 0)
    img_orb = cv2.drawKeypoints(img_rgb.copy(), kp_orb, None, color=(0, 255, 0))

    start = time.time()
    sift = cv2.SIFT_create()
    kp_sift, des_sift = sift.detectAndCompute(img_gray, None)
    times.append(time.time() - start)
    sizes.append(des_sift.shape[1] if des_sift is not None else 0)
    img_sift = cv2.drawKeypoints(img_rgb.copy(), kp_sift, None, flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)

    start = time.time()
    img_hog_resized = cv2.resize(img_gray, (128, 64))
    fd_hog, hog_image = feature.hog(img_hog_resized, orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2), visualize=True)
    times.append(time.time() - start)
    sizes.append(len(fd_hog))

    start = time.time()
    radius = 1
    n_points = 8 * radius
    lbp_image = feature.local_binary_pattern(img_gray, n_points, radius, method='uniform')
    lbp_hist, _ = np.histogram(lbp_image.ravel(), bins=np.arange(0, n_points + 3), range=(0, n_points + 2))
    lbp_hist = lbp_hist.astype("float")
    lbp_hist /= (lbp_hist.sum() + 1e-7)
    times.append(time.time() - start)
    sizes.append(len(lbp_hist))

    fig, axes = plt.subplots(2, 4, figsize=(20, 10))
    ax = axes.flatten()

    ax[0].imshow(img_rgb)
    ax[0].set_title('1. Original Image')
    ax[0].axis('off')

    ax[1].imshow(img_orb)
    ax[1].set_title('2. ORB Keypoints')
    ax[1].axis('off')

    ax[2].imshow(img_sift)
    ax[2].set_title('3. SIFT Keypoints')
    ax[2].axis('off')

    ax[3].imshow(hog_image, cmap='gray')
    ax[3].set_title('4. HOG Features')
    ax[3].axis('off')

    ax[4].imshow(lbp_image, cmap='gray')
    ax[4].set_title('5. LBP Texture Map')
    ax[4].axis('off')

    ax[5].bar(names, times)
    ax[5].set_title('6. Extraction Time (Seconds)')
    ax[5].set_ylabel('Time (s)')

    bars = ax[6].bar(names, sizes)
    ax[6].set_title('7. Single Descriptor Vector Size')
    ax[6].set_ylabel('Number of Elements')
    ax[6].set_yscale('log') 
    for bar in bars:
        yval = bar.get_height()
        ax[6].text(bar.get_x() + bar.get_width()/2, yval, int(yval), ha='center', va='bottom')

    ax[7].plot(lbp_hist, marker='o')
    ax[7].set_title('8. LBP Feature Histogram')
    ax[7].set_xlabel('Pattern Bin')
    ax[7].set_ylabel('Frequency')

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    simple_feature_comparison("image2.jpg")