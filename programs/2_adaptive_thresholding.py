"""
Adaptive Thresholding
----------------------
Instead of one global threshold, a local threshold is computed for every
small neighborhood (block) in the image. This handles uneven illumination
much better than global thresholding.

Two variants are shown:
    - Mean adaptive thresholding
    - Gaussian adaptive thresholding

Usage:
    python 2_adaptive_thresholding.py <image_path>
"""

import sys
import cv2
import matplotlib.pyplot as plt

def adaptive_thresholding(image_path, block_size=11, C=2):
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Could not read image at: {image_path}")
    # Mean adaptive thresholding: local T = mean of neighborhood - C
    adaptive_mean = cv2.adaptiveThreshold(
        img, 255,
        cv2.ADAPTIVE_THRESH_MEAN_C,
        cv2.THRESH_BINARY,
        blockSize=block_size,
        C=C
    )
    # Gaussian adaptive thresholding: local T = weighted mean - C
    adaptive_gaussian = cv2.adaptiveThreshold(
        img, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        blockSize=block_size,
        C=C
    )
    return img, adaptive_mean, adaptive_gaussian

def show_results(original, mean_result, gaussian_result):
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    axes[0].imshow(original, cmap='gray')
    axes[0].set_title('Original (Grayscale)')
    axes[0].axis('off')
    axes[1].imshow(mean_result, cmap='gray')
    axes[1].set_title('Adaptive Mean Threshold')
    axes[1].axis('off')
    axes[2].imshow(gaussian_result, cmap='gray')
    axes[2].set_title('Adaptive Gaussian Threshold')
    axes[2].axis('off')
    plt.tight_layout()
    plt.savefig('adaptive_thresholding_result.png', dpi=150)
    plt.show()
    print("Saved result to: adaptive_thresholding_result.png")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python 2_adaptive_thresholding.py <image_path> [block_size] [C]")
        sys.exit(1)
    image_path = sys.argv[1]
    block_size = int(sys.argv[2]) if len(sys.argv) > 2 else 11
    C = int(sys.argv[3]) if len(sys.argv) > 3 else 2
    original, mean_res, gauss_res = adaptive_thresholding(image_path, block_size, C)
    show_results(original, mean_res, gauss_res)