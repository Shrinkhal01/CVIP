import sys
import cv2
import numpy as np
import matplotlib.pyplot as plt

def global_thresholding(image_path, T=127):
    # Read image in grayscale
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

    if img is None:
        raise FileNotFoundError(f"Could not read image at: {image_path}")
    # Apply fixed global threshold
    _, thresh_img = cv2.threshold(img, T, 255, cv2.THRESH_BINARY)
    return img, thresh_img

def show_results(original, result, T):
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    axes[0].imshow(original, cmap='gray')
    axes[0].set_title('Original (Grayscale)')
    axes[0].axis('off')
    axes[1].imshow(result, cmap='gray')
    axes[1].set_title(f'Global Threshold (T={T})')
    axes[1].axis('off')
    plt.tight_layout()
    plt.savefig('global_thresholding_result.png', dpi=150)
    plt.show()
    print("Saved result to: global_thresholding_result.png")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python 1_global_thresholding.py <image_path> [threshold_value]")
        sys.exit(1)
    image_path = sys.argv[1]
    T = int(sys.argv[2]) if len(sys.argv) > 2 else 127
    original, result = global_thresholding(image_path, T)
    show_results(original, result, T)