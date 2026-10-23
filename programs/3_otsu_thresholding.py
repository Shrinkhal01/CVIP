"""
Otsu's Thresholding
---------------------
Automatically determines the optimal global threshold value by analyzing
the image histogram. It works best when the histogram is bimodal
(two clear peaks: foreground and background).

Usage:
    python 3_otsu_thresholding.py <image_path>
"""
import sys
import cv2
import matplotlib.pyplot as plt

def otsu_thresholding(image_path):
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Could not read image at: {image_path}")
    # Otsu directly on the grayscale image
    otsu_val, otsu_thresh = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # Common improvement: blur first to remove noise, then Otsu
    blurred = cv2.GaussianBlur(img, (5, 5), 0)
    otsu_val_blur, otsu_thresh_blur = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return img, otsu_thresh, otsu_val, otsu_thresh_blur, otsu_val_blur

def show_results(original, otsu_result, otsu_val, otsu_blur_result, otsu_blur_val):
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    axes[0].imshow(original, cmap='gray')
    axes[0].set_title('Original (Grayscale)')
    axes[0].axis('off')
    axes[1].imshow(otsu_result, cmap='gray')
    axes[1].set_title(f'Otsu Threshold (T={otsu_val:.1f})')
    axes[1].axis('off')
    axes[2].imshow(otsu_blur_result, cmap='gray')
    axes[2].set_title(f'Blur + Otsu (T={otsu_blur_val:.1f})')
    axes[2].axis('off')
    plt.tight_layout()
    plt.savefig('otsu_thresholding_result.png', dpi=150)
    plt.show()
    print(f"Otsu's optimal threshold (no blur): {otsu_val}")
    print(f"Otsu's optimal threshold (with blur): {otsu_blur_val}")
    print("Saved result to: otsu_thresholding_result.png")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python 3_otsu_thresholding.py <image_path>")
        sys.exit(1)
    image_path = sys.argv[1]
    original, otsu_res, t_val, otsu_blur_res, t_blur_val = otsu_thresholding(image_path)
    show_results(original, otsu_res, t_val, otsu_blur_res, t_blur_val)