"""
Watershed Segmentation
------------------------
Treats the grayscale image as a topographic surface (intensity = elevation).
Flooding starts from marker points; where floods from different markers
meet, a boundary line is drawn. Excellent for separating touching/overlapping
objects (e.g., coins, cells).

Pipeline:
    1. Otsu threshold to get a binary mask
    2. Morphological opening to remove noise
    3. Distance transform to find "sure foreground"
    4. Dilation to find "sure background"
    5. Subtract to get the "unknown" region
    6. Label connected components as markers
    7. Apply cv2.watershed()

Usage:
    python 4_watershed_segmentation.py <image_path>
"""

import sys
import cv2
import numpy as np
import matplotlib.pyplot as plt

def watershed_segmentation(image_path):
    img_color = cv2.imread(image_path)
    if img_color is None:
        raise FileNotFoundError(f"Could not read image at: {image_path}")
    gray = cv2.cvtColor(img_color, cv2.COLOR_BGR2GRAY)
    # 1. Threshold with Otsu (inverted so objects are white)
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    # 2. Remove small noise with morphological opening
    kernel = np.ones((3, 3), np.uint8)
    opening = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=2)
    # 3. Sure background area (dilate to grow object boundaries outward)
    sure_bg = cv2.dilate(opening, kernel, iterations=3)
    # 4. Sure foreground area via distance transform
    dist_transform = cv2.distanceTransform(opening, cv2.DIST_L2, 5)
    _, sure_fg = cv2.threshold(dist_transform, 0.7 * dist_transform.max(), 255, 0)
    sure_fg = np.uint8(sure_fg)
    # 5. Unknown region = background minus foreground
    unknown = cv2.subtract(sure_bg, sure_fg)
    # 6. Marker labelling (label sure foreground regions)
    _, markers = cv2.connectedComponents(sure_fg)
    markers = markers + 1          # background is now 1, not 0
    markers[unknown == 255] = 0    # mark unknown region as 0
    # 7. Apply watershed — boundaries are marked with -1
    markers = cv2.watershed(img_color, markers)
    result = img_color.copy()
    result[markers == -1] = [0, 0, 255]  # draw boundaries in red
    return img_color, thresh, sure_fg, sure_bg, result

def show_results(original, thresh, sure_fg, sure_bg, result):
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes[0, 0].imshow(cv2.cvtColor(original, cv2.COLOR_BGR2RGB))
    axes[0, 0].set_title('Original')
    axes[0, 0].axis('off')
    axes[0, 1].imshow(thresh, cmap='gray')
    axes[0, 1].set_title('Otsu Threshold')
    axes[0, 1].axis('off')
    axes[0, 2].imshow(sure_bg, cmap='gray')
    axes[0, 2].set_title('Sure Background')
    axes[0, 2].axis('off')
    axes[1, 0].imshow(sure_fg, cmap='gray')
    axes[1, 0].set_title('Sure Foreground (Distance Transform)')
    axes[1, 0].axis('off')
    axes[1, 1].imshow(cv2.cvtColor(result, cv2.COLOR_BGR2RGB))
    axes[1, 1].set_title('Watershed Result (boundaries in red)')
    axes[1, 1].axis('off')
    axes[1, 2].axis('off')  # empty slot
    plt.tight_layout()
    plt.savefig('watershed_segmentation_result.png', dpi=150)
    plt.show()
    print("Saved result to: watershed_segmentation_result.png")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python 4_watershed_segmentation.py <image_path>")
        sys.exit(1)
    image_path = sys.argv[1]
    original, thresh, sure_fg, sure_bg, result = watershed_segmentation(image_path)
    show_results(original, thresh, sure_fg, sure_bg, result)