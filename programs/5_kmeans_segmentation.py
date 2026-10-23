"""
K-Means Segmentation
----------------------
A clustering-based approach. Pixels are grouped by color/intensity
similarity into K clusters. Each pixel is assigned to its nearest
cluster centroid, and the image is reconstructed using those centroid
colors — producing a "posterized" / multi-region segmented image.

Usage:
    python 5_kmeans_segmentation.py <image_path> [K]
"""
import sys
import cv2
import numpy as np
import matplotlib.pyplot as plt

def kmeans_segmentation(image_path, K=4):
    img_color = cv2.imread(image_path)
    if img_color is None:
        raise FileNotFoundError(f"Could not read image at: {image_path}")
    img_rgb = cv2.cvtColor(img_color, cv2.COLOR_BGR2RGB)
    # Reshape image into a list of pixels, each with 3 values (R, G, B)
    pixel_values = img_rgb.reshape((-1, 3))
    pixel_values = np.float32(pixel_values)
    # Stopping criteria: either 100 iterations or epsilon accuracy of 0.2
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 0.2)
    # Run k-means clustering
    _, labels, centers = cv2.kmeans(pixel_values, K, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS)
    # Convert centers back to 8-bit values and rebuild the image
    centers = np.uint8(centers)
    segmented_data = centers[labels.flatten()]
    segmented_image = segmented_data.reshape(img_rgb.shape)
    return img_rgb, segmented_image

def show_results(original, segmented, K):
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    axes[0].imshow(original)
    axes[0].set_title('Original')
    axes[0].axis('off')
    axes[1].imshow(segmented)
    axes[1].set_title(f'K-Means Segmentation (K={K})')
    axes[1].axis('off')
    plt.tight_layout()
    plt.savefig('kmeans_segmentation_result.png', dpi=150)
    plt.show()
    print("Saved result to: kmeans_segmentation_result.png")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python 5_kmeans_segmentation.py <image_path> [K]")
        sys.exit(1)
    image_path = sys.argv[1]
    K = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    original, segmented = kmeans_segmentation(image_path, K)
    show_results(original, segmented, K)