# Classical Computer Vision with OpenCV

Small Python programs that show how the basic image processing methods work, from grayscale conversion to edge detection, segmentation and feature descriptors.

![Edge detection: Sobel, Prewitt, Roberts, Laplacian and Canny on one flower image](output-images/edge-detection-ouput.jpg)

## Programs

All programs are in the [`programs`](programs) folder.

### Python scripts

| File | What it does | Technique |
| :--- | :--- | :--- |
| [1_global_thresholding.py](programs/1_global_thresholding.py) | Makes a black and white image with one cutoff value | Global threshold, T = 127 by default |
| [2_adaptive_thresholding.py](programs/2_adaptive_thresholding.py) | Uses a different cutoff for each small region | Adaptive mean and adaptive Gaussian threshold |
| [3_otsu_thresholding.py](programs/3_otsu_thresholding.py) | Finds the cutoff value from the histogram | Otsu, with and without Gaussian blur |
| [4_watershed_segmentation.py](programs/4_watershed_segmentation.py) | Separates dark objects that touch, on a light background | Distance transform and watershed |
| [5_kmeans_segmentation.py](programs/5_kmeans_segmentation.py) | Reduces an image to K main colors | K-means clustering, K = 4 by default |
| [6_descriptor_comparison.py](programs/6_descriptor_comparison.py) | Compares the time and vector size of four descriptors on `image2.jpg` | ORB, SIFT, HOG, LBP |
| [global_thresholding.py](programs/global_thresholding.py) | Short version of program 1 for `image2.jpg` | Global threshold |
| [adaptive_thresholding.py](programs/adaptive_thresholding.py) | Short version of program 2 for `image2.jpg`; the window shows the Gaussian result | Adaptive threshold |

### Notebooks

| File | What it does | Technique | Saved output |
| :--- | :--- | :--- | :--- |
| [Image_Acquisition_and_Representation.ipynb](programs/Image_Acquisition_and_Representation.ipynb) | Reads an image, prints its size and type, converts it to grayscale | BGR to RGB, BGR to gray | [color and gray](output-images/Image-Acquisition-and-Representation-greyscale.jpg) |
| [Image_Sampling_and_Quantization.ipynb](programs/Image_Sampling_and_Quantization.ipynb) | Shrinks and enlarges an image, then uses fewer gray levels | Nearest neighbour and bilinear resize, 256 to 8 gray levels | [sampling](output-images/Image-Sampling-and-Quantization-sampling.jpg), [quantization](output-images/Image-Sampling-and-Quantization-quantization-results.jpg) |
| [Image_Enhancement.ipynb](programs/Image_Enhancement.ipynb) | Changes brightness and contrast | Negative, brightness, contrast, histogram equalization | [results](output-images/Image-Enhancement-output.jpg), [histograms](output-images/Image-Enhancement-histograms.jpg) |
| [Morphological_Image_Processing.ipynb](programs/Morphological_Image_Processing.ipynb) | Grows, shrinks and cleans the shapes in a black and white image | Dilation, erosion, opening, closing, gradient | [results](output-images/Morphological-Image-Processing-output.JPG) |
| [edge_detection.ipynb](programs/edge_detection.ipynb) | Compares five edge detectors and their run time | Sobel, Prewitt, Roberts, Laplacian, Canny | [results](output-images/edge-detection-ouput.jpg) |

## How to run

You need Python 3.10 or newer.

```bash
git clone https://github.com/Shrinkhal01/cvip.git
cd cvip
pip install -r requirements.txt
cd programs
python 3_otsu_thresholding.py flower1.jpg
```

This opens a window with the result, prints the threshold value, and saves `otsu_thresholding_result.png` in the current folder.

- Programs 1 to 5 need an image path. You can use `flower1.jpg`, `image2.jpg`, `saturn.jpg` or your own image.
- Program 4 needs dark objects on a light background, for example coins on white paper. The three images here do not fit this, so use your own image.
- Program 6 and the two short versions need no path. Run them from inside the `programs` folder.

To open the notebooks:

```bash
pip install notebook
jupyter notebook
```

Some notebooks read an image that is not in this repository. Put your own image in the `programs` folder with this name first:

| Notebook | Image name |
| :--- | :--- |
| Image_Acquisition_and_Representation | `image.jpg` |
| Image_Sampling_and_Quantization | `image1.jpg` |
| Morphological_Image_Processing | `image4.jpg` |
| edge_detection | `edge-detection.jpg` (without it, the notebook draws a noisy test image) |

`Image_Enhancement.ipynb` runs with `image2.jpg` from this repository. Its saved output was made with a different picture.

## Example results

Histogram equalization makes the dark ground visible:

![Original, negative, brightness, contrast and histogram equalized versions of a dark landscape](output-images/Image-Enhancement-output.jpg)

Morphology on a thresholded photo of 12 coins:

![Threshold, dilation, erosion, opening, closing and gradient of a coin image](output-images/Morphological-Image-Processing-output.JPG)

## Concept notes

### How an image is stored

- `img.dtype` prints `uint8`. This means an unsigned 8-bit integer.
- 8 bits can store 2^8 = 256 values, from 0 to 255.
- In a grayscale image, each pixel is one number. 0 is black and 255 is white.
- In a color image, each pixel is three numbers.

### BGR and RGB

- OpenCV loads color images in the order Blue, Green, Red (BGR). It kept this early choice so that old code still works.
- Matplotlib and Pillow use Red, Green, Blue (RGB).
- Convert before you display an OpenCV image with Matplotlib. If you do not, red and blue are swapped.

```python
rgb_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
```

### Why use grayscale

- **Less data**: a color image has height x width x 3 values. A grayscale image has height x width values. This is about 66.7% less data.
- **Simpler math**: many edge detectors look for a sudden change in brightness, and this needs only one channel.
- **The cost**: color information is lost. Keep color when it helps, for example to tell a ripe fruit from an unripe one.
- Grayscale does not remove noise. Use a blur or another filter for that.

### Common steps before a neural network

1. **Resize**: images in one batch must have the same size. 224 x 224 is a common size for ResNet.

   ```python
   resized_img = cv2.resize(img, (224, 224))
   ```

2. **Normalize**: change the pixel range from 0-255 to 0.0-1.0. Small input values help to keep training stable.

   ```python
   normalized_img = img.astype("float32") / 255.0
   ```

### Thresholding

- Thresholding turns a grayscale image into black and white. It separates objects from the background.
- It is mostly used in classical image processing. Neural networks usually do not need it.

```python
# Above 127 becomes 255 (white). 127 and below becomes 0 (black).
_, binary_img = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
```

### Showing two images side by side

```python
plt.figure(figsize=(10, 4))    # 10 inches wide, 4 inches high

plt.subplot(1, 2, 1)           # 1 row, 2 columns, first place
plt.imshow(rgb_img)
plt.title("Color Image")
plt.axis("off")                # hide the axis lines and numbers

plt.subplot(1, 2, 2)           # 1 row, 2 columns, second place
plt.imshow(gray, cmap="gray", vmin=0, vmax=255)
plt.title("Grayscale Image")
plt.axis("off")

plt.show()
```

Without `vmin=0, vmax=255`, Matplotlib stretches a grayscale image to use the full range. This can hide a brightness change.

## Image credit

`saturn.jpg`: NASA, ESA, A. Simon and M.H. Wong, [esahubble.org/images/heic1917a](https://esahubble.org/images/heic1917a/).
