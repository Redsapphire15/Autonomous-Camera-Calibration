import cv2
import matplotlib.pyplot as plt

# Load an image from file
image_path1 = "/home/kavin/auto_cam_calibration/oiinh1.jpg"  # Replace with the path to your image
image_path2 = "/home/kavin/auto_cam_calibration/oiinh.jpg"
image1 = cv2.imread(image_path1, cv2.IMREAD_GRAYSCALE)  # Read in grayscale
image2 = cv2.imread(image_path2, cv2.IMREAD_GRAYSCALE)

# Perform Canny edge detection
low_threshold = 0  # Lower bound for the edges
high_threshold = 25  # Upper bound for the edges
edges1 = cv2.Canny(image1, low_threshold, high_threshold)
edges2 = cv2.Canny(image2, low_threshold, high_threshold)


# Display the original and edge-detected images
plt.figure(figsize=(10, 5))

# Original Image
plt.subplot(1, 2, 1)
plt.title("Original Image")
plt.imshow(image1, cmap='gray')
plt.axis("off")

# Edge-detected Image
plt.subplot(1, 2, 2)
plt.title("Canny Edge Detection")
plt.imshow(edges2, cmap='gray')
plt.axis("off")

plt.tight_layout()
plt.show()
