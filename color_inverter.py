import cv2
import matplotlib.pyplot as plt

# Load the black and white image
image_path = "/home/kavin/auto_cam_calibration/oiinh2.jpg"  # Replace with the path to your image
image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
low_threshold = 0  # Lower bound for the edges
high_threshold = 25  # Upper bound for the edges
image = cv2.Canny(image, low_threshold, high_threshold)
# Invert the image
inverted_image = cv2.bitwise_not(image)

# Display the original and inverted images
plt.figure(figsize=(10, 5))

plt.subplot(1, 2, 1)
plt.title("Original Image")
plt.imshow(image, cmap='gray')
plt.axis("off")

plt.subplot(1, 2, 2)
plt.title("Inverted Image")
plt.imshow(inverted_image, cmap='gray')
plt.axis("off")

plt.show()

# Save the inverted image (optional)
cv2.imwrite("/home/kavin/auto_cam_calibration/oiinh2_inverted.jpg", inverted_image)
