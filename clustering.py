import numpy as np
import cv2
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

def cluster_points_in_image(image_path, num_clusters=10):
    # Load the input image
    image = cv2.imread(image_path)

    if image is None:
        print("Error: Unable to load image.")
        return
    image_gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    low_threshold = 0  # Lower bound for the edges
    high_threshold = 25  # Upper bound for the edges
    image_gray = cv2.Canny(image_gray, low_threshold, high_threshold)

    # Detect keypoints using a feature detector (e.g., ORB)
    orb = cv2.ORB_create()
    keypoints = orb.detect(image_gray, None)
    points = np.array([kp.pt for kp in keypoints], dtype=np.float32)

    # Perform K-Means clustering
    kmeans = KMeans(n_clusters=num_clusters, random_state=42)
    labels = kmeans.fit_predict(points)

    # Draw the points and clusters
    output_image = image.copy()
    colors = [tuple(np.random.randint(0, 255, 3).tolist()) for _ in range(num_clusters)]

    for point, label in zip(points, labels):
        cv2.circle(output_image, (int(point[0]), int(point[1])), 5, colors[label], -1)

    # Draw boundaries around clusters
    for i in range(num_clusters):
        cluster_points = points[labels == i]
        if len(cluster_points) > 2:  # At least 3 points needed to form a boundary
            hull = cv2.convexHull(cluster_points.astype(np.int32))
            cv2.polylines(output_image, [hull], isClosed=True, color=colors[i], thickness=2)

    # Display the result
    plt.figure(figsize=(8, 8))
    plt.title("Clustering with Boundaries")
    plt.imshow(cv2.cvtColor(output_image, cv2.COLOR_BGR2RGB))
    plt.axis("off")
    plt.show()

# Path to your input image
image_path = '/home/kavin/auto_cam_calibration/oiinh3.jpg'  # Replace with the path to your image
cluster_points_in_image(image_path, num_clusters=10)
