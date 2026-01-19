import cv2
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import RANSACRegressor

def compute_ransac_score(image1, image2, image1_edge, image2_edge):
    # Step 1: Detect and compute features
    #image1 = image1_edge + image2_edge
    orb = cv2.ORB_create()
    keypoints1, descriptors1 = orb.detectAndCompute(image1, None)
    keypoints2, descriptors2 = orb.detectAndCompute(image2, None)

    if descriptors1 is None or descriptors2 is None:
        print("Feature detection failed.")
        return 0.0

    # Step 2: Match features using BFMatcher
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    matches = bf.match(descriptors1, descriptors2)
    matches = sorted(matches, key=lambda x: x.distance)

    if len(matches) == 0:
        print("No matches found.")
        return 0.0

    # Step 3: Extract matched points
    pts1 = np.float32([keypoints1[m.queryIdx].pt for m in matches])
    pts2 = np.float32([keypoints2[m.trainIdx].pt for m in matches])

    # Step 4: Use RANSAC to filter matches
    ransac = RANSACRegressor()
    ransac.fit(pts1, pts2)
    inlier_mask = ransac.inlier_mask_

    # Step 5: Calculate RANSAC score
    ransac_score = sum(inlier_mask) / len(matches)
    print(f"RANSAC Score: {ransac_score:.2f}")

    # Step 6: Visualize matches and inliers
    inlier_matches = [matches[i] for i in range(len(matches)) if inlier_mask[i]]
    match_img = cv2.drawMatches(image1_edge, keypoints1, image2_edge, keypoints2, inlier_matches, None, flags=2)

    plt.figure(figsize=(10, 6))
    plt.imshow(match_img)
    plt.title("RANSAC Inliers")
    plt.axis("off")
    plt.show()

    return ransac_score

# Load and resize images to 960x960
image1 = cv2.imread('/home/kavin/Downloads/BlindAnuraag.jpg', cv2.IMREAD_GRAYSCALE)
image2 = cv2.imread('/home/kavin/Downloads/TrophyAnuraag.jpg', cv2.IMREAD_GRAYSCALE)
image3 = cv2.imread('/home/kavin/auto_cam_calibration/oiinh2.jpg', cv2.IMREAD_GRAYSCALE)

if image1 is not None and image2 is not None and image3 is not None:
    image1 = cv2.resize(image1, (960, 960))
    image2 = cv2.resize(image2, (960, 960))
    image3 = cv2.resize(image3, (960, 960))

    low_threshold = 0  # Lower bound for the edges
    high_threshold = 15  # Upper bound for the edges
    image1_edge = cv2.Canny(image1, low_threshold, high_threshold)
    image2_edge = cv2.Canny(image2, low_threshold, high_threshold)

    ransac_score = compute_ransac_score(image1, image2, image1_edge, image2_edge)
else:
    print("Error loading images.")

