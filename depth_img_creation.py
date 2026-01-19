import cv2
import torch
import matplotlib.pyplot as plt
from torchvision.transforms import Compose, ToTensor, Normalize

# Load a pre-trained depth estimation model from PyTorch Hub
model_type = "DPT_Large"  # Other options: "DPT_Hybrid", "MiDaS_small"
model = torch.hub.load("intel-isl/MiDaS", model_type)

# Load the transforms for the chosen model
midas_transforms = torch.hub.load("intel-isl/MiDaS", "transforms")
transform = midas_transforms.default_transform

# Function to estimate depth
def estimate_depth(image_path):
    # Load the image
    img = cv2.imread(image_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # Prepare the image for the model
    input_batch = transform(img).unsqueeze(0)

    # Move model and data to device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    with torch.no_grad():
        prediction = model(input_batch.to(device))
        depth_map = torch.nn.functional.interpolate(
            prediction.unsqueeze(1),
            size=img.shape[:2],
            mode="bicubic",
            align_corners=False,
        ).squeeze().cpu().numpy()

    # Normalize the depth map for visualization
    depth_map_normalized = cv2.normalize(depth_map, None, 0, 255, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_8U)

    # Display the depth map
    plt.figure(figsize=(10, 5))
    plt.subplot(1, 2, 1)
    plt.title("Original Image")
    plt.imshow(img)
    plt.axis("off")

    plt.subplot(1, 2, 2)
    plt.title("Depth Map")
    plt.imshow(depth_map_normalized, cmap="plasma")
    plt.axis("off")

    plt.show()

# Path to your input image
image_path = "/home/kavin/auto_cam_calibration/oiinh2.jpg"  # Replace with your image path
estimate_depth(image_path)
