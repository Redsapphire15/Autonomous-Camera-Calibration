import numpy as np
import cv2
from scipy.spatial.transform import Rotation as R
import open3d as o3d
from scipy.ndimage import gaussian_filter


#data
image_path = "/home/kavin/auto_cam_calibration/oiinh.jpg"
pointcloud_path = "/home/kavin/auto_cam_calibration/trial.pcd"
intensities_path = "/home/kavin/auto_cam_calibration/intensities.txt"

#Rotation matrix from MATLAB toolbox calibration - Ground truth for comparison
Rot_calib_matlab = np.array([
    [0.0567296252189027,	-0.998369913124010,	0.00626627411464159],
    [0.0155195826292994,	-0.00539380052287719,	-0.999865015625075],
    [0.998268947817939,	0.0568192175648028,	0.0151882960791662]
])

# Translation values from MATLAB tool box calibration - Ground truth for comparison. unit: cm
Trans_calib_matlab = [-18.829264, 12.501415, 17.587436] 


# Intial guess for Rotation. unit: degrees
#R_guess_deg = np.array([85,0, 0])
# R_guess_deg = np.array([75,-85, 15])
R_guess_deg = np.array([90,-90, 0])

R_guess_rad = R_guess_deg * np.pi/180

# Intial guess for Translation. unit: meters
T_guess = np.array([ -0.185,0.12,0.175]).reshape((3, 1))
#T_guess = np.array([-0.135, 0.05, 0.105]).reshape(3,1)
#T_guess = np.array([-0.155, 0.08, 0.155]).reshape(3,1)

# Intrinsics matrix
camera_matrix = np.array([
    [1895.01355927112,	0,	734.530386477200],
    [0,	1888.15590675135,	510.848597427570],
    [0.000000, 0.000000, 1.000000]
])

# distortion coefficients : [k1, k2, p1, p2, k3]
dist_coeffs = np.array([-0.217147526793148,0.317290794986372, 0, 0, 0])


# Load RGB image and Point cloud scan
def read_image_and_pointcloud(image_path, pointcloud_path, intensities_path):
    # Read the RGB image
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"RGB image not found at {image_path}")
    
    # Undistort the RGB image
    image_undistort = cv2.undistort(image, camera_matrix, dist_coeffs )
    
    image_grey = cv2.cvtColor(image_undistort, cv2.COLOR_BGR2GRAY)

    # Read the point cloud
    point_cloud = o3d.io.read_point_cloud(pointcloud_path)
    if not point_cloud.has_points():
        raise ValueError(f"No points found in the point cloud at {pointcloud_path}")

    # Convert the point cloud to a 2D NumPy array
    points = np.asarray(point_cloud.points)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("Point cloud is not in the expected shape of (N, 3)")

    # Read the intensities
    intensities = []
    try:
        with open(intensities_path, 'r') as file:
            for line in file:
                stripped_line = line.strip()
                if stripped_line:
                    intensities.append(float(stripped_line))  # Convert to float
    except Exception as e:
        raise ValueError(f"Error reading intensities file: {e}")

	
    return image_grey, points, intensities


def rpy_to_rotation_matrix(r, p, y):
    r, p, y = np.array(r, dtype=float), np.array(p, dtype=float), np.array(y, dtype=float)
    #print(r, p, y)
    matrix = R.from_euler('xyz', [r, p, y], degrees = False)
    return matrix.as_matrix()

def rotation_matrix_to_rpy(rotation_matrix):
    r = R.from_matrix(rotation_matrix)
    return r.as_euler('xyz', degrees=False)

def rotation_matrix_to_rpy_2(rotation_matrix):
    r = R.from_matrix(rotation_matrix)
    return r.as_euler('xyz', degrees=True)

def rpy_to_rotation_matrix_2(r, p, y):
    r,p,y = np.array(r, dtype=float), np.array(p, dtype=float), np.array(y, dtype=float)
    #print(r, p, y)
    matrix = R.from_euler('xyz', [r, p, y], degrees = True)
    return matrix.as_matrix()

R_guess = rpy_to_rotation_matrix(R_guess_rad[0], R_guess_rad[1], R_guess_rad[2])
#print(R_guess)
#print(rotation_matrix_to_rpy(R_guess))

image_grey, points_3d, intensities = read_image_and_pointcloud(image_path, pointcloud_path, intensities_path)

def projection_matrix(R, T, camera_matrix, points_3d):
    extrinsics_matrix = np.zeros((3, 4))
    extrinsics_matrix[:, :3] = R  
    T = -T
    RC = R @ T
    extrinsics_matrix[:, 3] = RC.flatten()
    #points_3d = points_3d[points_3d[:,0]  > 0]
    n = points_3d.shape[0]
    # Add homogeneous coordinate to the 3D points (make them (x, y, z, 1))
    xyz1 = np.hstack((points_3d, np.ones((n, 1))))

    # Project 3D points to 2D image coordinates (homogeneous)
    pts3d_camera_frame = extrinsics_matrix @ xyz1.T
    # points_2d = camera_matrix @ pts3d_camera_frame

    proj_matrix = camera_matrix @ extrinsics_matrix
    return proj_matrix, pts3d_camera_frame.T

def project_3d_points_to_img(proj_matrix, points_3d):
    #points_3d = points_3d[points_3d[:,0]  > 0]
    n = points_3d.shape[0]
    # Add homogeneous coordinate to the 3D points (make them (x, y, z, 1))
    xyz1 = np.hstack((points_3d, np.ones((n, 1))))

    # Project 3D points to 2D image coordinates (homogeneous)
    uvw = proj_matrix @ xyz1.T
    uvw /= uvw[2, :]  # Normalize by the z-coordinate to convert to 2D

    #uv_coords = uvw[:2, :].T  # Extract the 2D coordinates

    return uvw.T


def create_synthetic_img_from_pointcloud(R, T, image_grey_shape, points_3d, intensities, i):
    points_3d = np.asarray(points_3d)
    R = np.asarray(R)
    T = np.asarray(T)
    if points_3d.ndim != 2 or points_3d.shape[1] != 3:
        raise ValueError("points_3d must have a shape of (N, 3)")

    R = np.asanyarray(R)
    if R.shape != (3, 3):
        raise ValueError("R must be a 3x3 rotation matrix")

    T = np.asarray(T)
    if T.shape not in [(3,), (3, 1)]:
        raise ValueError("T must be a vector of shape (3,) or (3, 1)")

    T = T.reshape(3, 1)
    # Compute the projection matrix
    # proj_matrix, points_2d = projection_matrix(R,T, camera_matrix, points_3d)
    # Project the 3D points in camera image
    # points_camera = project_3d_points_to_img(proj_matrix, points_3d)

    points_camera = (R @ points_3d.T + T).T
    # print(points_camera[:, 2])

    valid_indices = points_camera[:, 2] > 0
    # valid_indices = check
    # print(valid_indices)
    points_camera = points_camera[valid_indices]
    # points_2d[:, 0] /= points_2d[:, 2]
    # points_2d[:, 1] /= points_2d[:, 2]
    # print(points_camera)
    intensities = np.asarray(intensities , dtype=float)
    intensities = intensities[valid_indices]
    points_2d = (camera_matrix @ points_camera.T).T
    points_2d[:, 0] /= points_2d[:, 2]
    points_2d[:, 1] /= points_2d[:, 2]
    # print(points_2d)
    height_grey, width_grey = image_grey_shape[:2] # extract height and width of the grayscale image
    intensity_image = np.zeros((height_grey, width_grey), dtype=np.float32)
   
    for pt, intensity in zip(points_2d, intensities):
        x, y = int(pt[0]), int(pt[1])
        if 0 <= x < width_grey  and 0 <= y < height_grey:
            intensity_image[y, x] = max(intensity_image[y, x], intensity)  
    intensity_image_normalized = (255 * (intensity_image / np.max(intensity_image))).astype(np.uint8)
    # print(np.sum(intensity_image_normalized))
    cv2.imwrite(f"/home/kavin/synthetics_imgs/{i}.png", intensity_image_normalized)
    # print("image written")
    return intensity_image_normalized
    



def calculate_cost(R, T, image_grey, intensities, points_3d, i):
    image_grey = np.asanyarray(image_grey, dtype = object)
    image_grey_shape = image_grey.shape
    intensity_img = create_synthetic_img_from_pointcloud(R, T, image_grey_shape, points_3d, intensities, i)

    height, width = image_grey.shape

    # Define bins
    bins = 256  

    # Initialize probability arrays and joint histogram
    prob_array1 = np.zeros(bins)
    prob_array2 = np.zeros(bins)
    joint_histogram = np.zeros((bins, bins))
    # Populate probabilities and joint histogram
    for y in range(height):
        for x in range(width):
            k1 = intensity_img[y, x]
            k2 = image_grey[y, x]
            prob_array1[k1] += 1
            prob_array2[k2] += 1
            joint_histogram[k2, k1] += 1

    # Normalize probability arrays
    total_pixels = height * width
    prob_array1 /= total_pixels
    prob_array2 /= total_pixels
    joint_histogram /= total_pixels

    eps = 1e-10

    #Apply Gaussian filter to the arrays
    sigma = 1.0        # Modify this parameter to control the extent of the blur
    prob_array1 = gaussian_filter(prob_array1, sigma=sigma)
    prob_array2 = gaussian_filter(prob_array2, sigma=sigma)
    joint_histogram = gaussian_filter(joint_histogram, sigma=sigma)


    # Calculate entropy and mutual information
    hx = -np.sum(prob_array1 * np.log2(prob_array1 + eps))  # H(X)
    hy = -np.sum(prob_array2 * np.log2(prob_array2 + eps))  # H(Y)
    hxy = -np.sum(joint_histogram * np.log2(joint_histogram + eps))  # H(X, Y)
    mutual_information = hx + hy - hxy
    nmi = 2*mutual_information/(hx + hy)
    #print(f"nmi:{nmi}, MUTUAL INFO: {mutual_information}, Hx: {hx}, Hy: {hy}, Hxy: {hxy}")

    return mutual_information
    



# Clamp function
def clamp(value, min_val, max_val):
    return max(min_val, min(value, max_val))


def exhaustive_grid_search(transform):
    gridsize_trans = 0.2
    step_trans = 0.05
    gridsize_rot = 3*np.pi/180
    step_rot = 0.1*np.pi/180
    max_cost_l1 = 0
    curr_cost = 0
    x,y,z,r,p,h = transform[0] - gridsize_trans, transform[1]-gridsize_trans, transform[2] - gridsize_trans, transform[3] - gridsize_rot, transform[4] - gridsize_rot, transform[5] - gridsize_rot
    transform_temp = [0,0,0,0,0,0]
    while(x <= transform[0] + gridsize_trans):
        y = transform[1] - gridsize_trans
        while(y <= transform[1] + gridsize_trans):
            z = transform[2] - gridsize_trans
            while(z <= transform[2] + gridsize_trans):
                r = transform[3] - gridsize_rot
                while(r <= transform[3] + gridsize_rot):
                    p = transform[4] - gridsize_rot
                    while(p <= transform[4] + gridsize_rot):
                        h = transform[5] - gridsize_rot
                        while(h <= transform[5] + gridsize_rot):
                            i = 1
                            transform_temp = [x, y, z, r, p, h]
                            transform_temp = np.asarray(transform_temp)
                            curr_cost = calculate_cost( rpy_to_rotation_matrix(transform_temp[3], transform_temp[4], transform_temp[5]),transform_temp[:3], color_image, intensities, points_3d, i)
                            if curr_cost > max_cost_l1:
                                max_cost_l1 = curr_cost

                            h += step_rot
                        p += step_rot
                    r += step_rot
                z += step_trans
            y += step_trans
        x += step_trans

    print("Level 1 Grid Search Done")
    print(f"max_cost: {max_cost_l1}, transform matrix: {transform_temp}")
    step_trans = 0.01
    gridsize_trans = 0.04
    gridsize_rot = 0.5*np.pi/180
    step_rot = 0.1*np.pi/180
    max_cost_l2 = max_cost_l1
    transform_temp_2 = transform_temp
    transform = transform_temp
    curr_cost = 0
    x,y,z,r,p,h = transform[0] - gridsize_trans, transform[1]-gridsize_trans, transform[2] - gridsize_trans, transform[3] - gridsize_rot, transform[4] - gridsize_rot, transform[5] - gridsize_rot
    while(x <= transform[0] + gridsize_trans):
        while(y <= transform[1] + gridsize_trans):
            while(z <= transform[2] + gridsize_trans):
                while(r <= transform[3] + gridsize_rot):
                    while(p <= transform[4] + gridsize_rot):
                        while(h <= transform[5] + gridsize_rot):
                            i = 2
                            transform_temp_2 = [x, y, z, r, p, h]
                            transform_temp_2 = np.asarray(transform_temp_2)
                            curr_cost = calculate_cost(rpy_to_rotation_matrix(transform_temp_2[3], transform_temp_2[4], transform_temp_2[5]),transform_temp_2[:3], color_image, intensities, points_3d, i)
                            if curr_cost > max_cost_l2:
                                max_cost_l2 = curr_cost
                            h += step_rot
                        p += step_rot
                    r += step_rot
                z += step_trans
            y += step_trans
        x += step_trans
    print("Level 2 Done")
    print(f"max_cost: {max_cost_l2}, transform matrix: {transform_temp_2}")
    return transform
                            

def gradient_descent_search(transform):
    gamma_trans = 0.01
    gamma_rot = 0.001
    gamma_trans_U = 0.1
    gamma_trans_L = 0.001
    gamma_rot_U = 0.05
    gamma_rot_l = 0.0005
   
    prev_transform = transform

    delta_x, delta_y, delta_z = 0.01, 0.01, 0.01
    delta_r, delta_p, delta_h = np.deg2rad(0.1), np.deg2rad(0.1), np.deg2rad(0.1)
    
    delF_delX_,delF_delY_,delF_delZ_ = 0, 0, 0
    delF_delR_,delF_delP_,delF_delH_ = 0, 0, 0

    f_max = 0
    MAX_ITER = 300
    transform_max = [0,0,0,0,0,0]

    initial_cost_saved = False
    initial_cost = 0

    for i in range(1,MAX_ITER,1):
        transform = transform.flatten()
        
        f_prev = calculate_cost(rpy_to_rotation_matrix(transform[3], transform[4], transform[5]),transform[:3], image_grey, intensities, points_3d, i)
        # print("f_prev", f_prev)
        if initial_cost_saved == False:
            initial_cost = f_prev
            print("Initial Cost Value: ", initial_cost)
            initial_cost_saved = True

        if f_prev > f_max:
            f_max = f_prev

        x, y, z = transform[0], transform[1], transform[2]
        r, p, h = transform[3], transform[4], transform[5]

        delta = [0,0,0,0,0,0]
        delta = [x+delta_x, y, z, r, p, h]
        delta = np.asarray(delta, dtype = object)

        _f = calculate_cost(rpy_to_rotation_matrix(delta[3], delta[4], delta[5]),delta[:3], image_grey, intensities, points_3d, i+100)
        
        delF_delX = (_f - f_prev)/ delta_x

        delta = [x, y+delta_y, z, r, p, h]  
        delta = np.asarray(delta, dtype = object)
        
        _f = calculate_cost(rpy_to_rotation_matrix(delta[3], delta[4], delta[5]),delta[:3], image_grey, intensities, points_3d, i+200)
        
        delF_delY = (_f - f_prev)/ delta_y

        delta = [x, y, z+delta_z, r, p, h]
        delta = np.asarray(delta, dtype = object)
        
        _f = calculate_cost(rpy_to_rotation_matrix(delta[3], delta[4], delta[5]),delta[:3], image_grey, intensities, points_3d, i+300)
        
        delF_delZ = (_f - f_prev)/ delta_z

        delta = [x, y, z, r+delta_r, p, h]
        delta = np.asarray(delta, dtype = object)

        _f = calculate_cost(rpy_to_rotation_matrix(delta[3], delta[4], delta[5]),delta[:3], image_grey, intensities, points_3d,i+400)
        
        delF_delR = (_f - f_prev)/ delta_r
 
        delta = [x, y, z, r, p+delta_p, h]
        delta = np.asarray(delta, dtype = object)

        _f = calculate_cost(rpy_to_rotation_matrix(delta[3], delta[4], delta[5]),delta[:3], image_grey, intensities, points_3d, i+500)
        
        delF_delP = (_f - f_prev)/ delta_p

        delta = [x, y, z, r, p, h+delta_h]
        delta = np.asarray(delta, dtype = object)
        
        _f = calculate_cost(rpy_to_rotation_matrix(delta[3], delta[4], delta[5]),delta[:3], image_grey, intensities, points_3d, i+600)
        
        delF_delH = (_f - f_prev)/ delta_h
        


        norm_delF_deltrans = np.sqrt(delF_delX*delF_delX + delF_delY*delF_delY + delF_delZ * delF_delZ)
        norm_delF_delrot = np.sqrt(delF_delR*delF_delR + delF_delP*delF_delP + delF_delH * delF_delH)
 
        delF_delX /= norm_delF_deltrans
        delF_delY /= norm_delF_deltrans
        delF_delZ/= norm_delF_deltrans
        delF_delR/= norm_delF_delrot
        delF_delP/= norm_delF_delrot
        delF_delH/= norm_delF_delrot


        delta_trans = (transform[0] - prev_transform[0])*(transform[0] - prev_transform[0]) + (transform[1] - prev_transform[1])*(transform[1] - prev_transform[1])+(transform[2] - prev_transform[2])*(transform[2] - prev_transform[2])
        delta_rot = (transform[3] - prev_transform[3])*(transform[3] - prev_transform[3]) + (transform[4] - prev_transform[4])*(transform[4] - prev_transform[4])+(transform[5] - prev_transform[5])*(transform[5] - prev_transform[5])

        # get the scaling factors
        if delta_trans> 0:
            temp_deno_trans = (transform[0] - prev_transform[0])*(delF_delX - delF_delX_) + (transform[1] - prev_transform[1]) * (delF_delY - delF_delY_) + (transform[2] - prev_transform[2]) * (delF_delZ - delF_delZ_)
            temp_deno_trans = abs(temp_deno_trans)
            gamma_trans = delta_trans/temp_deno_trans
        
        else:
            gamma_trans = gamma_trans_U

        if delta_rot > 0:
            temp_deno_rot = (transform[3] - prev_transform[3])*(delF_delR - delF_delR_) + (transform[4] - prev_transform[4]) * (delF_delP - delF_delP_) + (transform[5] - prev_transform[5]) * (delF_delH - delF_delH_)
            temp_deno_rot = abs(temp_deno_rot)
            gamma_rot = delta_rot/temp_deno_rot
        
        else:
            gamma_rot = gamma_rot_U
        
        # Since we are looking at maxima
        if gamma_trans > gamma_trans_U:
            gamma_trans =  gamma_trans_U
        if gamma_trans < gamma_trans_L:
            gamma_trans = gamma_trans_L
        
        if gamma_rot > gamma_rot_U:
            gamma_rot = gamma_rot_U
        if gamma_rot < gamma_rot_l:
            gamma_rot = gamma_rot_l

        prev_transform = np.asarray(transform)
       
        transform[0] += gamma_trans*delF_delX
        transform[1] += gamma_trans*delF_delY
        transform[2] += gamma_trans*delF_delZ
        transform[3] += gamma_trans*delF_delR
        transform[4] += gamma_trans*delF_delP
        transform[5] += gamma_trans*delF_delH 

        transform = np.asarray(transform)
        #print("transform", transform)
        
        f_cur = calculate_cost(rpy_to_rotation_matrix(int(transform[3]), int(transform[4]), int(transform[5])),transform[:3], image_grey, intensities, points_3d, i+700)
        
        #if f_cur > f_max:
         #   transform_max = transform
          #  f_max = f_cur
        
        if f_cur < f_prev:
            # # print("fcur", f_cur, "f_prev", f_prev)
            transform[0] -= gamma_trans * delF_delX/2
            transform[1] -= gamma_trans * delF_delY/2
            transform[2] -= gamma_trans * delF_delZ/2
            transform[3] -= gamma_trans * delF_delR/2
            transform[4] -= gamma_trans * delF_delP/2
            transform[5] -= gamma_trans * delF_delH/2
    
            gamma_rot_U = gamma_rot_U/1.2
            gamma_rot_l = gamma_rot_l/1.2
            gamma_trans_L = gamma_trans_L/1.2
            gamma_trans_U = gamma_trans_U/1.2

            delta_x = delta_x/1.1
            delta_y = delta_y/1.1
            delta_z = delta_z/1.1
            delta_r = delta_r/1.1
            delta_p = delta_p/1.1
            delta_h = delta_h/1.1

            if delta_x < 0.0001:
           # print("converging....")
                break

        delF_delX_ = delF_delX
        delF_delY_ = delF_delY
        delF_delZ_ = delF_delZ
        delF_delR_ = delF_delR
        delF_delP_ = delF_delP
        delF_delH_ = delF_delH

        print("Iteration No.:", i)        
        print(f"X:{transform[0]} ; Y: {transform[1]} ; Z: {transform[2]} ; R: {transform[3]*180/3.14} ; P : {transform[4]*180/3.14} ; H: {transform[5]*180/3.14} ; COST: {f_cur}")
        
   # print(f"f_max{f_max}, transform_max: {transform_max}")
    return transform_max, initial_cost

params= {
    "num_bins": 256,
    "delta_trans":0.0001,
    "delta_rot_rad": 0.0017,
    "delta_step_factor": 0.5,
    "delta_thresh": 0.00001,
    "gamma_trans_U": 0.1,
    "gamma_trans_L": 0.0001,
    "gamma_rot_U": 0.5,
    "gamma_rot_L": 0.001,
    "gamma_step_factor": 1.05,
    "max_iter": 300,
    "x_min": 0.0,
    "x_max": 100.0,
    "y_min": -50.0,
    "y_max": 50.0,
    "z_min": -50.0,
    "z_max": 50.0,
    "filter_input_image": True,
    "filter_diameter": 15,
    "sigma_color": 75.0,
    "sigma_space": 75.0,
    "normalize_mi": True,
    "probability_estimator_type": 1,
    "use_bayes": False,
    "epsilon": 1e-7
}

initial_t = [0.0, 0.0, 0.0]  
initial_R = np.eye(3)  

def main():
    prev_transform = [0.1,0.1,0.1,0.1,0.1,0.1]
    np.asarray(prev_transform)
    r_mat = rotation_matrix_to_rpy(R_guess)
    transform = [T_guess[0], T_guess[1], T_guess[2], r_mat[0], r_mat[1], r_mat[2]]
    transform = np.asarray(transform, dtype=object)
    transform.flatten()
    #print("check1")
    #t = exhaustive_grid_search(transform)
    t, initial_cost = gradient_descent_search(transform)
    print("initial cost", initial_cost)
    print("OVER.")



main()


    

