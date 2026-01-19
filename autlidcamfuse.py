import numpy as np
import cv2
from scipy.spatial.transform import Rotation as R
import open3d as o3d

def read_image_and_pointcloud(image_path, pointcloud_path, intensities_path):
    # Read the image
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"Image not found at {image_path}")
    # print(f"Image loaded with shape: {image.shape}")
    # cv2.imshow("rgb image", image)

    # Read the point cloud
    point_cloud = o3d.io.read_point_cloud(pointcloud_path)
    if not point_cloud.has_points():
        raise ValueError(f"No points found in the point cloud at {pointcloud_path}")
    # print(f"Point cloud loaded with {len(point_cloud.points)} points.")

    # Convert the point cloud to a 2D NumPy array
    points = np.asarray(point_cloud.points)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("Point cloud is not in the expected shape of (N, 3)")
    # print(f"Points converted to 2D array with shape: {points.shape}")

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

    return image, points, intensities



R_guess = np.array([
    [0.0567296252189027,	-0.998369913124010,	0.00626627411464159],
    [0.0155195826292994,	-0.00539380052287719,	-0.999865015625075],
    [0.998268947817939,	0.0568192175648028,	0.0151882960791662]
])


R_guess = np.array([
[ 0.54030231,  0.70807342, -0.45464871],
 [ 0.0,          0.54030231,  0.84147098],
 [ 0.84147098, -0.45464871,  0.29192658]
])

# R_guess = np.array([
#     [0.0,	-0.0,	0.0],
#     [0.0,	-0.0,	-0.0],
#     [0.0,	0.0,	0.0]
# ])

# T_guess = np.array([ -0.188292646170387,	  0.125014154768137,	0.175874362409943]).reshape((3, 1))
T_guess = np.array([ -0.135,	  0.05,	0.105]).reshape((3, 1))
# R_guess = np.array([
#     [0.5,	0,	0],
#     [0,	0.7,	0],
#     [0,	0,	0.9]
# ])




camera_matrix = np.array([
    [1895.01355927112,	0,	734.530386477200],
    [0,	1888.15590675135,	510.848597427570],
    [0.000000, 0.000000, 1.000000]
])

dist_coeffs = np.array([-0.217147526793148,0.317290794986372, 0, 0, 0])

image_path = "/home/kavin/auto_cam_calibration/oiinh.jpg"
# image_path = "/home/kavin/Downloads/1.jpeg"
pointcloud_path = "/home/kavin/auto_cam_calibration/trial.pcd"
intensities_path = "/home/kavin/auto_cam_calibration/intensities.txt"
# image_2_path = "/home/kavin/Downloads/2.jpeg"
# image2 = cv2.imread(image_2_path)
# img2 = cv2.cvtColor(image2, cv2.COLOR_BGR2GRAY)

color_image, points_3d, intensities = read_image_and_pointcloud(image_path, pointcloud_path, intensities_path)

counter = 0

#I'll give the intensities lite. 
def process_data(R, T, color_image, points_3d, intensities, i):
    points_3d = np.asarray(points_3d)
    R = np.asarray(R)
    T = np.asarray(T)
    if points_3d.ndim != 2 or points_3d.shape[1] != 3:
        raise ValueError("points_3d must have a shape of (N, 3)")

    # Ensure R is a 3x3 matrix
    # print("RRR", R)
    R = np.asanyarray(R)
    if R.shape != (3, 3):
        raise ValueError("R must be a 3x3 rotation matrix")

# Ensure T is a 3x1 or 3-element vector
    T = np.asarray(T)
    if T.shape not in [(3,), (3, 1)]:
        raise ValueError("T must be a vector of shape (3,) or (3, 1)")

# Perform the transformation
    T = T.reshape(3, 1)  # Ensure T is (3, 1) for broadcasting
    points_camera = (R @ points_3d.T + T).T  # Result is (N, 3)
    a = 0
    # print("Entered process data")
    points_3d = np.asarray(points_3d)
    # print("Point3d", points_3d.shape)
    if color_image is None or points_3d is None:
        # print("returning nothing")
        return  # Wait until both data sources are available
    points_3d = np.asarray(points_3d)
    
    points_camera = (R @ points_3d.T + T).T
    valid_indices = points_camera[:, 2] > 0
    points_camera = points_camera[valid_indices]
    # print(intensities)
    intensities = np.asarray(intensities , dtype=float)
    intensities = intensities[valid_indices]
    points_2d = (camera_matrix @ points_camera.T).T
    points_2d[:, 0] /= points_2d[:, 2]
    points_2d[:, 1] /= points_2d[:, 2]
    intensity_image = np.zeros((color_image.shape[0], color_image.shape[1]), dtype=np.float32)
    image = color_image.copy()
    # print("inga vandhen")
    for pt, intensity in zip(points_2d, intensities):
        x, y = int(pt[0]), int(pt[1])
        if 0 <= x < image.shape[1] and 0 <= y < image.shape[0]:
            intensity_image[y, x] = max(intensity_image[y, x], intensity)  # Use max intensity for overlapping points
    intensity_image_normalized = (255 * (intensity_image / np.max(intensity_image))).astype(np.uint8)
    cv2.imwrite(f"/home/kavin/synthetics_imgs/{i}.png", intensity_image_normalized)
    return intensity_image_normalized
    

def rpy_to_rotation_matrix(r, p, y):
    # print(r, p, y)
    r, p, y = np.array(r, dtype=float), np.array(p, dtype=float), np.array(y, dtype=float)
    # r = r[0]
    # p = float(p[0])
    # y = float(y[0])
    # print(r, p, y)
    matrix = R.from_euler('xyz', [r, p, y], degrees = False)
    # print("333333333333333333333333333333333333333333333333333333####",matrix.as_matrix())
    return matrix.as_matrix()

def rotation_matrix_to_rpy(rotation_matrix):
    r = R.from_matrix(rotation_matrix)
    return r.as_euler('xyz', degrees=False)



def calculate_joint_histogram(R, T, color_image, intensities, points_3d, i):
    """
    Calculate mutual information between intensity and color images.

    Args:
        intensity_img (numpy.ndarray): Intensity image (grayscale).
        color_img (numpy.ndarray): Color image.

    Returns:
        float: Mutual information.
    """
    # print(color_image, points_3d, intensities)
    intensity_img = process_data(R, T, color_image, points_3d, intensities, i)
    # cv2.imshow("intensity_img", intensity_img)
    cv2.waitKey(1)
    # intensity_img = img2
    # Convert color image to grayscale
    grey_img = cv2.cvtColor(color_image, cv2.COLOR_BGR2GRAY)

    # Get image dimensions
    height, width = grey_img.shape

    # Define bins
    bins = 256  # 8-bit images

    # Initialize probability arrays and joint histogram
    prob_array1 = np.zeros(bins)
    prob_array2 = np.zeros(bins)
    joint_histogram = np.zeros((bins, bins))

    # Populate probabilities and joint histogram
    for y in range(height):
        for x in range(width):
            k1 = intensity_img[y, x]
            k2 = grey_img[y, x]
            prob_array1[k1] += 1
            prob_array2[k2] += 1
            joint_histogram[k2, k1] += 1

    # Normalize probability arrays
    total_pixels = height * width
    prob_array1 /= total_pixels
    prob_array2 /= total_pixels
    joint_histogram /= total_pixels

    # Ensure non-zero probabilities to avoid log(0) issues
    eps = 1e-10

    # Calculate entropy and mutual information
    hx = -np.sum(prob_array1 * np.log(prob_array1 + eps))  # H(X)
    hy = -np.sum(prob_array2 * np.log(prob_array2 + eps))  # H(Y)
    hxy = -np.sum(joint_histogram * np.log(joint_histogram + eps))  # H(X, Y)
    mutual_information = hx + hy - hxy
    print(f"MUTUAL INFO: {mutual_information}, Hx: {hx}, Hy: {hy}, Hxy: {hxy}")

    # Display results
    #print(f'H(X): {hx:.4f}, H(Y): {hy:.4f}, H(X,Y): {hxy:.4f}, MI: {mutual_information:.4f}')
    #R, T = optimize_transform(R_guess, T_guess, params)
    return mutual_information
    



# Clamp function
def clamp(value, min_val, max_val):
    return max(min_val, min(value, max_val))

# Exponential map for rotation matrix update (Rodrigues' formula)
def exp_map(rotation_vector):
    theta = np.linalg.norm(rotation_vector)
    if theta < 1e-8:
        return np.eye(3)  # Small rotation approximation
    axis = rotation_vector / theta
    skew = np.array([[0, -axis[2], axis[1]],
                     [axis[2], 0, -axis[0]],
                     [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(theta) * skew + (1 - np.cos(theta)) * (skew @ skew)


def step(prev_cost, transform, param):
    delta_transform_info = np.zeros_like(transform)
    delta_values = np.array([
        param['delta_trans'], param['delta_trans'], param['delta_trans'], 
        param['delta_rot_rad'], param['delta_rot_rad'], param['delta_rot_rad']
    ])

    for i in range(delta_values.size):
        cur_transform = np.copy(transform)
        cur_transform[i] += delta_values[i]
        cur_cost = calculate_joint_histogram( rpy_to_rotation_matrix(cur_transform[3], cur_transform[4], cur_transform[5]),cur_transform[:3], color_image, intensities, points_3d)
        delta_transform_info[i] = (cur_cost - prev_cost) / delta_values[i]

    # Normalize translation and rotation components
    delta_transform_info[:3] /= np.linalg.norm(delta_transform_info[:3]) if np.linalg.norm(delta_transform_info[:3]) > 0 else 1
    delta_transform_info[3:6] /= np.linalg.norm(delta_transform_info[3:6]) if np.linalg.norm(delta_transform_info[3:6]) > 0 else 1

    print(
        f"delta transform: x:{delta_transform_info[0]:.6f}, y:{delta_transform_info[1]:.6f}, z:{delta_transform_info[2]:.6f}, "
        f"r:{delta_transform_info[3]:.6f}, p:{delta_transform_info[4]:.6f}, y:{delta_transform_info[5]:.6f}"
    )
    return delta_transform_info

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
                            curr_cost = calculate_joint_histogram( rpy_to_rotation_matrix(transform_temp[3], transform_temp[4], transform_temp[5]),transform_temp[:3], color_image, intensities, points_3d, i)
                            if curr_cost > max_cost_l1:
                                max_cost_l1 = curr_cost
                                #transform = transform_temp
                            h += step_rot
                            print("hhhhhh")
                        p += step_rot
                        print("ppppp")
                    r += step_rot
                    print("rrrrr")
                z += step_trans
                print("zzzzz")
            y += step_trans
            print("yyyyy")
        x += step_trans
        print("xxxxx")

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
                            curr_cost = calculate_joint_histogram(rpy_to_rotation_matrix(transform_temp_2[3], transform_temp_2[4], transform_temp_2[5]),transform_temp_2[:3], color_image, intensities, points_3d, i)
                            if curr_cost > max_cost_l2:
                                max_cost_l2 = curr_cost
                                #transform = transform_temp_2
                            h += step_rot
                        p += step_rot
                    r += step_rot
                z += step_trans
            y += step_trans
        x += step_trans
    print("Level 2 Done")
    print(f"max_cost: {max_cost_l2}, transform matrix: {transform}")
    return transform
                            

def gradient_descent_search(transform, prev_transform):
    gamma_trans = 0.01
    gamma_rot = 0.001
    gamma_trans_U = 0.1
    gamma_trans_L = 0.001
    gamma_rot_U = 0.05
    gamma_rot_l = 0.0005
    delF_delX_,delF_delY_,delF_delZ_,delF_delR_,delF_delP_,delF_delH_ = 0,0,0,0,0,0
    counter = 0

    delta_x, delta_y, delta_z, delta_r, delta_p, delta_h = 0.01, 0.01, 0.01, 0.1*3.14/180, 0.1*3.14/180,0.1*3.14/180
    f_max = 0
    transform_max = [0,0,0,0,0,0]
    for i in range(1,251,1):
        transform = transform.flatten()
        print("Trfisnsd", transform)
        print()
        f_prev = calculate_joint_histogram(rpy_to_rotation_matrix(transform[3], transform[4], transform[5]),transform[:3], color_image, intensities, points_3d, i)
        if f_prev > f_max:
            f_max = f_prev
        x, y, z, r, p, h = transform[0], transform[1], transform[2], transform[3], transform[4], transform[5]
        delta = [0,0,0,0,0,0]
        delta = [x+delta_x, y, z, r, p, h]
        delta = np.asarray(delta)
        _f = calculate_joint_histogram(rpy_to_rotation_matrix(delta[3], delta[4], delta[5]),delta[:3], color_image, intensities, points_3d, i+100)
        delF_delX = (_f - f_prev)/ delta_x

        delta = [x, y+delta_y, z, r, p, h]
        delta = np.asarray(delta)
        _f = calculate_joint_histogram(rpy_to_rotation_matrix(delta[3], delta[4], delta[5]),delta[:3], color_image, intensities, points_3d, i+200)
        delF_delY = (_f - f_prev)/ delta_y
        # print("check2")
        delta = [x, y, z+delta_z, r, p, h]
        delta = np.asarray(delta)
        _f = calculate_joint_histogram(rpy_to_rotation_matrix(delta[3], delta[4], delta[5]),delta[:3], color_image, intensities, points_3d, i+300)
        delF_delZ = (_f - f_prev)/ delta_z

        # print("check3")
        delta = [x, y, z, r+delta_r, p, h]
        delta = np.asarray(delta)
        _f = calculate_joint_histogram(rpy_to_rotation_matrix(delta[3], delta[4], delta[5]),delta[:3], color_image, intensities, points_3d,i+400)
        delF_delR = (_f - f_prev)/ delta_r
 
        delta = [x, y, z, r, p+delta_p, h]
        delta = np.asarray(delta)
        _f = calculate_joint_histogram(rpy_to_rotation_matrix(delta[3], delta[4], delta[5]),delta[:3], color_image, intensities, points_3d, i+500)
        delF_delP = (_f - f_prev)/ delta_p
        # print("check 4")
        delta = [x, y, z, r, p, h+delta_h]
        delta = np.asarray(delta)
        _f = calculate_joint_histogram(rpy_to_rotation_matrix(delta[3], delta[4], delta[5]),delta[:3], color_image, intensities, points_3d, i+600)
        delF_delH = (_f - f_prev)/ delta_h
        
        print("**************************", delF_delX)
        # print("check 5")
        norm_delF_deltrans = np.sqrt(delF_delX*delF_delX + delF_delY*delF_delY + delF_delZ * delF_delZ)
        norm_delF_delrot = np.sqrt(delF_delR*delF_delR + delF_delP*delF_delP + delF_delH * delF_delH)
 
        delF_delX /= norm_delF_deltrans
        delF_delY /= norm_delF_deltrans
        delF_delZ/= norm_delF_deltrans
        delF_delR/= norm_delF_delrot
        delF_delP/= norm_delF_delrot
        delF_delH/= norm_delF_delrot

        print("******************", transform[0] - prev_transform[0])
        delta_trans = (transform[0] - prev_transform[0])*(transform[0] - prev_transform[0]) + (transform[1] - prev_transform[1])*(transform[1] - prev_transform[1])+(transform[2] - prev_transform[2])*(transform[2] - prev_transform[2])
        delta_rot = (transform[3] - prev_transform[3])*(transform[3] - prev_transform[3]) + (transform[4] - prev_transform[4])*(transform[4] - prev_transform[4])+(transform[5] - prev_transform[5])*(transform[5] - prev_transform[5])

        # print("check6")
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

        if gamma_trans > gamma_trans_U:
            gamma_trans - gamma_trans_U
        if gamma_trans < gamma_trans_L:
            gamma_trans = gamma_trans_L
        
        if gamma_rot > gamma_rot_U:
            gamma_rot = gamma_rot_U
        if gamma_rot < gamma_rot_l:
            gamma_rot = gamma_rot_l

        prev_transform = np.asarray(transform)
        print("check", gamma_trans*delF_delX)
        gamma_trans = clamp(gamma_trans, params['gamma_trans_L'], params['gamma_trans_U'])
        gamma_rot = clamp(gamma_rot, params['gamma_rot_L'], params['gamma_rot_U'])

        # transform = [0,0,0,0,0,0]
        transform[0] += gamma_trans*delF_delX
        transform[1] += gamma_trans*delF_delY
        transform[2] += gamma_trans*delF_delZ
        transform[3] += gamma_trans*delF_delR
        transform[4] += gamma_trans*delF_delP
        transform[5] += gamma_trans*delF_delH 
        transform = np.asarray(transform)
        # transform = np.transpose(transform)
        print("transform", transform)
        f_cur = calculate_joint_histogram(rpy_to_rotation_matrix(int(transform[3]), int(transform[4]), int(transform[5])),transform[:3], color_image, intensities, points_3d, i+700)
        if f_cur > f_max:
            transform_max = transform
            f_max = f_cur
        # print("check7")
        # if f_cur < f_prev:
        #     # print("am i here?")
        #     transform = [transform[0] - gamma_trans * delF_delX, transform[1] - gamma_trans * delF_delY, transform[2] - gamma_trans * delF_delZ, transform[3] - gamma_trans * delF_delR, transform[4] - gamma_trans * delF_delP, transform[5] - gamma_trans * delF_delH]
        #     transform = np.asarray(transform)
        #     # transform = np.transpose(transform)
        #     gamma_rot_U = gamma_rot_U/1.2
        #     gamma_rot_l = gamma_rot_l/1.2
        #     gamma_trans_L = gamma_trans_L/1.2
        #     gamma_trans_U = gamma_trans_U/1.2

        #     delta_x = delta_x/1.1
        #     delta_y = delta_y/1.1
        #     delta_z = delta_z/1.1
        #     delta_r = delta_r/1.1
        #     delta_p = delta_p/1.1
        #     delta_h = delta_h/1.1

        delF_delX_ = delF_delX
        delF_delY_ = delF_delY
        delF_delZ_ = delF_delZ
        delF_delR_ = delF_delR
        delF_delP_ = delF_delP
        delF_delH_ = delF_delH

        if delta_x < 0.0001:
            print("converging.... Victoryyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyy")
            break
                
        print(f"X:{transform[0]} ; Y: {transform[1]} ; Z: {transform[2]} ; R: {transform[3]} ; P : {transform[4]} ; H: {transform[5]} ; COST: {f_cur}")
        counter +=1
    print(f"f_max{f_max}, transform_max: {transform_max}")
    return transform_max




        # Optimization function
def optimize_transform(initial_t, initial_R, params):
    t_cur = np.array(initial_t)
    R_cur = rotation_matrix_to_rpy(initial_R)
    R_cur_mat = initial_R
    t_prev = t_cur.copy()
    R_prev = R_cur.copy()
    delta_t_prev = np.zeros(3)
    delta_R_prev = np.zeros(3)
    transform_cur = np.array([t_cur[0], t_cur[1], t_cur[2], R_cur[0], R_cur[1], R_cur[2]])


    for l in range(100):
        # Calculate current cost
        # print(R_cur_mat, t_cur)
        cost_prev = calculate_joint_histogram(R_cur_mat, t_cur, color_image, intensities, points_3d)
        delta_transform_info = step(cost_prev, transform_cur, params)
        delta_t_cur = delta_transform_info[:3]
        delta_R_cur = delta_transform_info[3:]

        t_cur = np.asarray(t_cur, dtype=np.float64)
        t_prev = np.asarray(t_prev, dtype=np.float64)
        delta_t_cur = np.asarray(delta_t_cur, dtype=np.float64)
        delta_t_prev = np.asarray(delta_t_prev, dtype=np.float64)
        delta_R_cur = np.asarray(delta_R_cur, dtype=np.float64)
        delta_R_prev = np.asarray(delta_R_prev, dtype=np.float64)
        # Compute step sizes
        # print("-----------------------------------------------------------", t_cur - t_prev)
        gamma_trans = (np.linalg.norm(t_cur - t_prev) ** 2 /
                       (np.dot(np.transpose(t_cur - t_prev), np.transpose(delta_t_cur - delta_t_prev)) + params['epsilon']))
        gamma_rot = (np.linalg.norm(delta_R_cur) ** 2 /
                     (np.dot(delta_R_cur, delta_R_prev) + params['epsilon']))

        # Clamp step sizes
        gamma_trans = clamp(gamma_trans, params['gamma_trans_L'], params['gamma_trans_U'])
        gamma_rot = clamp(gamma_rot, params['gamma_rot_L'], params['gamma_rot_U'])

        # Update transformations
        t_prev = t_cur.copy()
        #t_cur += gamma_trans * delta_t_cur
        # delta_t_cur = np.transpose(delta_t_cur)
        for j in range(0,3,1):
            # print(t_cur, delta_t_cur)
            t_cur[j] += gamma_trans * delta_t_cur[j]

        R_prev = R_cur.copy()
        R_cur = R_cur @ exp_map(gamma_rot * delta_R_cur)
        R_cur_mat = rpy_to_rotation_matrix(R_cur[0], R_cur[1], R_cur[2])

        R_cur = np.asarray(R_cur)
        t_cur = np.asarray(t_cur)
        R_cur_mat = np.asarray(R_cur_mat)
        # print("R_cur_mat", R_cur_mat)

        # Calculate new cost
        cost_cur = calculate_joint_histogram(R_cur_mat, t_cur, color_image, intensities, points_3d)
        print("333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333", l)
        # If cost increases, revert and reduce step sizes
        if cost_cur >= cost_prev:
            t_cur = t_prev.copy()
            R_cur = R_prev.copy()
            params['delta_trans'] /= params['delta_step_factor']
            params['gamma_trans_U'] /= params['gamma_step_factor']
            params['gamma_trans_L'] /= params['gamma_step_factor']
            params['gamma_rot_U'] /= params['gamma_step_factor']
            params['gamma_rot_L'] /= params['gamma_step_factor']

        # Check convergence
        if (np.linalg.norm(delta_t_cur) + np.linalg.norm(delta_R_cur) < params['delta_thresh']):
            break

        delta_t_prev = delta_t_cur
        delta_R_prev = delta_R_cur

        # Print optimization status
        print(f"Iter {l}: t = {t_cur}, R = {R_cur}, Cost = {cost_prev}, "
              f"gamma_trans = {gamma_trans}, gamma_rot = {gamma_rot}")
        

    return t_cur, R_cur





params= {
    "num_bins": 256,
    "delta_trans":0.0001,
    "delta_rot_rad": 0.0017,
    "delta_step_factor": 0.5,
    "delta_thresh": 0.00001,
    "gamma_trans_U": 0.001,
    "gamma_trans_L": 0.0001,
    "gamma_rot_U": 0.05,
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

# Initial translation and rotation
initial_t = [0.0, 0.0, 0.0]  # Translation vector
initial_R = np.eye(3)  # Rotation matrix

def main():
    # print(T_guess)
    # t, r = optimize_transform(T_guess, R_guess, params)
    prev_transform = [0.1,0.1,0.1,0.1,0.1,0.1]
    np.asarray(prev_transform)
    r_mat = rotation_matrix_to_rpy(R_guess)
    # r_mat = [0,0,0]
    # r_mat = np.asarray(r_mat)
    transform = [T_guess[0], T_guess[1], T_guess[2], r_mat[0], r_mat[1], r_mat[2]]
    transform = np.asarray(transform)
    transform.flatten()
    print("check1")
    t = gradient_descent_search(transform,prev_transform)
    #t = exhaustive_grid_search(transform)
    #print(t, rpy_to_rotation_matrix(r[0], r[1], r[2]))
    print("OVER.")



main()


    

