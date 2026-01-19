import numpy as np
import cv2
from scipy.spatial.transform import Rotation as R
import open3d as o3d

R_guess_deg = np.array([30, 30, 30])
R_guess_rad = R_guess_deg * np.pi/180

# Intial guess for Translation. unit: meters
T_guess = np.array([1,1,1]).reshape((3, 1))

# Intrinsics matrix
camera_matrix = np.array([
    [500.0, 0, 320.0],
    [0, 500.0, 240.0],
    [0, 0, 1.0]
])

def rpy_to_rotation_matrix(r, p, y):
    r, p, y = np.array(r, dtype=float), np.array(p, dtype=float), np.array(y, dtype=float)
    print(r, p, y)
    matrix = R.from_euler('xyz', [r, p, y], degrees = False)
    return matrix.as_matrix()

def rotation_matrix_to_rpy(rotation_matrix):
    r = R.from_matrix(rotation_matrix)
    return r.as_euler('xyz', degrees=False)


R_guess = rpy_to_rotation_matrix(R_guess_rad[0], R_guess_rad[1], R_guess_rad[2])
print(R_guess)
def projection_matrix(R, T, camera_matrix):
    proj = np.zeros((3, 4))
    proj[:, :3] = R
    proj[:, 3] = T.flatten()

    proj_matrix = camera_matrix @ proj
    return proj_matrix

proj_matrix = projection_matrix(R_guess, T_guess, camera_matrix)
print(proj_matrix)

points_3d = np.array([
[1, 2, 3],
[0, -1, 5],
[-1, 1 , 4]
])

def project_3d_points_to_img(proj_matrix, points_3d):
    n = points_3d.shape[0]
    xyz1 = np.hstack((points_3d, np.ones((n, 1))))
    #print(xyz1)

    uvw = proj_matrix @ xyz1.T
    # print(uvw)
    for i in range(0, n, 1):
        # print("k", uvw[:,i])
        uvw[:,i] /= uvw[2, i]
        # print("l", uvw[2,i])
    uv_coords = uvw[:2, :].T

    return uv_coords

print(project_3d_points_to_img(proj_matrix, points_3d))


