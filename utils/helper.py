import math
import numpy as np

def lerp_angle(a, b, t):
    delta = ((b - a + np.pi)%(2 * np.pi)) - np.pi
    return a + t * delta

def make_skewsym(r):
    rSkew = np.array([[0, -r[2], r[1]],
                      [r[2], 0, -r[0]],
                      [-r[1], r[0], 0]])
    return rSkew

def get_body_rotation(body_yaw, body_pitch):
    R_z = np.array([
        [np.cos(body_yaw) / np.cos(body_pitch), np.sin(body_yaw) / np.cos(body_pitch), 0],
        [-np.sin(body_yaw), np.cos(body_yaw), 0],
        [np.cos(body_yaw) * np.tan(body_pitch), np.sin(body_yaw) * np.tan(body_pitch), 1]
    ])
    # returns the transpose matrix
    return R_z

def eulerfromquat(quat: list):
    q = np.array(quat)
    phi = math.atan2(2 * (q[0] * q[1] + q[2] * q[3]), 1 - 2 * (q[1] ** 2 + q[2] ** 2))
    psi = math.atan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2))

    t2 = 2 * (q[0] * q[2] - q[3] * q[1])
    t2 = 1.0 if t2 > 1. else t2
    t2 = -1.0 if t2 < -1. else t2
    theta = math.asin(t2)
    return [phi, theta, psi]

def quat2matrix(quat):
    q = np.array(quat)

    r11 = q[0]**2 + q[1]**2 - q[2]**2 - q[3]**2
    r12 = 2 * (q[1] * q[2] - q[0] * q[3])
    r13 = 2 * (q[0] * q[2] + q[1] * q[3])
    r21 = 2 * (q[0] * q[3] + q[1] * q[2])
    r22 = q[0]**2 - q[1]**2 + q[2]**2 - q[3]**2
    r23 = 2 * (q[2] * q[3] - q[0] * q[1])
    r31 = 2 * (q[1] * q[3] - q[0] * q[2])
    r32 = 2 * (q[0] * q[1] + q[2] * q[3])
    r33 = q[0]**2 - q[1]**2 - q[2]**2 + q[3]**2
    rotation_matrix = np.array([
        [r11, r12, r13],
        [r21, r22, r23],
        [r31, r32, r33]
    ])
    return rotation_matrix