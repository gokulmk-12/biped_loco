import numpy as np
from .base_config import BaseConfig

class SimConfig(BaseConfig):
    class robot:
        robot_name: str     = "g1"
        robot_yaml: str     = "resource/g1.xml"
        num_legs:   int     = 2
        init_state: str     = "knees_bent"
        base_name:  str     = "pelvis"
        com_name:   str     = "imu_in_pelvis"
        ctrl_type:  str     = "joint_pos"
    
        class sensors:
            com_quat            = "orientation_pelvis"
            com_gyro            = "gyro_pelvis"
            com_accel_local     = "accelerometer_pelvis"
            com_linvel_local    = "local_linvel_pelvis"
            com_upvector        = "upvector_pelvis"
            com_forvector       = "forwardvector_pelvis"
            com_linpos_global   = "global_linpos_pelvis"
            com_linvel_global   = "global_linvel_pelvis"
            com_angvel_global   = "global_angvel_pelvis"
            leg_hip             = [f"{leg}_hip_roll_link" for leg in ["left", "right"]]
            feet_touch          = [f"{feet}_foot_touch" for feet in ["left", "right"]]
            feet_upvector       = [f"{feet}_foot_upvector" for feet in ["left", "right"]]
            feet_linvel_global  = [f"{feet}_foot_global_linvel" for feet in ["left", "right"]]
            feet_linacc_global  = [f"{feet}_foot_global_linacc" for feet in ["left", "right"]]

    class env:
        sim_dt  = 0.001
        gravity = -9.81

    class viewer:
        distance    = 1.96
        azimuth     = 126.3
        elevation   = -20.75
        lookat      = [0.12045566,-0.10051263,0.65132855]