import mujoco
import numpy as np
from utils.helper import quat2matrix
from config.sim_config import SimConfig

class RobotModel:
    def __init__(self, config: SimConfig):
        self.config = config

        self.__robot_name       = self.config.robot.robot_name
        self.__robot_xml        = self.config.robot.robot_yaml
        self.__robot_ctrl_type  = self.config.robot.ctrl_type

        print(f"Make sure robot control input is {self.__robot_ctrl_type}")

        self.__model        = mujoco.MjModel.from_xml_path(self.__robot_xml)
        self.__data         = mujoco.MjData(self.__model)
        self.__key_id       = self.__model.key(config.robot.init_state).id

        self.__com_trunk_id =   self.__model.site(self.config.robot.com_name).id
        self.__ctrl_idx     =   {"left": [0, 1, 3], "right": [6, 7, 9]}
    
    def reset(self) -> None:
        print(f"Resetting Robot States to '{self.config.robot.init_state}' configuration")
        self.__model.opt.timestep = self.config.env.sim_dt
        mujoco.mj_resetDataKeyframe(self.__model, self.__data, self.__key_id)

    def put(self, ctrl: np.ndarray) -> None:
        ctrl_idx = np.concatenate(self.get_robot_ctrl_idx())
        self.__data.ctrl[ctrl_idx] = ctrl

    @property
    def model(self) -> mujoco.MjModel:
        return self.__model
    
    @property
    def data(self) -> mujoco.MjData:
        return self.__data
    
    def get_robot_name(self) -> str:
        return self.__robot_name
    
    def get_robot_home_pose_id(self) -> int:
        return self.__key_id
    
    def get_robot_ctrl_idx(self, as_type=list):
        if as_type is list:
            return list(self.__ctrl_idx.values())
        else:
            return self.__ctrl_idx
    
    def get_robot_body_mass(self) -> float:
        return self.__model.body_mass[self.__com_trunk_id]

    def get_robot_body_inertia(self) -> np.ndarray:
        return np.diag(self.__model.body_inertia[self.__com_trunk_id])

class RobotData:
    def __init__(self, model, data, config: SimConfig):
        self.config = config

        self.__model = model
        self.__data = data

        self.__init_indices()
    
    def __init_indices(self):
        self.__com_trunk_id                     =   self.__model.site(self.config.robot.com_name).id
        self.__com_quat_sensor_adr              =   self.__model.sensor(self.config.robot.sensors.com_quat).adr[0]
        self.__com_gyro_sensor_adr              =   self.__model.sensor(self.config.robot.sensors.com_gyro).adr[0]
        self.__com_linvel_base_sensor_adr       =   self.__model.sensor(self.config.robot.sensors.com_linvel_local).adr[0]
        self.__com_linvel_world_sensor_adr      =   self.__model.sensor(self.config.robot.sensors.com_linvel_global).adr[0]
        self.__com_angvel_world_sensor_adr      =   self.__model.sensor(self.config.robot.sensors.com_angvel_global).adr[0]
        self.__com_upvector_sensor_adr          =   self.__model.sensor(self.config.robot.sensors.com_upvector).adr[0]
        self.__com_forvector_sensor_adr         =   self.__model.sensor(self.config.robot.sensors.com_forvector).adr[0]

        self.__hip_body_ids                     =   [self.__model.body(name).id for name in self.config.robot.sensors.leg_hip]

        self.__feet_site_names                  =   ["left_foot", "right_foot"]
        self.__feet_site_ids                    =   [self.__model.site(name).id for name in self.__feet_site_names]
        self.__feet_upvector_adr                =   [self.__model.sensor(sensor).adr[0] for sensor in self.config.robot.sensors.feet_upvector]
        self.__feet_linvel_global_adr           =   [self.__model.sensor(sensor).adr[0] for sensor in self.config.robot.sensors.feet_linvel_global]
        self.__feet_linacc_global_adr           =   [self.__model.sensor(sensor).adr[0] for sensor in self.config.robot.sensors.feet_linacc_global]
        self.__feet_touch_sensor_adr            =   [self.__model.sensor(sensor).adr[0] for sensor in self.config.robot.sensors.feet_touch]

        self.__ctrl_idx                         =   {"left": [0, 1, 3], "right": [6, 7, 9]}
    
    def get(self):
        return {
            "com": {
                "pos": self.get_com_position_world(),
                "quat": self.get_com_quaternion(),
                "linvel_local": self.get_com_linvel_base(),
                "linvel_global": self.get_com_linvel_world(),
                "angvel": self.get_com_angvel_base(),
                "euler_rates": self.get_com_angvel_world(),
                "up": self.get_com_upvector(),
                "fwd": self.get_com_forvector()
            },
            "feet": {
                "pos": self.get_feet_position(frame="world"),
                "vel": self.get_feet_vel(),
                "contact": self.get_feet_contact(),
                "up": self.get_feet_upvector()
            },
            "joint": {
                "q": self.get_joint_angles_mujoco(specific=True),
                "dq": self.get_joint_velocity_mujoco(specific=True),
                "tau": self.get_motor_torques_mujoco(specific=True)
            }
        }

    # From Mujoco Data
    # qvel[0:3] gives the velocity in world frame <-> global framevel equivalent
    # qvel[3:6] gives angvel in body frame <-> gyro equivalent
    # xquat is different from qpos[3:7] and quaternion sensor, qpos[3:7] == quaternion sensor

    def get_com_position_world(self) -> np.ndarray:
        return self.__data.site_xpos[self.__com_trunk_id]
    
    def get_com_quaternion(self) -> np.ndarray:
        return self.__data.sensordata[self.__com_quat_sensor_adr: self.__com_quat_sensor_adr+4]

    def get_com_rotation(self) -> np.ndarray:
        return quat2matrix(self.get_com_quaternion())
              
    def get_motor_torques_mujoco(self, specific=True) -> np.ndarray:
        if specific:
            ctrl_idx = np.concatenate(list(self.__ctrl_idx.values()))
            return self.__data.ctrl[ctrl_idx]
        return self.__data.ctrl[:]
    
    def get_joint_angles_mujoco(self, specific=True) -> np.ndarray:
        if specific:
            ctrl_idx = np.concatenate(list(self.__ctrl_idx.values()))
            return self.__data.qpos[7+ctrl_idx]
        return self.__data.qpos[7:]
    
    def get_joint_velocity_mujoco(self, specific=True) -> np.ndarray:
        if specific:
            ctrl_idx = np.concatenate(list(self.__ctrl_idx.values()))
            return self.__data.qvel[6+ctrl_idx]
        return self.__data.qvel[6:]
                
    def get_com_linvel_world(self) -> np.ndarray:
        return self.__data.sensordata[self.__com_linvel_world_sensor_adr: self.__com_linvel_world_sensor_adr+3]
    
    def get_com_linvel_base(self) -> np.ndarray:
        return self.__data.sensordata[self.__com_linvel_base_sensor_adr: self.__com_linvel_base_sensor_adr+3]

    def get_com_angvel_world(self) -> np.ndarray:
        return self.__data.sensordata[self.__com_angvel_world_sensor_adr: self.__com_angvel_world_sensor_adr+3]

    def get_com_angvel_base(self) -> np.ndarray:
        return self.__data.sensordata[self.__com_gyro_sensor_adr: self.__com_gyro_sensor_adr+3]
    
    def get_com_upvector(self) -> np.ndarray:
        return self.__data.sensordata[self.__com_upvector_sensor_adr: self.__com_upvector_sensor_adr+3]

    def get_com_forvector(self) -> np.ndarray:
        return self.__data.sensordata[self.__com_forvector_sensor_adr: self.__com_forvector_sensor_adr+3]
    
    def get_hip_position(self, frame="base") -> dict:
        if frame == "world":
            return {self.__feet_site_names[idx]: self.__data.xpos[body_id] for idx, body_id in enumerate(self.__hip_body_ids)}
        elif frame == "base":
            R_base = self.get_com_rotation()
            base_pos = self.get_com_position_world()
            return {self.__feet_site_names[idx]: R_base.T @ (self.__data.xpos[body_id] - base_pos) for idx, body_id in enumerate(self.__hip_body_ids)}
        else:
            raise ValueError(f"Unknown frame: {frame}")
    
    def get_feet_position(self, frame="base") -> dict:
        if frame == "world":
            return {self.__feet_site_names[idx]: self.__data.site_xpos[site_id] for idx, site_id in enumerate(self.__feet_site_ids)}
        elif frame == "base":
            R_base = self.get_com_rotation()
            base_pos = self.get_com_position_world()
            return {self.__feet_site_names[idx]: R_base.T @ (self.__data.site_xpos[site_id] - base_pos) for idx, site_id in enumerate(self.__feet_site_ids)}
        else:
            raise ValueError(f"Unknown frame: {frame}")
    
    def get_feet_contact(self) -> dict:
        return {self.__feet_site_names[idx]: self.__data.sensordata[self.__feet_touch_sensor_adr[idx]] for idx in range(self.config.robot.num_legs)}

    def get_feet_vel(self) -> dict:
        return {self.__feet_site_names[idx]: self.__data.sensordata[self.__feet_linvel_global_adr[idx]: self.__feet_linvel_global_adr[idx]+3] for idx in range(self.config.robot.num_legs)}
    
    def get_feet_acc(self) -> dict:
        return {self.__feet_site_names[idx]: self.__data.sensordata[self.__feet_linacc_global_adr[idx]: self.__feet_linacc_global_adr[idx]+3] for idx in range(self.config.robot.num_legs)}

    def get_feet_upvector(self) -> dict:
        return {self.__feet_site_names[idx]: self.__data.sensordata[self.__feet_upvector_adr[idx]: self.__feet_upvector_adr[idx]+3] for idx in range(self.config.robot.num_legs)}
