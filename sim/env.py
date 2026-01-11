import mujoco
import numpy as np
import mujoco_viewer

from controller.planner import FootstepPlanner, ZMPPlanner
from config.sim_config import SimConfig
from robot.base_robot import RobotModel, RobotData

class SimulationEnv:
    def __init__(self, config: SimConfig):
        self.config = config

        self.robot_model = RobotModel(self.config)
        self.robot_data = RobotData(self.robot_model.model, self.robot_model.data, self.config)

        try:
            self.viewer = mujoco_viewer.MujocoViewer(
                    model=self.robot_model.model,
                    data=self.robot_model.data,
                    title="ZMP G1",
                    width=1200,
                    height=900
                )
            self.viewer_setup_done = True

        except Exception as e:
            print("Viewer not available")
            self.viewer = None
            self.viewer_setup_done = False
    
    def reset(self) -> None:
        self.robot_model.reset()
        self.reset_camera()
        mujoco.mj_forward(self.robot_model.model, self.robot_model.data)

        self.foot_planner = FootstepPlanner(
            rf_init=self.robot_data.get_feet_position(frame="world")["right_foot"],
            lf_init=self.robot_data.get_feet_position(frame="world")["left_foot"],
            n_steps=10,
            t_ss=0.6,
            t_ds=0.4,
            t_init=2.0,
            t_final=1.0,
            stride_length=0.2,
            dt=self.config.env.sim_dt,
            foot_height=0.05
        )
        self.foot_planner_result = self.foot_planner.generate()

        self.zmp_planner = ZMPPlanner(
            time=self.foot_planner_result["time"],
            com_init=self.robot_data.get_com_position_world()[:2],
            foot_steps=self.foot_planner_result["step_targets"],
            t_ss=self.foot_planner.t_ss,
            t_ds=self.foot_planner.t_ds,
            t_init=self.foot_planner.t_init,
            t_final=self.foot_planner.t_final
        )

        self.zmp_planner_result = self.zmp_planner.generate()

    def reset_camera(self) -> None:
        if self.viewer_setup_done:
            self.viewer.cam.distance    = self.config.viewer.distance
            self.viewer.cam.azimuth     = self.config.viewer.azimuth
            self.viewer.cam.elevation   = self.config.viewer.elevation
            self.viewer.cam.lookat      = np.array(self.config.viewer.lookat)

    def step(self, ctrl: np.ndarray = None) -> None:
        if ctrl is not None:
            self.robot_model.put(ctrl)
        mujoco.mj_step(self.robot_model.model, self.robot_model.data)
    
    def run(self, controller=None):
        while self.viewer_setup_done and self.viewer.is_alive:
            state = self.robot_data.get()

            if controller is not None:
                ctrl = controller.compute(state)
            else:
                ctrl = None

            self.step(ctrl)

            for i in range(len(self.foot_planner_result["step_targets"])):
                arr = np.array([self.foot_planner_result["step_targets"][i][0], self.foot_planner_result["step_targets"][i][1], 0.0])
                self.viewer.add_marker(
                                    pos=arr,
                                    size=np.array([0.02, 0.02, 0.02]),
                                    type=mujoco.mjtGeom.mjGEOM_SPHERE,
                                    rgba=[1, 0, 0, 0.7],
                                    label=""
                                )
                
            for i in range(0, len(self.foot_planner_result["left_path"]), 50):
                self.viewer.add_marker(
                                    pos=self.foot_planner_result["left_path"][i],
                                    size=np.array([0.01, 0.01, 0.01]),
                                    type=mujoco.mjtGeom.mjGEOM_SPHERE,
                                    rgba=[0, 1, 1, 0.7],
                                    label=""
                                )
            
            for i in range(0, len(self.foot_planner_result["right_path"]), 50):
                self.viewer.add_marker(
                                    pos=self.foot_planner_result["right_path"][i],
                                    size=np.array([0.01, 0.01, 0.01]),
                                    type=mujoco.mjtGeom.mjGEOM_SPHERE,
                                    rgba=[0, 1, 1, 0.7],
                                    label=""
                                )
            
            for i in range(0, len(self.zmp_planner_result["zmp_ref"]), 50):
                arr = np.array([self.zmp_planner_result["zmp_ref"][i][0], self.zmp_planner_result["zmp_ref"][i][1], 0.0])
                self.viewer.add_marker(
                                    pos=arr,
                                    size=np.array([0.01, 0.01, 0.01]),
                                    type=mujoco.mjtGeom.mjGEOM_SPHERE,
                                    rgba=[0, 1, 0, 0.7],
                                    label=""
                                )

            self.viewer.render()

        self.viewer.close()
