import numpy as np
from typing import Dict
import matplotlib.pyplot as plt

class FootstepPlanner:
    """
    Generate swing and stance trajectories for left and right foot over a predefined horizon

    Parameters
    ----------
    rf_init: Initial right foot position [x, y, z]
    lf_init: Initial left foot position [x, y, z]
    n_steps: Number of steps to generate
    t_ss: Duration of single support phase (foot swing)
    t_ds: Duration of double support phase (both feet on ground)
    t_init: Initial double support duration before walking starts
    t_final: Final double support (stand) duration after walking ends
    stride_length: Step length along the x-axis
    dt: Time step for discretization
    foot_height: Maximum foot lift height during swing
    """
    def __init__(self, 
        rf_init: np.ndarray,
        lf_init: np.ndarray, 
        n_steps: int, 
        t_ss: float,
        t_ds: float,
        t_init: float,
        t_final: float,
        stride_length: float,
        dt: float,
        foot_height: float
    ):
        
        self.rf_init = np.array(rf_init)
        self.lf_init = np.array(lf_init)
        self.n_steps = n_steps
        self.t_ss = t_ss
        self.t_ds = t_ds
        self.t_init = t_init
        self.t_final = t_final
        self.stride_length = stride_length
        self.dt = dt 
        self.foot_height = foot_height

        self.total_time = (
            self.t_init + self.n_steps * (self.t_ss + self.t_ds) + (self.t_ss + self.t_final)
        )
        self.N = int(self.total_time / self.dt)
        self.time = np.arange(self.N) * self.dt

    def generate(self) -> Dict[str, np.ndarray]:
        lf_traj = np.ones((self.N, 3)) * self.lf_init
        rf_traj = np.ones((self.N, 3)) * self.rf_init
        phases = np.ones(self.N)

        self.step_targets = self._compute_step_targets()

        for step_idx in range(self.n_steps+1):
            if step_idx % 2 == 0:
                self._apply_swing_traj(
                    swing_traj = lf_traj,
                    stance_traj = rf_traj,
                    step_idx = step_idx,
                    swing_sign = -1.0,
                    phases = phases
                )
            else:
                self._apply_swing_traj(
                    swing_traj = rf_traj,
                    stance_traj = lf_traj,
                    step_idx = step_idx,
                    swing_sign = 1.0,
                    phases = phases
                )
        
        return {
            "time": self.time,
            "left_path": lf_traj,
            "right_path": rf_traj,
            "step_targets": self.step_targets,
            "phases": phases,
        }

    def _compute_step_targets(self) -> np.ndarray:
        targets = np.zeros((self.n_steps+2, 2))
        targets[0] = self.rf_init[0:2]

        for i in range(1, self.n_steps+1):
            sign = -1.0 if i%2 == 0 else 1.0
            y_offset = sign * abs(self.lf_init[1])
            x_offset = i * self.stride_length
            targets[i] = np.array([x_offset, y_offset])
        
        targets[-1] = targets[-2]
        targets[-1, 1] *= -1.0
        return targets
    
    def _apply_swing_traj(self, swing_traj: np.ndarray, stance_traj: np.ndarray, step_idx: int, swing_sign: float, phases: np.ndarray):
        t_start = self.t_init + step_idx * (self.t_ss + self.t_ds)
        t_end = t_start + self.t_ss
        mask = (self.time >= t_start) & (self.time < t_end)
        sub_time = self.time[mask] - t_start

        # z sinusoidal interpolation
        alpha = sub_time / self.t_ss
        theta = alpha * np.pi 
        swing_traj[mask, 2] += np.sin(theta) * self.foot_height
        phases[mask] = swing_sign

        # x linear interpolation
        if step_idx == 0:
            x_start = swing_traj[0, 0]
        else:
            x_start = self.step_targets[step_idx-1, 0]
        x_end = self.step_targets[step_idx+1, 0]
        swing_traj[mask, 0] = (1 - alpha) * x_start + alpha * x_end

        t_hold_start = t_end
        t_hold_mask = (self.time >= t_hold_start)
        swing_traj[t_hold_mask, 0] = x_end
    
    def summary(self):
        data = self.generate()
        print(f"Hi from Footstep Planner \n")
        print(f"Generated {self.n_steps} steps ({self.total_time:.2f}s total).")
        print(f"Stride length: {self.stride_length:.2f} m | Step height: {self.foot_height:.2f} m \n")
        print("Step targets (x, y):")
        for i, p in enumerate(data["step_targets"]):
            print(f"Step {i}: {p}")


class ZMPPlanner:
    """
    Generate a 2D ZMP reference trajectory from footstep targets.

    Parameters
    ----------
    time : Discretized time vector
    com_init : Initial COM position [x, y]
    foot_steps : Array of step landing positions [x, y]
    t_ss : Single support duration
    t_ds : Double support duration
    t_init : Initial transition (stand to walk)
    t_final : Final transition (walk to stop)
    """
    def __init__(self,
        time: np.ndarray,
        com_init: np.ndarray,
        foot_steps: np.ndarray,
        t_ss: float,
        t_ds: float,
        t_init: float,
        t_final: float
    ):
        self.time = time
        self.com_init = com_init
        self.foot_steps = np.array(foot_steps)
        self.t_ss = t_ss
        self.t_ds = t_ds
        self.t_init = t_init
        self.t_final = t_final
    
    def generate(self) -> Dict[str, np.ndarray]:
        T = len(self.time)
        zmp_ref = np.zeros((T, 2))

        mask = self.time < self.t_init
        alpha = self.time[mask] / self.t_init
        zmp_ref[mask] = (1 - alpha)[:, None] * self.com_init + alpha[:, None] * self.foot_steps[0]

        for i, (p_curr, p_next) in enumerate(zip(self.foot_steps[:-2], self.foot_steps[1:-1])):
            t_start = self.t_init + i * (self.t_ss + self.t_ds)

            mask_ss = (self.time >= t_start) & (self.time < t_start + self.t_ss)
            zmp_ref[mask_ss] = p_curr

            mask_ds = (self.time >= t_start + self.t_ss) & (self.time < t_start + self.t_ss + self.t_ds)
            alpha = (self.time[mask_ds] - (t_start + self.t_ss)) / self.t_ds
            zmp_ref[mask_ds] = (1 - alpha)[:, None] * p_curr + alpha[:, None] * p_next

        t_last = self.t_init + (len(self.foot_steps) - 2) * (self.t_ss + self.t_ds)
        mask_ss = (self.time >= t_last) & (self.time < t_last + self.t_ss)
        zmp_ref[mask_ss] = self.foot_steps[-2]

        mask_final = (self.time >= t_last + self.t_ss) & (self.time < t_last + self.t_ss + self.t_final)
        alpha = (self.time[mask_final] - (t_last + self.t_ss)) / self.t_final
        zmp_ref[mask_final] = (1 - alpha)[:, None] * self.foot_steps[-2] + alpha[:, None] * (self.foot_steps[-2] + self.foot_steps[-1]) / 2.0

        return {
            "time": self.time,
            "zmp_ref": zmp_ref
        }
    
    def summary(self):
        total_time = self.time[-1]
        print(f"Hi from ZMP Planner \n")
        print(f"  Total duration : {total_time:.2f} s")
        print(f"  Step count     : {len(self.foot_steps)-2}")
        print(f"  Single support : {self.t_ss:.2f} s | Double support : {self.t_ds:.2f} s")
        print(f"  Initial phase  : {self.t_init:.2f} s | Final phase : {self.t_final:.2f} s")

if __name__ == "__main__":
    planner = FootstepPlanner(
        rf_init=[0.0, -0.1, 0.0],
        lf_init=[0.0, +0.1, 0.0],
        n_steps=6,
        t_ss=0.5,
        t_ds=0.2,
        t_init=0.5,
        t_final=0.5,
        stride_length=0.25,
        dt=0.001,
        foot_height=0.05
    )
    planner.summary()
    result = planner.generate()
    print("\n")

    zmp = ZMPPlanner(
        time=result["time"],
        com_init=[0.0, 0.0],
        foot_steps=result["step_targets"],
        t_ss=planner.t_ss,
        t_ds=planner.t_ds,
        t_init=planner.t_init,
        t_final=planner.t_final
    )
    zmp.summary()
    traj = zmp.generate()
    
    plt.figure(figsize=(12, 8))
    plt.plot(traj["zmp_ref"][:, 0], traj["zmp_ref"][:, 1], 'r--', label="ZMP Trajectory")
    plt.scatter(result["step_targets"][:, 0], result["step_targets"][:, 1], label="Footsteps")
    plt.gca().set(xlabel="X [m]", ylabel="Y [m]", title="ZMP and Foot Trajectory")
    plt.legend()
    plt.axis("equal")
    plt.show()
    
