from config.sim_config import SimConfig
from sim.env import SimulationEnv

if __name__ == "__main__":
    sim_config = SimConfig()
    sim = SimulationEnv(sim_config)

    sim.reset()
    sim.run(controller=None)