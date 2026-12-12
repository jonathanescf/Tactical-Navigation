import numpy as np
from src.simulation.physics.USV_dynamics import USV_physic_step, USV__physic_step_wo_dynamic


class simulator:
    def __init__(self, bodies, parameters):
        self.bodies = bodies
        self.parameters = parameters


    def global_physic_step(self):
        for body in self.bodies.values():
            # USV__physic_step_wo_dynamic(body, self.parameters["dt"])
            USV_physic_step(body, self.parameters["dt"], self.parameters["USV_specs"])