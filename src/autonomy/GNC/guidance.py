import numpy as np
from src.autonomy.autonomy_utils import *



class USV_Guidance:
    def __init__(self):
        self.u_cruise = 12.5

    def direct_waypoints(self, x_USV:float, y_USV:float, 
                               x_target:float, y_target:float)->float:
        """
        Does not take into account obstacle avoidance
        """      
        vector = np.array([x_target - x_USV, y_target - y_USV])
        desired_heading = vector_to_heading(vector)
        return desired_heading


    def adapt(self, nu_des):
        nu_des[0] = np.clip(nu_des[0], 0.5, self.u_cruise)
        nu_des[1] = 0.0 # cant compute v under actionned 
        nu_des[2] = nu_des[2] # no changes on this one
        return nu_des

    def get_desired_heading(self, x_USV, y_USV, 
                                  x_target, y_target):
        desired_heading = self.direct_waypoints(x_USV, y_USV, x_target, y_target)
        return desired_heading

       