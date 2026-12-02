import numpy as np
from src.autonomy.autonomy_utils import *



class USV_Guidance:
    def __init__(self):
        self.u_des = 0.0
        self.psi_des = 0.0


    def direct_waypoints(self, x_USV:float, y_USV:float, 
                               x_target:float, y_target:float)->float:
        """
        Does not take into account obstacle avoidance
        """      
        vector = np.array([x_target - x_USV, y_target - y_USV])
        desired_heading = vector_to_heading(vector)
        return desired_heading


    def get_desired_speed(self, x_USV:float, y_USV:float, 
                               x_target:float, y_target:float):
        vector = np.array([x_target - x_USV, y_target - y_USV])
        desired_heading = vector_to_heading(vector)

        delta_heading = desired_heading - self.get_heading()

        desired_speed = 0.75 *self.u_max 
        return desired_speed

    def get_desired_heading(self, x_USV, y_USV, 
                                  x_target, y_target):
        desired_heading = self.direct_waypoints(x_USV, y_USV, x_target, y_target)
        return desired_heading

       