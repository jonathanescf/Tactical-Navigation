import numpy as np
from src.autonomy.autonomy_utils import *


class USV_Mission():

    def test(self)->None:
        """
        Simple test function to test if the USV moves in the simulation
        """
        Ul = 120
        Ur = 255
        print("Is the USV moving foward ?")
        self.ardu.send_arduino_cmd_motor(Ul, Ur)

    def cap_to(self, nav_state, psi_desired_deg:float, cmd_desired:float = 255)->None:
        """
        Sets the USV to a certain heading
        """
        x_USV, y_USV, psi_USV, u_USV, v_USV, r_USV = nav_state
        u_desired = cmd_desired * (self.max_speed/255)
        Ul, Ur = self.controller(u_USV, psi_USV, u_desired, np.radians(psi_desired_deg))
        return Ul, Ur
    
    def go_to_waypoint_step(self, nav_state, waypoint_state, 
                            interception_accuracy=0.1):

        x_USV, y_USV, psi_USV, u_USV, v_USV, r_USV = nav_state
        x_waypoint, y_waypoint = waypoint_state


        self.u_des = self.get_desired_speed(x_USV = x_USV, y_USV = y_USV, 
                                               x_target = x_waypoint, y_target = y_waypoint)
        
        self.psi_des = self.get_desired_heading(x_USV = x_USV, y_USV = y_USV, 
                                                   x_target = x_waypoint, y_target = y_waypoint)

        # Ul, Ur = self.controller(u_USV, psi_USV)
        eta_hat = np.array([self.x_hat, self.y_hat, self.psi_hat])
        nu_hat = np.array([self.u_hat, self.v_hat, self.r_hat])
        eta_des = np.array([x_waypoint, y_waypoint, self.psi_des])
        Ul, Ur = self.motion_control(eta_hat, nu_hat, eta_des)

        distance_to_waypoint = np.sqrt((x_waypoint - x_USV)**2 + (y_waypoint - y_USV)**2)

        if distance_to_waypoint > interception_accuracy:
            return Ul, Ur, False
        else:
            return Ul, Ur, True



    

    
