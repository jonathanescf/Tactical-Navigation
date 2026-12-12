import numpy as np

#TODO: ajouter du bruit aux filtres pour les rendre plus réalistes
class fake_USV_ardu():
    def __init__(self, USV_body):
        """
        This class simulates the arduino motor driver. It takes the motor commands that would be sent to the arduino and updates the USV_body state accordingly. It serves as an intermediate between the navigation algorithms and the USV_body physics.
        """
        self.USV_body = USV_body
        self.T_cmd = 0
        self.alpha_cmd = 0

    
    def send_arduino_cmd_motor(self,Thrust_cmd:float,Steering_cmd:float)->None:    
        """
        sends the motor commands to the fake driver class to then simulate the USV_body movements.
        """
        self.T_cmd = Thrust_cmd
        self.USV_body.T_cmd = self.T_cmd

        self.alpha_cmd = np.clip(Steering_cmd, -np.radians(35), np.radians(35))
        self.USV_body.alpha_cmd = self.alpha_cmd

    def get_arduino_cmd_motor(self)->tuple[float,float]:
        """
        returns the the motor commands that would be sent to the arduino
        """
        return self.T_cmd, self.alpha_cmd
        


        


    

    
        


    