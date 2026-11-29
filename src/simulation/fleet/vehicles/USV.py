import numpy as np
import threading 

from src.simulation.fleet.hardware.fake_USV_motor_driver import fake_USV_ardu
from src.simulation.fleet.hardware.fake_GPS_driver import fake_USV_gps
from src.simulation.fleet.hardware.fake_IMU_driver import fake_USV_imu

from src.autonomy.brain import USV_brain


class USV_body:
    def __init__(self, x0:float = None, y0:float = None, psi_rad0:float = 0, 
                 terrain=None):

        self.usv_lock = threading.Lock()
        self.max_speed = 25.8
        self.terrain = terrain

        # TODO! retirer j ai pas compris pk claude a fait de la d

        


        self.init_USV_state(x0, y0, psi_rad0)


    def init_USV_state(self, x0, y0, psi_rad0):
    
        self.Ul, self.Ur = 0, 0
        self.Tl, self. Tr = 0, 0
        self.Tl_cmd, self.Tr_cmd = 0, 0
        self.T_prop = np.zeros(3)
        self.T_hydro = np.zeros(3)
        self.F_corio = np.zeros(3)


        # absolute position in world frame in ENU
        if x0 is not None:
            self.eta = np.array([x0, y0, psi_rad0], dtype=float)
            self.eta_dot = np.zeros(3)
        else:
            self.eta = np.array([self.terrain.spawn[0],
                                self.terrain.spawn[1],
                                psi_rad0], dtype=float)
            self.eta_dot = np.zeros(3)
            

        # In the USV body frame
        self.nu = np.zeros(3) # [u, v, r]
        self.nu_dot = np.zeros(3)

        
    @property
    def u(self):            # u is SURGE: longitudinal speed
        return self.nu[0] 

    @property
    def v(self):            # v is SWAY: lateral speed
        return self.nu[1] 

    @property
    def r(self):            # r is YAW: rotaionnal speed around vertical axis
        return self.nu[2] 

    @property
    def x(self):            
        return self.eta[0] 

    @property
    def y(self):            
        return self.eta[1] 

    @property
    def psi_rad(self):   
        return self.eta[2] 

    def get_full_state(self) -> dict:
        with self.usv_lock:
            return {
                "eta": self.eta, "eta_dot": self.eta_dot, "nu": self.nu, "nu_dot": self.nu_dot,
                "Ul": self.Ul, "Ur": self.Ur, "Tl": self.Tl, "Tr": self.Tr,
                "Tl_cmd": self.Tl_cmd, "Tr_cmd": self.Tr_cmd,
                "T_prop": self.T_prop, "T_hydro": self.T_hydro,
                "F_corio": self.F_corio
            }

    def get_space_state(self):
        with self.usv_lock:
            return self.x, self.y, self.psi_rad, self.u, self.v, self.r, self.Ul, self.Ur, self.Tl, self.Tr
            
            