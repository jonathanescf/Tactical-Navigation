import numpy as np
from src.autonomy.autonomy_utils import *
from time import time

class USV_Control:

    def __init__(self, specs):
        self.u_max = specs["u_max"]
        self.T_max = specs["T_max"]
        self.prop_lever = specs["prop_lever"]
        
        self.eta_des = None
        self.nu_des = None
        self.T_prop_des = None

        # Cinematic PID controller variables
        self.previous_xy_t_meas = None
        self.previous_xy_err = np.zeros(2)
        self.derivative_xy_err = np.zeros(2)

        self.previous_psi_t_meas = None
        self.previous_psi_err = 0.0
        self.derivative_psi_err = 0.0

        self.previous_eta_t = 0.0
        self.integral_eta_err = np.zeros(3)

        # Dynamic PID controller variables
        self.previous_uv_t_meas = None
        self.previous_uv_err = np.zeros(2)
        self.derivative_uv_err = np.zeros(2)

        self.previous_r_t_meas = None
        self.previous_r_err = 0.0
        self.derivative_r_err = 0.0

        self.previous_nu_t = 0.0
        self.integral_nu_err = np.zeros(3)

    def cinematic_pid_controller(self, eta_hat, eta_des):
        """
        Computes the control input using a PID controller.
        """
        eta_err = np.array([eta_des[0] - eta_hat[0], 
                            eta_des[1] - eta_hat[1], 
                            sawtooth(eta_des[2] - eta_hat[2])])
        self.eta_des = eta_des
        Kp = np.diag([10, 10,10]) # 10, 10, 10
        Ki = np.diag([0, 0, 0])    # 0, 0, 0 
        Kd = np.diag([0, 0, 0])    # 0, 0, 0

        # derivative of x, y: only on a new GPS meassurement
        last_t_gps_meas = self.t_gps_meas
        if self.previous_xy_t_meas is None:
            self.previous_xy_t_meas = last_t_gps_meas
            self.previous_xy_err = eta_err[0:2]
        elif last_t_gps_meas > self.previous_xy_t_meas:
            dt = last_t_gps_meas - self.previous_xy_t_meas
            self.derivative_xy_err = (eta_err[0:2] - self.previous_xy_err) / dt
            self.previous_xy_t_meas = last_t_gps_meas
            self.previous_xy_err = eta_err[0:2]

        #derivative of psi: only on a new IMU meassurement
        last_t_imu_meas = self.t_imu_meas
        if self.previous_psi_t_meas is None:
            self.previous_psi_t_meas = last_t_imu_meas
            self.previous_psi_err = eta_err[2]
        elif last_t_imu_meas > self.previous_psi_t_meas:
            dt = last_t_imu_meas - self.previous_psi_t_meas
            self.derivative_psi_err = (sawtooth(eta_err[2] - self.previous_psi_err)) / dt
            self.previous_psi_t_meas = last_t_imu_meas
            self.previous_psi_err = eta_err[2]

        # On every tick
        dt = self.clock.now() - self.previous_eta_t
        self.integral_eta_err = np.clip(self.integral_eta_err + eta_err * dt, -1000, 1000) # anti windup. le coefficient doit etre change pour que l on pass epas au dessus de al saturation des moeturs
        self.derivative_eta_err = np.array([self.derivative_xy_err[0], 
                                                self.derivative_xy_err[1], 
                                                self.derivative_psi_err])
        self.previous_eta_t += dt

        eta_dot_des = Kp @ eta_err + Ki @ self.integral_eta_err + Kd @ self.derivative_eta_err
        nu_des = Rot(eta_hat[2]).T @ eta_dot_des
        nu_des = self.adapt(nu_des)
        
        self.nu_des = nu_des
        return nu_des

    def dynamic_pid_controller(self, nu_hat, nu_des):
        """
        Computes the control input using a PID controller.
        """
        nu_err = nu_des - nu_hat

        Kp = np.diag([1000, 0, 600]) # 1000, 0, 750
        Ki = np.diag([0, 0, 0])      # 0, 0, 0
        Kd = np.diag([0, 0, 1000])    # 0, 0, 900

        # derivative of u, v: only on a new GPS measurement
        last_t_gps_meas = self.t_gps_meas
        if self.previous_uv_t_meas is None:
            self.previous_uv_t_meas = last_t_gps_meas
            self.previous_uv_err = nu_err[0:2]
        elif last_t_gps_meas > self.previous_uv_t_meas:
            dt = last_t_gps_meas - self.previous_uv_t_meas
            self.derivative_uv_err = (nu_err[0:2] - self.previous_uv_err) / dt
            self.previous_uv_t_meas = last_t_gps_meas
            self.previous_uv_err = nu_err[0:2]

        # derivative of r: only on a new IMU measurement
        last_t_imu_meas = self.t_imu_meas
        if self.previous_r_t_meas is None:
            self.previous_r_t_meas = last_t_imu_meas
            self.previous_r_err = nu_err[2]
        elif last_t_imu_meas > self.previous_r_t_meas:
            dt = last_t_imu_meas - self.previous_r_t_meas
            self.derivative_r_err = (nu_err[2] - self.previous_r_err) / dt
            self.previous_r_t_meas = last_t_imu_meas
            self.previous_r_err = nu_err[2]

        # On every tick
        dt = self.clock.now() - self.previous_nu_t
        self.integral_nu_err = np.clip(self.integral_nu_err + nu_err * dt, -1000, 1000) # anti windup. le coefficient doit etre change pour que l on pass epas au dessus de al saturation des moeturs
        self.derivative_nu_err = np.array([self.derivative_uv_err[0],
                                        self.derivative_uv_err[1],
                                        self.derivative_r_err])
        self.previous_nu_t += dt

        T_prop_des = Kp @ nu_err + Ki @ self.integral_nu_err + Kd @ self.derivative_nu_err

        return T_prop_des

    def control_allocation(self, T_prop_des: np.ndarray):

        alpha_max = np.radians(35)

        B = np.array([
            [1.0, 0.0],
            [0.0, 0.0],
            [0.0, -self.prop_lever]
        ])

        Fx, Fy = np.linalg.pinv(B) @ T_prop_des
        
        alpha_cmd = np.arctan2(Fy, Fx)
        if abs(alpha_cmd) <= alpha_max:
            T_cmd = np.clip(np.hypot(Fx, Fy), 0.0, self.T_max)
        else:                                                   # on honore le moment demandé, pas l'avance
            alpha_cmd = np.sign(alpha_cmd) * alpha_max
            T_cmd = np.clip(abs(Fy) / np.sin(alpha_max), 0.0, self.T_max)
        
        # print(np.degrees(np.arctan2(Fy, Fx)))
        
        return T_cmd, alpha_cmd
 
    def motion_control(self, eta_hat, nu_hat, eta_des):
        """
        Computes the control input using a PID controller.
        """

        nu_des = self.cinematic_pid_controller(eta_hat, eta_des)
        T_prop_des = self.dynamic_pid_controller(nu_hat, nu_des)
        

        T_cmd, alpha_cmd = self.control_allocation(T_prop_des)
        return T_cmd, alpha_cmd
