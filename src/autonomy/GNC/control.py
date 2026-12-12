import numpy as np
from src.autonomy.autonomy_utils import *
from time import time

class USV_Control:

    def __init__(self, specs):
        self.u_max = specs["u_max"]
        self.T_max = specs["T_max"]
        self.prop_lever = specs["prop_lever"]
        self.last_t_reset = 0.0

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

        Kp = np.diag([5, 1, 200])
        Ki = np.diag([0.1, 0.1, 0.1])
        Kd = np.diag([0.5, 0.5, 50])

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
        self.integral_eta_err = np.clip(self.integral_eta_err + eta_err * dt, -1000, 1000)
        self.derivative_eta_err = np.array([self.derivative_xy_err[0], 
                                                self.derivative_xy_err[1], 
                                                self.derivative_psi_err])
        self.previous_eta_t += dt

        eta_dot_des = Kp @ eta_err + Ki @ self.integral_eta_err + Kd @ self.derivative_eta_err
        nu_des = Rot(eta_hat[2]).T @ eta_dot_des
        
        nu_des = self.adapt(nu_des)
        
        return nu_des

    def dynamic_pid_controller(self, nu_hat, nu_des):
        """
        Computes the control input using a PID controller.
        """
        nu_err = nu_des - nu_hat

        Kp = np.diag([10, 1, 100])
        Ki = np.diag([0.1, 0.1, 0.1])
        Kd = np.diag([0.5, 0.5, 25])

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
        self.integral_nu_err = np.clip(self.integral_nu_err + nu_err * dt, -1000, 1000)
        self.derivative_nu_err = np.array([self.derivative_uv_err[0],
                                        self.derivative_uv_err[1],
                                        self.derivative_r_err])
        self.previous_nu_t += dt

        T_prop_des = Kp @ nu_err + Ki @ self.integral_nu_err + Kd @ self.derivative_nu_err

        return T_prop_des

    def control_allocation(self, T_prop_des:np.ndarray):
        """
        Computes the thrust commands for the USV.
        """
        # Thrust matrix
        X_prop_des = T_prop_des[0]
        Y_prop_des = T_prop_des[1]
        N_prop_des = T_prop_des[2]

        # Allocation matrix
        B = np.array([[1, 1],
                      [0, 0],
                      [-self.prop_lever, self.prop_lever]])

        # Compute the thrust commands
        T_cmd = np.linalg.pinv(B) @ np.array([X_prop_des, Y_prop_des, N_prop_des])  #Moore penrose pseudo-inverse of B to solve for T_cmd is (B_t * B)^-1 * B_t 
        
        T_cmd -= max(np.max(T_cmd) - self.T_max, 0.0)
        T_cmd += max(-self.T_max - np.min(T_cmd), 0.0)
        
        Tl_cmd = np.clip(T_cmd[0], -self.T_max, self.T_max)
        Tr_cmd = np.clip(T_cmd[1], -self.T_max, self.T_max)

        return Tl_cmd, Tr_cmd

    def motion_control(self, eta_hat, nu_hat, eta_des):
        """
        Computes the control input using a PID controller.
        """

        if self.clock.now() - self.last_t_reset > 15:
            self.reset_params()
            self.last_t_reset = self.clock.now()

        nu_des = self.cinematic_pid_controller(eta_hat, eta_des)
        T_prop_des = self.dynamic_pid_controller(nu_hat, nu_des)
        Tl_cmd, Tr_cmd = self.control_allocation(T_prop_des)

        if Tl_cmd >= 0:
            Ul = Tl_cmd * 255 / self.T_max
        else:
            Ul = 5 *Tl_cmd * 255 / self.T_max # negative thrust means more power from motor beccause less efficient bckward

        if Tr_cmd >= 0:
            Ur = Tr_cmd * 255 / self.T_max
        else:
            Ur = 5 *Tr_cmd * 255 / self.T_max # negative thrust means more power from motor beccause less efficient bckward

        return Ul, Ur

    def reset_params(self):
        self.previous_xy_t_meas = None
        self.previous_xy_err = np.zeros(2)
        self.derivative_xy_err = np.zeros(2)

        self.previous_psi_t_meas = None
        self.previous_psi_err = 0.0
        self.derivative_psi_err = 0.0

        self.previous_eta_t = self.clock.now()
        self.integral_eta_err = np.zeros(3)

        self.previous_uv_t_meas = None
        self.previous_uv_err = np.zeros(2)
        self.derivative_uv_err = np.zeros(2)

        self.previous_r_t_meas = None
        self.previous_r_err = 0.0
        self.derivative_r_err = 0.0

        self.previous_nu_t = self.clock.now()
        self.integral_nu_err = np.zeros(3)

