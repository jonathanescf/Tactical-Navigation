import numpy as np
from src.autonomy.autonomy_utils import *
from time import time

class USV_Control:

    def __init__(self, specs):
        self.u_max = specs["u_max"]
        self.T_max = specs["T_max"]
        self.prop_lever = specs["prop_lever"]

        self.previous_eta_t_meas = 0.0
        self.previous_eta_err = np.zeros(3)
        self.integral_eta_err = np.zeros(3)

        self.previous_nu_t_meas = 0.0
        self.previous_nu_err = np.zeros(3)
        self.integral_nu_err = np.zeros(3)
    
    def controller(self, u_real:float, psi_real_rad:float)->None: # obsolete
        """
        For each USV_physic_step, this function computes a command and comunnicates it to the motors using the input.
        """

        delta_u =  self.u_des - u_real
        delta_psi_rad =  sawtooth(self.psi_des - psi_real_rad)


        #TODO! Faire une vraie etude pour trouver les bons gains, le tatonnement ne suffit pas!!!
        Kp_u = 20
        Kp_psi  = 250

        U_sum_feedforward = 150 * (self.u_des/self.u_max)

        U_sum_feedback = Kp_u * (delta_u / self.u_max) # FeedBack: closing the loop using current USV state (Proportionnal)
        U_diff_feedback = Kp_psi * (delta_psi_rad / np.pi) # FeedBack: closing the loop using current USV state (Proportionnal)

        U_sum = U_sum_feedforward + U_sum_feedback
        U_diff = U_diff_feedback

        U_diff = np.clip(U_diff, -255, 255)
        U_sum = np.clip(U_sum, - (255 - U_diff), (255 - U_diff))

        Ul  = U_sum - U_diff
        Ur  = U_sum + U_diff
        # Ul, Ur = self.debug_function(Ul, Ur)
        return Ul, Ur


    def debug_function(self, Ul, Ur):
        try :
            if self.debug_init == True:
                pass
        except:
            self.debug_init = False

        if not self.debug_init: 
             self.t0 = time()
             self.debug_init = True
        if (time() - self.t0)> 5:
            return Ul, Ur
        if (time() - self.t0)> 0:
            return 255, 255
        return Ul, Ur


    def cinematic_pid_controller(self, eta_hat, eta_des):
        """
        Computes the control input using a PID controller.
        """
        eta_err = np.array([eta_des[0] - eta_hat[0], 
                            eta_des[1] - eta_hat[1], 
                            sawtooth(eta_des[2] - eta_hat[2])])

        Kp = np.diag([1, 1, 10])
        Ki = np.diag([0.1, 0.1, 0.1])
        Kd = np.diag([0.5, 0.5, 5])

        dt = self.clock.now() - self.previous_eta_t_meas
        if dt <= 0:
            return np.zeros(3)
        else:
            self.integral_eta_err += eta_err * dt
            self.derivative_eta_err = (eta_err - self.previous_eta_err) / dt
        
        self.previous_eta_t_meas += dt
        self.previous_eta_err = eta_err

        eta_dot_des = Kp @ eta_err + Ki @ self.integral_eta_err + Kd @ self.derivative_eta_err
        nu_des = Rot(eta_hat[2]).T @ eta_dot_des
        
        return nu_des

    def dynamic_pid_controller(self, nu_hat, nu_des):
        """
        Computes the control input using a PID controller.
        """
        nu_err = nu_des - nu_hat

        Kp = np.diag([1, 1, 100])
        Ki = np.diag([0.1, 0.1, 0.1])
        Kd = np.diag([0.5, 0.5, 500])

        dt = self.clock.now() - self.previous_nu_t_meas
        if dt <= 0:
            return np.zeros(3)
        else:
            self.integral_nu_err += nu_err * dt
            self.derivative_nu_err = (nu_err - self.previous_nu_err) / dt

        self.previous_nu_t_meas += dt
        self.previous_nu_err = nu_err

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
                      [-1, 1],
                      [-self.prop_lever, self.prop_lever]])

        # Compute the thrust commands
        T_cmd = np.linalg.pinv(B) @ np.array([X_prop_des, Y_prop_des, N_prop_des])  #Moore penrose pseudo-inverse of B to solve for T_cmd is (B_t * B)^-1 * B_t 
        Tl_cmd = np.clip(T_cmd[0], -self.T_max, self.T_max)
        Tr_cmd = np.clip(T_cmd[1], -self.T_max, self.T_max)

        return Tl_cmd, Tr_cmd

    def motion_control(self, eta_hat, nu_hat, eta_des):
        """
        Computes the control input using a PID controller.
        """
        nu_des = self.cinematic_pid_controller(eta_hat, eta_des)
        T_prop_des = self.dynamic_pid_controller(nu_hat, nu_des)
        Tl_cmd, Tr_cmd = self.control_allocation(T_prop_des)

        Ul = Tl_cmd * self.T_max / 255
        Ur = Tr_cmd * self.T_max / 255

        return Ul, Ur







