import numpy as np


def USV_physic_step(body, dt, p):
    """
    Computes the physics step of the USV.
    """
    if body.terrain.distance(body.x, body.y) < 0:
        print("WARNING: COLLISION WITH AN OBSTACLE")
        return

    # Thrust matrix at each dt the new (Tl, Tr) from (Ul, Ur)
    Tl_cmd, Tr_cmd = thrust_cmd(body.Ul, body.Ur, p)
    body.Tl = body.Tl + (Tl_cmd - body.Tl) * dt / p["tau_motors"]
    body.Tr = body.Tr + (Tr_cmd - body.Tr) * dt / p["tau_motors"]

    # Dynamics equations
    eta_dot, nu_dot, T_prop, T_hydro, F_corio = dynamics(body.eta, body.nu, body.Tl, body.Tr, p)

    # Update state
    body.Tl_cmd = Tl_cmd
    body.Tr_cmd = Tr_cmd
    body.eta += eta_dot * dt
    body.nu += nu_dot * dt
    body.eta_dot = eta_dot
    body.nu_dot = nu_dot
    body.T_prop = T_prop
    body.T_hydro = T_hydro
    body.F_corio = F_corio

def thrust_cmd(Ul, Ur, p):
    """
    Computes the thrust command from the motor command and the USV parameters.
    """
    if Ul > 0:
        Tl_cmd = p["T_max"] * Ul / 255
    else: 
        Tl_cmd = p["T_max"]/5 * Ul / 255

    if Ur > 0:
        Tr_cmd = p["T_max"] * Ur / 255
    else: 
        Tr_cmd = p["T_max"]/5 * Ur / 255

    return Tl_cmd, Tr_cmd

def dynamics(eta, nu, Tl, Tr, p):
    """
    Computes the dynamics of the USV.
    """
    # Thrust matrix
    X_prop = Tl + Tr
    Y_prop = 0
    N_prop = p["prop_lever"] * (Tr - Tl)
    T_prop = np.array([X_prop,
                       Y_prop,
                       N_prop])

    # Drag matrix
    X_hydro = - p["dl_u"] * nu[0] - p["dq_u"] * np.abs(nu[0]) * nu[0]
    Y_hydro = - p["dl_v"] * nu[1] - p["dq_v"] * np.abs(nu[1]) * nu[1]
    N_hydro = - p["dl_r"] * nu[2] - p["dq_r"] * np.abs(nu[2]) * nu[2]

    T_hydro = np.array([X_hydro,
                        Y_hydro,
                        N_hydro])

    # Coriolis matrix
    F_corio = np.array([-p["m_v"]*nu[1]*nu[2],
                        p["m_u"]*nu[0]*nu[2],
                        (p["m_v"]-p["m_u"])*nu[0]*nu[1]])

    # Mass/Inertia matrix ussing added mass (and Inertia)      
    M = np.diag([p["m_u"], p["m_v"], p["m_r"]])
    M_inv = np.linalg.inv(M)

    # Dynamics equations
    eta_dot = np.array([[np.cos(eta[2]), -np.sin(eta[2]), 0],
                        [np.sin(eta[2]),  np.cos(eta[2]), 0],
                        [0,               0,              1]]) @ nu

    nu_dot = M_inv @ (T_prop + T_hydro) #TODO! add back he F_corio with the right sign
    print("WARNING: CORIOLIS FORCE NOT IMPLEMENTED IN DYNAMICS")
    return eta_dot, nu_dot, T_prop, T_hydro, F_corio

def USV__physic_step_wo_dynamic(body, dt:float): 
        """
        Used to update the USV state using physics equations.
        K and L are arbitrary, further research should be conducted to make the physics more realistic
        """

        # modèle idéal : vitesse instantanée
        K = body.max_speed / 255
        L = 1
        u     =  K * (body.Ul + body.Ur) / 2
        omega = K * (body.Ur - body.Ul) / (2 * L)

        x_new = body.x + u * np.cos(body.psi_rad) * dt
        y_new = body.y + u * np.sin(body.psi_rad) * dt
        psi_rad_new = (body.psi_rad + omega * dt) % (2 * np.pi)

        eta_new = np.array([x_new, y_new, psi_rad_new])

        if body.terrain.distance(x_new, y_new) < 0:
            body.nu = np.zeros(3)
            body.nu_dot = np.zeros(3)
            print("WARNING: COLLISION WITH AN OBSTACLE")

        else:
            body.eta = eta_new