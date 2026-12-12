import numpy as np

# Reference point for lat/lon to x y conversion (currently Paris, can be changed to any other location)
LAT0 = 48.8566
LON0 = 2.3522
METER_PER_DEG_LAT = 111320.0
METER_PER_DEG_LON = 111320.0 * np.cos(np.radians(LAT0))


# ───────────── USV specs: inputs only ─────────────
USV_inputs = {
    # general specs
    "m": 500,             # kg
    "length": 4,          # m  (Fn = 2.14 à 15 m/s)
    "width": 1.5,         # m  (L/B = 3.6)
    "u_max": 10,          # m/s

    # propulsion
    "T_max": 3000,         # N/moteur -> 2*T_max = 1000 N ≈ résistance à 15 m/s
    "tau_motors": 0.5,   # s, moteurs plus petits donc plus réactifs
    "tau_steering": 0.1,
    "prop_lever": 1.5,   # m (< B/2 = 0.7)

    # masses ajoutées
    "added_u_ratio": 0.05,
    "added_v_ratio": 0.60,
    "added_r_ratio": 0.80,

    # surge
    "dl_u": 10,           # N·s/m (≈ 15 % de la traînée à u_max)

    # sway (strip theory, tirant d'eau effectif ≈ 0.15 m)
    "dl_v": 310,
    "dq_v": 425,

    # yaw : dl_v·L²/12 et dq_v·L³/32
    "dl_r": 646,
    "dq_r": 1660,
}


# ───────────── USV specs: derived values (never edit by hand) ─────────────
def derive_USV_specs(specs: dict) -> dict:
    s = dict(specs)

    s["Iz"] = s["m"] * (s["length"]**2 + s["width"]**2) / 12 #Rectangle shape approximation
    s["m_u"] = s["m"] * (1 + s["added_u_ratio"])
    s["m_v"] = s["m"] * (1 + s["added_v_ratio"])
    s["m_r"] = s["Iz"] * (1 + s["added_r_ratio"])

    s["dq_u"] = (2 * s["T_max"] - s["dl_u"] * s["u_max"]) / s["u_max"]**2

    return s


parameters = {
    "render_fps": 24,
    "dt": 0.01,
    "dx": 0.1,
    "dy": 0.1,
    "gnss_freq": 5, 
    "imu_freq": 20,
    "nb_of_USVs": 1,
    "USV_specs": derive_USV_specs(USV_inputs),
}