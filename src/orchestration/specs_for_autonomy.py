# src/orchestration/specs_for_autonomy.py
from src.orchestration.config import parameters, LAT0, LON0

_u = parameters["USV_specs"]

specs = {
    # géométrie / limites connues du constructeur
    "mass":        _u["m"],
    "length":      _u["length"],
    "width":       _u["width"],
    "u_max":       _u["u_max"],
    "T_max":       _u["T_max"],
    "prop_lever":  _u["prop_lever"],
    "tau_motors":  _u["tau_motors"],
    "cmd_max":     255,                # interface Arduino
    # capteurs
    "gnss_freq":   parameters["gnss_freq"],
    "imu_freq":    parameters["imu_freq"],
    # référentiel
    "lat0": LAT0,
    "lon0": LON0,
}