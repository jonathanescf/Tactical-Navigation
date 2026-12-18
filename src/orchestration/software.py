import threading
import time
import numpy as np
import atexit
import json
from datetime import datetime
from pathlib import Path
import shutil


from src.orchestration.builder import *
from src.graphics.graphical_interface import graphical_interface
from src.simulation.map.terrain import discrete_terrain
from src.autonomy.fleet_supervisor import supervisor
from src.simulation.simulator import simulator
from src.simulation.clock import clock


class software:
    def __init__(self, 
                 specs, 
                 parameters, 
                 path_scenario, 
                 mode = "in_real_time",  # "in_real_time", "headless", "playback" 
                 max_ticks=None,
                 recompute = False):
        self.specs = specs
        self.parameters = parameters
        self.mode = mode
        self.path_scenario = path_scenario
        self.recompute = recompute
        self.max_ticks = max_ticks
        self.engine = None
        self.software_running = True

        if mode == "headless":
            self.engine = engine(self.specs, self.parameters, self.path_scenario, save_log=True)
            self.run_headless()
        elif mode == "in_real_time":
            self.engine = engine(self.specs, self.parameters, self.path_scenario, save_log=False) 
            self.run_in_real_time()
        elif mode == "playback":
            self.engine = engine(self.specs, self.parameters, self.path_scenario, save_log=True)
            self.run_playback()
        elif mode == "on_log":
            self.engine = engine(self.specs, self.parameters, self.path_scenario, save_log=False)
            self.run_on_log()

    def run_headless(self):
        for _ in range(self.max_ticks):
            self.engine.step()
        self.engine.recorder.close()

    def run_in_real_time(self):
        self.backend_loop = threading.Thread(target=self.loop_real_time, daemon=True)
        self.graphical_interface = graphical_interface(self.engine.parameters, 
                                                       lambda: self.engine.latest_static_snapshot,
                                                       lambda: self.engine.latest_dynamic_snapshot)
        self.backend_loop.start()
        self.graphical_interface.run()
        
    def run_playback(self):
        self.run_headless()
        print("launching the GUI")
        self.graphical_interface = graphical_interface(self.engine.parameters, 
                                                               lambda: self.engine.latest_static_snapshot,
                                                               lambda: self.engine.latest_dynamic_snapshot,
                                                               from_csv = True)
        self.graphical_interface.run()
    
    def run_on_log(self):
        print("launching the GUI")
        self.graphical_interface = graphical_interface(self.engine.parameters, 
                                                               lambda: self.engine.latest_static_snapshot,
                                                               lambda: self.engine.latest_dynamic_snapshot,
                                                               from_csv = True)
        self.graphical_interface.run()   

    def loop_real_time(self):
        deadline = time.monotonic()
        while self.software_running:
            self.engine.step()
            deadline += self.engine.clock.dt
            delay = deadline - time.monotonic()
            time.sleep(max(0, delay))
    


class engine:
    def __init__(self, specs,  parameters, path_scenario, save_log=False): 
        self.parameters = parameters  
        self.specs = specs 
        scenario = load_scenario(path_scenario)
        self.trace = []
        self.latest_static_snapshot = None
        self.latest_dynamic_snapshot = None
        self.recorder = recorder(save_log, log_hz= 20)

        # Create instances of the main classes
        self.clock = clock(self.parameters["dt"])
        self.terrain = build_terrain(scenario)
        self.discrete_terrain = discrete_terrain(self.terrain, resolution = 0.25)
        self.mission = build_mission(scenario)
        self.fleet = build_fleet(self.parameters, self.specs, self.terrain, self.clock)
        self.supervisor = supervisor(self.clock,
                                     self.specs,
                                     self.discrete_terrain.occupancy_grid, 
                                     self.discrete_terrain.resolution, 
                                     self.discrete_terrain.origin, 
                                     self.fleet.brains, 
                                     self.mission)
        self.simulator = simulator(self.fleet.bodies, 
                                   self.parameters)

        #initalizes all attribuites at t=0
        self.prime()


    def prime(self):
        self.fleet.update_sensor_step(0)
        self.latest_static_snapshot = self.static_snapshot()
        self.latest_dynamic_snapshot = self.dynamic_snapshot() 
        self.recorder.update_recording(self.latest_static_snapshot, 
                                           self.latest_dynamic_snapshot) 

    def step(self):
            self.fleet.update_sensor_step(self.clock.tick)
            self.supervisor.fulfill_mission_step()
            self.simulator.global_physic_step()
            self.clock.advance()
            self.latest_dynamic_snapshot = self.dynamic_snapshot()
            self.recorder.update_recording(None, 
                                            self.latest_dynamic_snapshot) 
          
    def static_snapshot(self, grid_n: int = 250) -> dict:
        x0, x1, y0, y1 = self.terrain.bounds
        margin = max(self.terrain.base_size) + 10
        xs = np.linspace(x0 - margin, x1 + margin, grid_n)
        ys = np.linspace(y0 - margin, y1 + margin, grid_n)
        XX, YY = np.meshgrid(xs, ys)
        D = self.terrain.distance(XX, YY)

        world = self.supervisor.processed_world
        coords, cost, res = world.coord_gridmap, world.cost_gridmap, world.low_res
        x_left, y_top = coords[0, 0]
        x_right, y_bottom = coords[-1, -1]

        spec = self.parameters["USV_specs"]

        return {
            "name": self.mission.get("name"),   # inchangé : toujours None (name est à la racine du TOML)
            "bounds": list(self.terrain.bounds),
            "base_size": list(self.terrain.base_size),
            "arrival_radius": float(self.mission["arrival_radius"]),
            "waypoints": [{"id": i, "x": float(x), "y": float(y)}
                        for i, (x, y) in enumerate(self.mission["waypoints"], start=1)],
            "vehicle": {
                "length": float(spec["length"]),
                "width": float(spec["width"]),
                "T_max": float(spec["T_max"]),
                "alpha_max": float(spec.get("alpha_max", np.radians(35))),
                "prop_lever": float(spec["prop_lever"]),
            },
            "terrain_grid": {"x": xs.tolist(), "y": ys.tolist(), "d": D.tolist()},
            "costmap": {
                "res": float(res),
                "extent": [float(x_left - res / 2), float(x_right + res / 2),
                        float(y_bottom - res / 2), float(y_top + res / 2)],
                "cost": cost.tolist(),          # lignes de haut en bas
            },
        }
    
    def dynamic_snapshot(self) -> dict:
        opt   = lambda x: None if x is None else float(x)
        wrap  = lambda a: (a + np.pi) % (2 * np.pi) - np.pi
        diff  = lambda a, b: None if a is None or b is None else float(a - b)
        adiff = lambda a, b: None if a is None or b is None else float(wrap(a - b))
        xyn   = lambda a: None if a is None else {"X": float(a[0]), "Y": float(a[1]), "N": float(a[2])}

        spec = self.parameters["USV_specs"]
        T_max, u_max = spec["T_max"], spec["u_max"]
        a_max = spec.get("alpha_max", np.radians(35))
        plan_cache = self.__dict__.setdefault("_plan_cache", {})   # asset_id -> {"ref", "version", "path"}

        assets = []
        for asset_id, sysm in self.fleet.dict_of_assets.items():
            body, brain = sysm.usv_body, sysm.usv_brain
            s = body.get_full_state()

            x, y, psi = (float(a) for a in s["eta"])
            u, v, r   = (float(a) for a in s["nu"])
            T, alpha  = float(s["T"]), float(s["alpha"])
            T_cmd, a_cmd = float(s["T_cmd"]), float(s["alpha_cmd"])
            x_h, y_h, psi_h, u_h, v_h, r_h = brain.get_nav_state()
            has_pose = x_h is not None and y_h is not None

            # eta_des reconstruit comme dans go_to_waypoint_step : [x_wp, y_wp, psi_des]
            tgt = brain.ongoing_target_state
            eta_des = (None if tgt is None or brain.psi_des is None else
                    {"x": float(tgt[0]), "y": float(tgt[1]), "psi_rad": float(brain.psi_des)})
            psi_des = None if eta_des is None else eta_des["psi_rad"]
            nu_des = None    # non exposé par le brain (variable locale de motion_control)
            tau_des = None   # idem
            u_des = None if nu_des is None else nu_des["u"]

            # plan : le chemin n'est reconstruit que si brain.waypoints est un nouvel objet
            plan = plan_cache.get(asset_id)
            if plan is None or plan["ref"] is not brain.waypoints:
                plan = {"ref": brain.waypoints,
                        "version": 1 if plan is None else plan["version"] + 1,
                        "path": [{"x": float(p[0]), "y": float(p[1])} for p in brain.waypoints]}
                plan_cache[asset_id] = plan

            sog  = float(np.hypot(u, v))
            beta = float(np.arctan2(v, u)) if sog > 0.1 else 0.0

            assets.append({
                "id": asset_id,
                "type": sysm.type,

                "truth": {
                    "pose":     {"x": x, "y": y, "psi_rad": psi},
                    "speed":    {"u": u, "v": v, "r": r},
                    "actuator": {"T": T, "alpha": alpha},
                },

                "belief": {
                    "estimated_pose": ({"x": opt(x_h), "y": opt(y_h), "psi_rad": opt(psi_h)}
                                    if has_pose else None),
                    "estimated_speed": {"u_hat": opt(u_h), "v_hat": opt(v_h), "r_hat": opt(r_h)},
                    "command": {"T": T_cmd, "alpha": a_cmd},
                    "control": {"eta_des": eta_des, "nu_des": nu_des, "tau_des": tau_des},
                    "desired_heading": psi_des,
                    "ongoing_target": None if tgt is None else {"x": float(tgt[0]), "y": float(tgt[1])},
                    "path_index": int(brain.wp_index),
                },

                # path : MÊME liste réutilisée tant que version ne change pas (pas de copie par tick)
                "plan": {"version": plan["version"], "length": len(plan["path"]), "path": plan["path"]},

                "debug": {
                    "kinematics": {"sog": sog, "beta": beta,
                                "cog": float(wrap(psi + beta)), "u_ratio": u / u_max},
                    "forces": {
                        "propulsion": xyn(s["T_prop"]),
                        "hydro":      xyn(s["T_hydro"]),
                        "coriolis":   xyn(s["F_corio"]),
                        "nu_dot": {"u_dot": float(s["nu_dot"][0]),
                                "v_dot": float(s["nu_dot"][1]),
                                "r_dot": float(s["nu_dot"][2])},
                    },
                    "actuators": {
                        "T_err": float(T - T_cmd),
                        "alpha_err": float(alpha - a_cmd),
                        "T_saturated": bool(T_cmd >= 0.99 * T_max),
                        "alpha_saturated": bool(abs(a_cmd) >= 0.99 * a_max),
                        "T_max": float(T_max),
                        "alpha_max": float(a_max),
                    },
                    "environment": {"clearance": float(self.terrain.distance(x, y))},
                    "errors": {
                        "pos": float(np.hypot(x_h - x, y_h - y)) if has_pose else None,
                        "psi": adiff(psi_h, psi),
                        "u": diff(u_h, u), "v": diff(v_h, v), "r": diff(r_h, r),
                    },
                    "control": {"u_err": diff(u_des, u_h), "psi_err": adiff(psi_des, psi_h)},
                },
            })

        return {"k": int(self.clock.tick), "time": float(self.clock.t),
                "dt": float(self.clock.dt), "assets": assets}
        
        

class recorder:
    RUNS_DIR = Path(__file__).resolve().parents[2] / "log"   # racine du workspace

    def __init__(self, save_log=False, log_hz=20):
        self.save_log = save_log
        self.log_hz = log_hz
        self.run_dir = None
        self._file = None
        self._every_n = None            # calculé au 1er snapshot, à partir de dt
        self._path_versions = {}        # asset_id -> dernière version de plan écrite
        self._last_snap = None
        self._last_written_k = None
        self._last_flush = time.monotonic()
        if self.save_log:
            try:
                self.init_recording()
            except Exception as e:      # on désactive, mais on le DIT
                print(f"[recorder] enregistrement désactivé : {e!r}")
                self.save_log = False

    def init_recording(self):
        self.run_dir = self.RUNS_DIR / "temp"
        if self.run_dir.exists():
            shutil.rmtree(self.run_dir)             # écrase l'ancien run (static.npz compris)
        self.run_dir.mkdir(parents=True)
        self._file = open(self.run_dir / "dynamic.jsonl", "w", encoding="utf-8")
        atexit.register(self.close)

    def update_recording(self, static_snapshot=None, dynamic_snapshot=None):
        if self._file is None or not self.save_log:
            return
        if static_snapshot is not None:
            self._write_static(static_snapshot)
        if dynamic_snapshot is not None:
            self._write_dynamic(dynamic_snapshot)

    def close(self):
        if self._file is None:          # idempotent
            return
        if self._last_snap is not None and self._last_snap["k"] != self._last_written_k:
            self._write_snap(self._last_snap)
        self._file.flush()
        self._file.close()
        self._file = None

    # ------------------------------------------------------------------ interne
    def _write_static(self, s):
        np.savez_compressed(self.run_dir / "static.npz",
                            xs=np.asarray(s["terrain_grid"]["x"]),
                            ys=np.asarray(s["terrain_grid"]["y"]),
                            d=np.asarray(s["terrain_grid"]["d"], dtype=np.float32),
                            cost=np.asarray(s["costmap"]["cost"], dtype=np.uint8),
                            extent=np.asarray(s["costmap"]["extent"]),
                            bounds=np.asarray(s["bounds"]))

    def _write_dynamic(self, snap):
        self._last_snap = snap
        if self._every_n is None:
            self._every_n = max(1, round(1 / (self.log_hz * snap["dt"])))

        for a in snap["assets"]:        # le path n'est écrit que quand sa version change
            plan = a["plan"]
            if self._path_versions.get(a["id"]) != plan["version"]:
                self._path_versions[a["id"]] = plan["version"]
                self._write({"type": "path", "k": snap["k"], "asset": a["id"],
                             "version": plan["version"], "path": plan["path"]})

        if snap["k"] % self._every_n == 0:
            self._write_snap(snap)

        if time.monotonic() - self._last_flush > 1.0:
            self._file.flush()
            self._last_flush = time.monotonic()

    def _write_snap(self, snap):
        light = {**snap, "assets": [
            {**a, "plan": {k: v for k, v in a["plan"].items() if k != "path"}}
            for a in snap["assets"]]}
        self._write({"type": "snap", **light})
        self._last_written_k = snap["k"]

    def _write(self, obj):
        self._file.write(json.dumps(obj, default=self._to_json, separators=(",", ":")) + "\n")

    @staticmethod
    def _to_json(o):
        if isinstance(o, np.generic):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
        raise TypeError(f"non sérialisable : {type(o)}")