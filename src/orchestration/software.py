import threading
import time
import numpy as np


from src.orchestration.builder import *
from src.graphics.graphical_interface import graphical_interface
from src.simulation.map.terrain import discrete_terrain
from src.autonomy.fleet_supervisor import supervisor
from src.simulation.simulator import simulator
from src.simulation.clock import clock


class software:
    def __init__(self, specs, parameters, path_scenario, headless=False, max_ticks=None):
        self.engine = engine(specs, parameters, path_scenario, publish = not headless)
        self.max_ticks = max_ticks
        self.trace=[]
        self.software_running = True

        if headless:
            self.run_headless()
        else: 
            self.run_gui()

    def run_headless(self):
        for i in range(self.max_ticks):
            self.engine.step()

    def run_gui(self):
        self.backend_loop = threading.Thread(target=self.loop, daemon=True)
        self.graphical_interface = graphical_interface(self.engine.parameters, 
                                                       lambda: self.engine.latest_static_snapshot,
                                                       lambda: self.engine.latest_dynamic_snapshot)
        self.backend_loop.start()
        self.graphical_interface.run()

    def loop(self):
        deadline = time.monotonic()
        while self.software_running:
            self.engine.step()
            deadline += self.engine.clock.dt
            delay = deadline - time.monotonic()
            time.sleep(max(0, delay))


class engine:
    def __init__(self,specs,  parameters, path_scenario, publish = False): 
        self.parameters = parameters  
        self.specs = specs 
        scenario = load_scenario(path_scenario)
        self.publish = publish
        self.latest_static_snapshot = None
        self.latest_dynamic_snapshot = None 

        # Create instances of the main classes
        self.clock = clock(self.parameters["dt"])
        self.terrain = build_terrain(scenario)
        self.discrete_terrain = discrete_terrain(self.terrain, resolution = 0.25)
        self.mission = build_mission(scenario)
        self.fleet = build_fleet(self.parameters, self.terrain)
        self.supervisor = supervisor(self.clock,
                                     self.specs,
                                     self.discrete_terrain.occupancy_grid, 
                                     self.discrete_terrain.resolution, 
                                     self.discrete_terrain.origin, 
                                     self.fleet.brains, 
                                     self.mission)
        self.simulator = simulator(self.fleet.bodies, 
                                   self.parameters)

        self._last_rt = None #for debug

        #initalizes all attribuites at t=0
        self.prime()



    def prime(self):
        self.fleet.update_sensor_step(0)
        if self.publish:
            self.latest_static_snapshot = self.static_snapshot()
            self.latest_dynamic_snapshot = self.dynamic_snapshot() 

    def step(self):
            self.fleet.update_sensor_step(self.clock.tick)
            self.supervisor.fulfill_mission_step()
            self.simulator.global_physic_step()
            self.clock.advance()
            if self.publish:
                self.latest_dynamic_snapshot = self.dynamic_snapshot() 
            
     
    def static_snapshot(self, grid_n: int = 250) -> dict:
        # --- Terrain : SDF échantillonnée une seule fois ---
        x0, x1, y0, y1 = self.terrain.bounds
        margin = max(self.terrain.base_size) + 10
        xs = np.linspace(x0 - margin, x1 + margin, grid_n)
        ys = np.linspace(y0 - margin, y1 + margin, grid_n)
        XX, YY = np.meshgrid(xs, ys)
        D = self.terrain.distance(XX, YY)

        # --- Costmap : la grille discrète vue par le planificateur ---
        world = self.supervisor.processed_world
        coords = world.coord_gridmap     # (H, W, 2) : coords[i, j] = (x, y) du centre de la cellule
        cost = world.cost_gridmap        # (H, W) uint8 dans [0, 255]
        res = world.low_res

        x_left, y_top = coords[0, 0]
        x_right, y_bottom = coords[-1, -1]

        return {
            "name": self.mission.get("name"),
            "bounds": list(self.terrain.bounds),
            "base_size": list(self.terrain.base_size),
            "arrival_radius": float(self.mission["arrival_radius"]),
            "waypoints": [{"id": i, "x": float(x), "y": float(y)}
                        for i, (x, y) in enumerate(self.mission["waypoints"], start=1)],
            "terrain_grid": {"x": xs.tolist(), "y": ys.tolist(), "d": D.tolist()},
            "costmap": {
                "res": float(res),
                "extent": [float(x_left - res / 2), float(x_right + res / 2),
                           float(y_bottom - res / 2), float(y_top + res / 2)],
                "cost": cost.tolist(),    # lignes de haut en bas
            },
        }

    def dynamic_snapshot(self) -> dict:
        # helpers locaux
        f = lambda x: None if x is None else float(x)
        xyn = lambda a: {"X": float(a[0]), "Y": float(a[1]), "N": float(a[2])}
        angle_err = lambda a, b: None if a is None or b is None else float(((a - b)+np.pi)%(2*np.pi)-np.pi)


        assets = []
        for asset_id, body in self.fleet.bodies.items():
            brain = self.fleet.brains[asset_id]
            s = body.get_full_state()

            x, y, psi = (float(a) for a in s["eta"])
            u, v, r = (float(a) for a in s["nu"])
            x_hat, y_hat, psi_hat, u_hat, v_hat, r_hat = brain.get_nav_state()
            u_des, psi_des = brain.u_des, brain.psi_des
            target = brain.ongoing_target_state
            has_pose = x_hat is not None and y_hat is not None

            sog = float(np.hypot(u, v))
            beta = float(np.arctan2(v, u)) if sog > 0.1 else 0.0
            T_max = self.parameters["USV_specs"]["T_max"]
            u_max = self.parameters["USV_specs"]["u_max"]

            assets.append({
                "id": asset_id,
                "type": self.fleet.dict_of_assets[asset_id].type,

                "truth": {
                    "pose": {"x": x, "y": y, "psi_rad": psi},
                    "speed": {"u": u, "v": v, "r": r},
                    "motor_commands": {"Ul": float(s["Ul"]), "Ur": float(s["Ur"])},
                    "Thrust": {"Tl": float(s["Tl"]), "Tr": float(s["Tr"])},
                },

                "belief": {
                    "estimated_pose": {"x": f(x_hat), "y": f(y_hat), "psi_rad": f(psi_hat)} if has_pose else None,
                    "estimated_speed": {"u_hat": f(u_hat), "v_hat": f(v_hat), "r_hat": f(r_hat)},
                    "desired_speed": f(u_des),
                    "desired_heading": f(psi_des),
                    "ongoing_target": None if target is None
                                    else {"x": float(target[0]), "y": float(target[1])},
                    "path": [{"x": float(p[0]), "y": float(p[1])} for p in brain.waypoints],
                    "path_index": int(brain.wp_index),
                },

                "debug": {
                    "kinematics": {
                        "sog": sog,
                        "beta": beta,
                        "cog": float(((psi + beta)+np.pi)%(2*np.pi)-np.pi),
                        "u_ratio": u / u_max,
                    },
                    "forces": {
                        "propulsion": xyn(s["T_prop"]),
                        "hydro": xyn(s["T_hydro"]),
                        "coriolis": xyn(s["F_corio"]),
                        "nu_dot": {"u_dot": float(s["nu_dot"][0]),
                                "v_dot": float(s["nu_dot"][1]),
                                "r_dot": float(s["nu_dot"][2])},
                    },
                    "actuators": {
                        "cmd": {"Ul": float(s["Ul"]), "Ur": float(s["Ur"])},
                        "thrust_cmd": {"Tl": float(s["Tl_cmd"]), "Tr": float(s["Tr_cmd"])},
                        "thrust": {"Tl": float(s["Tl"]), "Tr": float(s["Tr"])},
                        "cmd_saturated": bool(abs(s["Ul"]) >= 255 or abs(s["Ur"]) >= 255),
                        "thrust_saturated": bool(max(s["Tl"], s["Tr"]) >= 0.99 * T_max),
                    },
                    "environment": {
                        "clearance": float(self.terrain.distance(x, y)),
                    },
                    "errors": {
                        "pos": float(np.hypot(x_hat - x, y_hat - y)) if has_pose else None,
                        "psi": angle_err(psi_hat, psi),
                        "u": None if u_hat is None else float(u_hat - u),
                        "v": None if v_hat is None else float(v_hat - v),
                        "r": None if r_hat is None else float(r_hat - r),
                    },
                    "control": {
                        "u_err": None if u_des is None or u_hat is None else float(u_des - u_hat),
                        "psi_err": angle_err(psi_des, psi_hat),
                    },
                },
            })

        return {
            "k": float(self.clock.tick),
            "time": float(self.clock.t),
            "dt": float(self.clock.dt),
            "assets": assets,
        }