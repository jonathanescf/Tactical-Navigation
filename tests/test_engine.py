import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import time


def test_time(show_plots, sim_duration=10.0):
    from src.orchestration.software import engine
    from src.orchestration.specs_for_autonomy import specs
    from src.orchestration.config import parameters
    from src.orchestration.orchestration_utils import divisor
    from main import path_a_star_scenario

    dt = parameters["dt"]
    print(f"dt = {dt} s")
    print(f"GNSS : {parameters['gnss_freq']} Hz -> tous les {divisor(parameters['gnss_freq'], dt)} ticks")
    print(f"IMU  : {parameters['imu_freq']} Hz -> tous les {divisor(parameters['imu_freq'], dt)} ticks")

    assert parameters["gnss_freq"] <= 1/dt, "GNSS frequency is too high for the given dt"
    assert parameters["imu_freq"] <= 1/dt, "IMU frequency is too high for the given dt"

    eng = engine(specs, parameters, path_a_star_scenario)

    t0 = time.perf_counter()
    eng.step()  # 1er tick : génération du chemin A*, exclu de la mesure
    print(f"1er tick (A*) : {time.perf_counter() - t0:.3f} s")

    nb_ticks = round(sim_duration / dt)
    start = time.perf_counter()
    for _ in range(nb_ticks):
        eng.step()
    wall = time.perf_counter() - start

    per_tick = wall / nb_ticks
    print(f"{per_tick*1000:.3f} ms par tick (dt = {dt*1000:.3f} ms) -> temps réel {'OK' if per_tick < dt else 'TROP LENT'}")
    print(f"{sim_duration:.0f} s simulées calculées en {wall:.2f} s")

    if show_plots:
        print("No plots to show for this test.")


def test_determinism(n_ticks=5000, every=100):
    from src.orchestration.software import engine
    from src.orchestration.specs_for_autonomy import specs
    from src.orchestration.config import parameters

    def run():
        eng = engine(specs, parameters, "scenarios/a_star.toml")
        snaps = {}
        for k in range(1, n_ticks + 1):
            eng.step()
            if k % every == 0:
                snaps[k] = eng.dynamic_snapshot()
        return snaps

    run1, run2 = run(), run()
    print(f"{n_ticks * parameters['dt']:.0f} s simulées")

    for k in run1:
        assert run1[k] == run2[k], f"divergence au tick {k}"