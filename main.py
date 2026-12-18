from src.orchestration.software import software
from src.orchestration.config import parameters
from src.orchestration.specs_for_autonomy import specs

path_a_star_scenario = "scenarios/a_star.toml"
path_a_star_complex_scenario = "scenarios/a_star_complex.toml"
path_a_star_very_complex_scenario = "scenarios/a_star_very_complex.toml"
path_direct_waypoints_scenario = "scenarios/direct_waypoints.toml"

mode_playback = "playback"
mode_headless = "headless"
mode_in_real_time = "in_real_time"
mode_on_log = "on_log"

def main():
    path_scenario = path_a_star_very_complex_scenario
    mode = mode_on_log
    tactical_nav = software(specs = specs, 
                            parameters = parameters, 
                            path_scenario = path_scenario, 
                            mode= mode, 
                            max_ticks=10000, 
                            recompute=True)


if __name__ == "__main__":
    main()
