import json
import multiprocessing as mp
import queue
import time
from collections import deque
from pathlib import Path
from types import SimpleNamespace
from typing import Callable
from src.orchestration.config import parameters
import matplotlib
matplotlib.use("QtAgg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.artist import Artist
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Polygon, Rectangle, Wedge
from matplotlib.ticker import MaxNLocator
from matplotlib.widgets import Button

# =====================================================================
#  CONFIGURATION DES FENÊTRES
# =====================================================================
SEPARATE_PANEL = True    # True  : le panneau est dans une 2e fenêtre, pilotée par un 2e PROCESSUS
                         #         (la carte n'est plus jamais ralentie par le rendu du panneau)
                         # False : tout dans une seule fenêtre (blitting de la carte + panneau à PANEL_FPS)
AUTO_PLACE_WINDOWS = True   # en mode séparé : place les 2 fenêtres côte à côte (Qt)
WINDOW_TITLEBAR_PX = 40     # marge retranchée à la hauteur de l'écran (barre de titre des fenêtres)
IPC_QUEUE_MAX = 256         # taille max de la file carte -> panneau (au-delà, les snapshots sont abandonnés)

# ---- Cadences de rendu ----
RENDER_FPS_DEFAULT = 60       # cadence de la carte (surchargeable par parameters["render_fps"])
PANEL_FPS = 5                 # panneau, fenêtre unique (le rendu complet fait saccader la carte)
PANEL_FPS_SEPARATE = 40       # panneau, mode séparé (n'affecte plus la carte : tu peux monter plus haut)
                              # surchargeable par parameters["panel_fps"]

ARROW_LEN = parameters["USV_specs"]["length"]
EST_ARROW_LEN = 4.0
DES_ARROW_LEN = 12.0     # longueur de la flèche de cap désiré sur la carte (m)
TRAIL_LEN = 2000
BUTTON_H = 0.032         # hauteur (fraction de la fenêtre) de la rangée boutons / horloge au-dessus de la carte
LEGEND_H = 0.085         # hauteur (fraction de la fenêtre) de la légende sous la carte
LEGEND_HIDDEN_ALPHA = 0.3   # opacité d'une entrée de légende dont les artistes sont masqués
LEGEND_PICK_RADIUS = 6      # rayon de clic (points) sur les symboles de la légende

# ---- Replay : lecture d'un run enregistré ----
LOG_DIR = Path(__file__).resolve().parents[2] / "log"   # même dossier que recorder.RUNS_DIR (software.py)
TRANSPORT_H = 0.045      # hauteur réservée sous la légende pour la barre de lecture
TRANSPORT_AXIS_H = 0.030 # hauteur de l'axe de la barre
META_KEYS = ("name", "waypoints", "vehicle", "base_size", "arrival_radius")
SPEEDS = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0)
SEEK_STEP = 5.0          # flèches gauche / droite (s)
# zones horizontales de la barre, en coordonnées de l'axe
PLAY_ZONE = (0.005, 0.082)
BAR_ZONE = (0.102, 0.545)
SPEED_X0, SPEED_STEP, SPEED_W = 0.762, 0.0395, 0.036

# ---- Options d'interface ----
FULLSCREEN = False        # plein écran à l'ouverture ('f' pour basculer ensuite) ; fenêtre unique seulement
SIDE_WIDTH = 1.75        # largeur du panneau latéral relative à la carte (qui vaut 2.0)
RADIO_X = 0.42           # début (fraction de la largeur du panneau) de la zone des boutons radio dans l'en-tête
THRUST_UNIT = "N"        # unité affichée pour la poussée
# Signe de la composante Coriolis dans la force totale. forces.coriolis est le terme Cν du côté GAUCHE de
# M·ν̇ + Cν + Dν = τ et n'est pas encore appliqué dans la physique : signe à basculer à la main plus tard.
CORIOLIS_SIGN = +1.0
SHOW_NU_TAU_DES = False  # nu_des / tau_des ne sont pas exposés par le brain : passer à True quand ils le seront
SPEED_MAX = 5.0          # échelle initiale de la jauge / du graphe de vitesse, en m/s (s'élargit toute seule)
SPEED_TOL = 0.25         # écart |v - consigne| (m/s) en dessous duquel l'écart s'affiche en "OK"
HISTORY_S = 30.0         # fenêtre glissante des mini-graphes temporels, en secondes
BAR_HEADROOM = 1.25      # marge au-dessus des barres pour afficher les valeurs
HEADING_KEY = "desired_heading"     # clé (dans belief) du cap désiré (rad, repère monde)
HEADING_TOL_DEG = 5.0               # écart de cap (°) en dessous duquel il s'affiche en "OK"
V_TOL = 0.25             # écart |v_des - v̂| (m/s) en dessous duquel il s'affiche en "OK"
R_TOL_DEG = 5.0          # écart |r_des - r̂| (°/s) en dessous duquel il s'affiche en "OK"
TAU_TOL_FRAC = 0.10      # écart τ réalisé - désiré toléré : fraction de T_max (X) ou T_max·prop_lever (N)
ETA_DIFF_TOL = 0.1       # distance (m) entre η_des et la cible au-delà de laquelle η_des est marqué sur la carte
MS_TO_KN = 1.0 / 0.514444

# ---- Vue de suivi ----
FOLLOW_W0 = 80.0         # largeur de vue (m) à l'activation du suivi
ZOOM_STEP = 1.4          # facteur appliqué par clic sur + / −
ZOOM_MIN_W = 30.0        # largeur de vue minimale (m) ; > 2 × DES_ARROW_LEN pour garder la flèche de cap visible

# ---- Carte en mode SIM DEBUG (USV centré, sans carte ni A*) ----
DEBUG_W0 = 30.0          # largeur de vue (m) à l'activation du mode SIM DEBUG
DEBUG_MIN_W = 6.0        # largeur de vue minimale (m) en SIM DEBUG (zoom +/−)
DEBUG_ARROW_FRAC = 0.19  # longueur d'une flèche « pleine échelle », en fraction de la plus petite dimension de la vue
DEBUG_ARC_SWEEP = float(np.radians(120.0))   # balayage d'un arc de rotation à pleine échelle
DEBUG_PEAK_DECAY = 0.995 # décroissance de l'échelle automatique, par image (l'échelle suit le pic récent)
DEBUG_VEL_FLOOR = 0.5                        # échelle minimale (pleine longueur) : vitesses [m/s]
DEBUG_FORCE_FLOOR = 1.0                      # forces et poussées [N]
DEBUG_RATE_FLOOR = float(np.radians(5.0))    # vitesse de lacet [rad/s]
DEBUG_MOMENT_FLOOR = 1.0                     # moment de lacet [N·m]

# ---- Palette : carte marine de nuit, teintes naturelles et désaturées ----
BG_FIG      = "#15191d"   # fond de fenêtre : graphite
BG_AXES     = "#1f3440"   # eau : gris-bleu ardoise
BG_CARD     = "#1b2025"   # fond des cartes USV
OBSTACLE    = "#5b5240"   # terre : brun-gris kaki
OBSTACLE_ED = "#cfc6b0"   # trait de côte : sable clair
WAYPOINT    = "#d5d9dc"
TARGET      = "#d1a850"   # cible / consigne : ocre doré
TEXT        = "#d9dee2"
TEXT_DIM    = "#8b98a3"
BORDER      = "#46535e"
BTN_OFF     = "#222a31"
BTN_HOVER   = "#2d3741"
BTN_ON      = "#46708a"   # bleu acier
GAUGE_BG    = "#2a333b"
THR_COLOR   = "#d4a39c"   # poussée T appliquée : brique clair
ALPHA_COLOR = "#97c0a6"   # angle α appliqué : sauge clair
PSI_ERR_COLOR = "#c9a0dc" # erreur de cap sur le cercle trigonométrique du cadran α : mauve
OK_COLOR    = "#74a384"
WARN_COLOR  = "#cf9a5c"
ASSET_COLORS = ["#6fb0c8", "#9d8bb8", "#d7dbe0", "#d09a62", "#c48aa3"]   # bleu acier, mauve, blanc cassé, ambre, rose poudré
BAD_COLOR   = "#e06c63"

# ---- Panneau : modes d'affichage et vue SIM DEBUG ----
PANEL_MODES = {"gcs": "GCS", "debug": "SIM DEBUG"}
DEBUG_PAGES = {"forces": "Forces", "motion": "Motion", "actuators": "Actuators"}
DEFAULT_PANEL_MODE = "gcs"
MODE_BUTTON_H = 0.026       # hauteur (fraction de la fenêtre) des boutons de mode, sous l'en-tête
CLEARANCE_WARN = 5.0        # distance aux obstacles (m) sous laquelle elle passe en alerte
ACCEL_MIN = 1e-3            # |nu_dot| minimal pour calculer le rapport TOTAL / nu_dot
F_PROP  = "#3987e5"         # forces : propulsion
F_HYDRO = "#d95926"         # forces : hydrodynamique
F_COR   = "#199e70"         # forces : Coriolis
F_TOT   = "#f2f2f2"         # forces : somme

# ---- Carte SIM DEBUG : couleurs des vecteurs cinématiques (les forces gardent les couleurs F_*) ----
V_U   = "#7fd1c7"           # vitesse d'avance u
V_V   = "#c9a0dc"           # vitesse de dérive v
V_SOG = "#ffffff"           # vitesse sur le fond (u + v)
V_EST = TEXT_DIM            # vitesse estimée (û, v̂)
V_R   = "#e6d36a"           # vitesse de lacet r (arc)

# coût 0 = eau libre (même couleur que le fond), 255 = bloqué. Reste lisible quand la costmap sera graduée.
COST_CMAP = LinearSegmentedColormap.from_list("cost", [BG_AXES, "#7d765a", OBSTACLE])

def _tail(pose: dict, length: float = ARROW_LEN) -> tuple[float, float]:
    return (pose["x"] - np.cos(pose["psi_rad"]) * length,
            pose["y"] - np.sin(pose["psi_rad"]) * length)


def _rot(x: float, y: float, psi: float) -> tuple[float, float]:
    """Vecteur (x, y) du repère corps (x avant, y latéral) exprimé dans le repère monde (rotation de ψ)."""
    c, s = np.cos(psi), np.sin(psi)
    return c * x - s * y, s * x + c * y


def _layer_artists(cs) -> list:
    """Artistes d'un ContourSet, quelle que soit la version de matplotlib
    (>= 3.8 : le ContourSet est lui-même un Artist ; avant : liste .collections)."""
    return [cs] if isinstance(cs, Artist) else list(cs.collections)


_NICE_STEPS = (1.0, 1.5, 2.0, 3.0, 5.0, 7.5, 10.0)


def _nice(x: float) -> float:
    """Valeur « ronde » (1, 1.5, 2, 3, 5, 7.5 × 10^n) au-dessus de x + 10 % de marge,
    pour agrandir proprement une échelle quel que soit son ordre de grandeur."""
    x = max(float(x), 1e-9) * 1.1
    mag = 10.0 ** np.floor(np.log10(x))
    for m in _NICE_STEPS:
        if x <= m * mag:
            return float(m * mag)
    return float(10.0 * mag)


def _wrap_deg(angle_rad: float) -> float:
    """Angle (rad) ramené dans [-180, 180] et converti en degrés."""
    return float(np.degrees((angle_rad + np.pi) % (2.0 * np.pi) - np.pi))


def _get_setpoint(asset: dict, key: str = HEADING_KEY):
    """Consigne de cap belief[key] (rad), ou None."""
    sp = (asset.get("belief") or {}).get(key)
    return None if sp is None else float(sp)


def _num(x) -> float:
    """float(x), ou NaN si la valeur est absente."""
    return np.nan if x is None else float(x)


def _get_est_speed(belief: dict) -> tuple[float, float, float]:
    """(û, v̂, r̂) depuis belief["estimated_speed"] (NaN si absente)."""
    ev = belief.get("estimated_speed") or {}
    return _num(ev.get("u_hat")), _num(ev.get("v_hat")), _num(ev.get("r_hat"))


def _fmt(val: float, spec: str, suffix: str = "") -> str:
    """Formate une valeur ; « -- » si elle est absente / non finie."""
    return f"{val:{spec}}{suffix}" if np.isfinite(val) else "--"


def _floats(data, keys: tuple) -> dict:
    """{clé: float} extrait d'un dict qui peut être None ; NaN pour toute valeur absente."""
    data = data or {}
    return {k: _num(data.get(k)) for k in keys}


def _drift_deg(u: float, v: float) -> float:
    """Angle de dérive β = atan2(v, u) en degrés (0 si quasiment à l'arrêt ou valeur absente)."""
    if not (np.isfinite(u) and np.isfinite(v)) or np.hypot(u, v) <= 0.05:
        return 0.0
    return float(np.degrees(np.arctan2(v, u)))


def _unpack(asset: dict) -> SimpleNamespace:
    """Grandeurs d'un USV extraites du snapshot (utilisé par la carte, les données et le panneau).
    Toute valeur absente vaut NaN. Accepte un asset complet ou allégé (plan sans « path »)."""
    truth, belief = asset["truth"], asset["belief"]
    spd = _floats(truth.get("speed"), ("u", "v", "r"))
    act = _floats(truth.get("actuator"), ("T", "alpha"))
    cmd = _floats(belief.get("command"), ("T", "alpha"))
    control = belief.get("control") or {}
    u_hat, v_hat, r_hat = _get_est_speed(belief)
    plan = asset.get("plan") or {}
    psi_des = _get_setpoint(asset)
    return SimpleNamespace(
        belief=belief, pose=_floats(truth.get("pose"), ("x", "y", "psi_rad")),
        est=_floats(belief.get("estimated_pose"), ("x", "y", "psi_rad")),
        u=spd["u"], v=spd["v"], r=spd["r"],                       # vérité : avance, dérive, lacet
        T=act["T"], alpha=act["alpha"],                           # propulseur : état physique
        T_cmd=cmd["T"], alpha_cmd=cmd["alpha"],                   # propulseur : commande
        u_hat=u_hat, v_hat=v_hat, r_hat=r_hat,                    # estimation : avance, dérive, lacet
        eta_des=_floats(control.get("eta_des"), ("x", "y", "psi_rad")),
        nu_des=_floats(control.get("nu_des"), ("u", "v", "r")),
        tau_des=_floats(control.get("tau_des"), ("X", "Y", "N")),
        path=plan.get("path"), n_path=plan.get("length") or 0, plan_version=plan.get("version"),
        tgt=belief.get("ongoing_target"), psi_des=psi_des)


_R2D = 180.0 / np.pi
_FORCE_SOURCES = (("p", "propulsion"), ("h", "hydro"), ("c", "coriolis"), ("t", "total"))


def _add_total_force(snap):
    """Ajoute debug.forces.total = propulsion + hydro + CORIOLIS_SIGN·coriolis (X, Y, N) à chaque asset.
    Le total n'est plus fourni par le snapshot : il est recomposé ici. Idempotent."""
    if not snap:
        return snap
    for asset in snap.get("assets", ()):
        forces = (asset.get("debug") or {}).get("forces")
        if not forces:
            continue
        parts = [forces.get(src) for src in ("propulsion", "hydro", "coriolis")]
        if any(p is None for p in parts):
            continue                                   # une composante manque : pas de total (affiché « -- »)
        # forces.coriolis est le terme Cν du côté gauche de M·ν̇ + Cν + Dν = τ, pas encore appliqué dans la
        # physique : CORIOLIS_SIGN sera basculé à la main plus tard. (_num : composante None -> NaN -> « -- »)
        signs = (1.0, 1.0, CORIOLIS_SIGN)
        forces["total"] = {ax: float(sum(k * _num(p.get(ax)) for k, p in zip(signs, parts))) for ax in "XYN"}
    return snap


# grandeurs historisées pour SIM DEBUG : (nom, chemin dans l'asset, facteur). Angles gardés en rad
# (déroulés au tracé), vitesses et accélérations angulaires converties en degrés.
_DEBUG_FIELDS = tuple(
    (axis + key, f"debug.forces.{src}.{axis}", 1.0) for key, src in _FORCE_SOURCES for axis in "XYN"
) + (
    ("du", "debug.forces.nu_dot.u_dot", 1.0), ("dv", "debug.forces.nu_dot.v_dot", 1.0),
    ("dr", "debug.forces.nu_dot.r_dot", _R2D),
    ("u", "truth.speed.u", 1.0), ("v", "truth.speed.v", 1.0), ("r", "truth.speed.r", _R2D),
    ("u_hat", "belief.estimated_speed.u_hat", 1.0), ("v_hat", "belief.estimated_speed.v_hat", 1.0),
    ("r_hat", "belief.estimated_speed.r_hat", _R2D),
    ("beta", "debug.kinematics.beta", _R2D),
    ("psi", "truth.pose.psi_rad", 1.0), ("cog", "debug.kinematics.cog", 1.0),
    ("psi_des", "belief.desired_heading", 1.0),
    ("u_des", "belief.control.nu_des.u", 1.0), ("v_des", "belief.control.nu_des.v", 1.0),
    ("r_des", "belief.control.nu_des.r", _R2D),
    ("Tc", "belief.command.T", 1.0), ("T", "truth.actuator.T", 1.0),
    ("alphac", "belief.command.alpha", _R2D), ("alpha", "truth.actuator.alpha", _R2D),
    ("psi_err", "debug.control.psi_err", _R2D), ("e_pos", "debug.errors.pos", 1.0),
)
_DEBUG_COL = {name: i + 1 for i, (name, _, _) in enumerate(_DEBUG_FIELDS)}     # colonne 0 = temps


def _dig(data, path: str) -> float:
    """Valeur numérique au chemin « a.b.c » d'un dict imbriqué ; NaN si absente."""
    for key in path.split("."):
        if not isinstance(data, dict):
            return np.nan
        data = data.get(key)
    return _num(data)


# graphes de la vue debug : (titre, [(champ, légende, couleur, style)], type d'échelle, amplitude minimale)
# types : "sym" (centrée sur 0), "pos" (à partir de 0), "angle" (caps déroulés, en degrés),
#         "thrust" / "alpha" (échelle fixe lue dans « vehicle » : [0, T_max] et ±alpha_max)
def _force_plot(axis: str, title: str) -> tuple:
    return (title, [(axis + "p", "Propulsion", F_PROP, "-"), (axis + "h", "Hydro", F_HYDRO, "-"),
                    (axis + "c", "Coriolis", F_COR, "-"), (axis + "t", "Total (P+H+C)", F_TOT, "--")], "sym", 1.0)


_DEBUG_PLOTS = {
    "forces": (1, [
        _force_plot("X", "Surge X [N]"),
        _force_plot("Y", "Sway Y [N]"),
        _force_plot("N", "Yaw N [N·m]"),
    ]),
    "motion": (2, [                                  # remplissage ligne par ligne
        ("u, v [m/s]", [("u", "u", F_PROP, "-"), ("u_hat", "û", F_PROP, ":"), ("u_des", "u des", F_PROP, "--"),
                        ("v", "v", F_HYDRO, "-"), ("v_hat", "v̂", F_HYDRO, ":"),
                        ("v_des", "v des", F_HYDRO, "--")], "sym", 0.5),
        ("u̇, v̇ [m/s²]", [("du", "u̇", F_PROP, "-"), ("dv", "v̇", F_HYDRO, "-")], "sym", 0.2),
        ("r [°/s]", [("r", "r", F_PROP, "-"), ("r_hat", "r̂", F_HYDRO, ":"), ("r_des", "r des", TARGET, "--")],
         "sym", 5.0),
        ("ṙ [°/s²]", [("dr", "ṙ", F_PROP, "-")], "sym", 5.0),
        ("Angles [°]", [("psi", "ψ", F_TOT, "-"), ("cog", "COG", F_HYDRO, "-"),
                        ("psi_des", "ψ des", TARGET, "--")], "angle", 10.0),
        ("Drift β [°]", [("beta", "β", F_PROP, "-")], "sym", 5.0),
    ]),
    "actuators": (2, [                               # nombre impair : le dernier graphe prend toute la largeur
        ("Thrust T [N]", [("Tc", "cmd", TARGET, "--"), ("T", "applied", THR_COLOR, "-")], "thrust", 0.0),
        ("Azimuth α [°]", [("alphac", "cmd", TARGET, "--"), ("alpha", "applied", ALPHA_COLOR, "-")], "alpha", 0.0),
        ("Speed loop [m/s]", [("u_des", "u des", TARGET, "--"), ("u_hat", "û", F_PROP, "-"),
                              ("u", "u", F_TOT, ":")], "sym", 0.5),
        ("Heading error, des − est [°]", [("psi_err", "error", F_PROP, "-")], "sym", 5.0),
        ("Position est. error [m]", [("e_pos", "‖p̂ − p‖", F_PROP, "-")], "pos", 0.5),
    ]),
}
if not SHOW_NU_TAU_DES:
    for _page, (_ncols, _plots) in _DEBUG_PLOTS.items():
        _DEBUG_PLOTS[_page] = (_ncols, [(title, [s for s in series if s[0] not in ("u_des", "v_des", "r_des")],
                                         scale, floor) for title, series, scale, floor in _plots])


def _light_asset(asset: dict) -> dict:
    """Copie allégée d'un asset pour l'envoi au panneau : le trajet planifié (potentiellement long,
    et inutile au panneau) est retiré ; seules la version et la longueur du plan sont gardées."""
    plan = asset.get("plan")
    if not plan:
        return asset
    out = dict(asset)
    out["plan"] = {"version": plan.get("version"), "length": plan.get("length")}
    return out


def _place_window(fig, side: str) -> None:
    """Place la fenêtre dans la moitié gauche ('left') ou droite ('right') de l'écran (backend Qt).
    Les largeurs suivent le gabarit carte / panneau (2.0 / SIDE_WIDTH). Sans effet si l'API est absente."""
    try:
        win = fig.canvas.manager.window
        g = win.screen().availableGeometry()
        frac = 2.0 / (2.0 + SIDE_WIDTH)
        w_left = int(g.width() * frac)
        if side == "left":
            x, w = g.x(), w_left
        else:
            x, w = g.x() + w_left, g.width() - w_left
        win.setGeometry(x, g.y(), w, g.height() - WINDOW_TITLEBAR_PX)
    except Exception:
        pass


# =====================================================================
#  REPLAY : lecture du log et curseur temporel
# =====================================================================
def latest_run(log_dir=LOG_DIR) -> Path:
    """Dossier de run le plus récent (les noms horodatés se trient chronologiquement)."""
    runs = sorted(p for p in Path(log_dir).glob("*") if (p / "dynamic.jsonl").is_file())
    if not runs:
        raise FileNotFoundError(f"Aucun run enregistré dans {log_dir}")
    return runs[-1]


def read_static(run_dir) -> dict:
    """Snapshot statique depuis run_dir/static.npz."""
    path = Path(run_dir) / "static.npz"
    with np.load(path) as z:
        extent, cost = z["extent"].tolist(), z["cost"]
        static = {
            "bounds": z["bounds"].tolist(),
            "terrain_grid": {"x": z["xs"].tolist(), "y": z["ys"].tolist(), "d": z["d"].tolist()},
            # res n'est pas enregistrée mais se déduit exactement : largeur / nombre de colonnes
            "costmap": {"res": round((extent[1] - extent[0]) / cost.shape[1], 9),
                        "extent": extent, "cost": cost.tolist()},
        }
        if "meta" in z.files:
            static.update(json.loads(str(z["meta"])))
    missing = [k for k in META_KEYS if k not in static]
    if missing:
        raise RuntimeError(f"{path}: champs absents du log : {', '.join(missing)}. Passer get_static_snapshot "
                           "au GUI, ou étendre recorder._write_static puis réenregistrer le run.")
    return static


def read_frames(run_dir) -> tuple[list, np.ndarray]:
    """(frames, times) depuis run_dir/dynamic.jsonl, avec plan.path réinjecté. Tout est chargé en RAM."""
    frames, paths = [], {}                      # paths : (asset, version) -> chemin
    with open(Path(run_dir) / "dynamic.jsonl", encoding="utf-8", errors="replace") as f:
        for line in f:
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:        # dernière ligne tronquée
                continue
            kind = obj.pop("type", None)
            if kind == "path":
                paths[obj["asset"], obj["version"]] = obj["path"]
            elif kind == "snap":
                for a in obj["assets"]:         # même liste partagée entre les frames (pas de copie)
                    a["plan"]["path"] = paths.get((a["id"], a["plan"]["version"]), [])
                frames.append(obj)
    if not frames:
        raise ValueError(f"{run_dir}: aucune frame lisible")
    frames.sort(key=lambda s: s["time"])
    return frames, np.array([s["time"] for s in frames], dtype=float)


class ReplaySource:
    """Curseur de lecture en TEMPS SIMULÉ sur un run chargé en mémoire (aucune dépendance graphique)."""

    def __init__(self, static: dict, frames: list, times):
        if not frames:
            raise ValueError("ReplaySource : aucune frame")
        self._static, self.frames = static, frames
        self.times = np.asarray(times, dtype=float)
        self.t_end = float(self.times[-1])
        self.t_sim = 0.0
        self.speed = 1.0
        self.playing = False
        self.seek_count = 0             # permet au GUI de distinguer un saut d'une lecture normale

    def static(self) -> dict:
        return self._static

    def index_at(self, t: float) -> int:
        """Index de la dernière frame de temps <= t."""
        return max(0, int(np.searchsorted(self.times, t + 1e-9, side="right")) - 1)

    @property
    def k_index(self) -> int:
        return self.index_at(self.t_sim)

    def dynamic(self) -> dict:
        return self.frames[self.k_index]

    def play(self):
        if self.t_sim >= self.t_end:    # « play » en fin de run : on repart du début
            self.seek(0.0)
        self.playing = True

    def pause(self):
        self.playing = False

    def toggle(self):
        self.pause() if self.playing else self.play()

    def set_speed(self, x: float):
        if not x > 0:
            raise ValueError(f"vitesse invalide : {x}")
        self.speed = float(x)

    def step_speed(self, direction: int):
        """Vitesse précédente (-1) / suivante (+1) de SPEEDS."""
        i = min(range(len(SPEEDS)), key=lambda j: abs(SPEEDS[j] - self.speed))
        self.set_speed(SPEEDS[min(max(i + direction, 0), len(SPEEDS) - 1)])

    def seek(self, t: float):
        self.t_sim = float(np.clip(t, 0.0, self.t_end))
        self.seek_count += 1

    def tick(self, wall_dt: float):
        if not self.playing:
            return
        self.t_sim = min(self.t_end, self.t_sim + max(wall_dt, 0.0) * self.speed)
        if self.t_sim >= self.t_end:
            self.playing = False


class _Blitter:
    """Redessin partiel (blitting). Le reste de la fenêtre (panneau, boutons, légende, et la carte
    statique hors vue de suivi) est mis en cache comme image de fond ; seuls les artistes « animés »
    (USV, flèches, traces, horloge...) sont redessinés à chaque tick.

    Deux niveaux d'animation :
      - artistes animés (add)            : redessinés seuls par-dessus le fond ;
      - axes animés (set_axes_animated)  : redessinés en entier à chaque image. Sert à la carte en vue
        de suivi (et en SIM DEBUG), dont le contenu bouge (limites changées à chaque image) : le fond en
        cache ne contient alors plus la carte, mais toujours le panneau, la légende et les boutons.

    Le fond est recapturé automatiquement après chaque rendu complet (draw_idle) ; invalidate() force
    ce rendu complet, et un redimensionnement invalide le fond."""

    def __init__(self, canvas):
        self.canvas = canvas
        self.fig = canvas.figure
        self._bg = None
        self._axes: list = []
        self._artists: list = []
        canvas.mpl_connect("draw_event", self._on_draw)
        canvas.mpl_connect("resize_event", self._on_resize)

    def add(self, artist):
        artist.set_animated(True)       # exclu du rendu complet, dessiné uniquement par le blitter
        self._artists.append(artist)
        self._artists.sort(key=lambda a: a.get_zorder())    # tri à l'ajout, pas à chaque image

    def set_axes_animated(self, ax, on: bool):
        """(Dés)active le redessin complet de cet axe à chaque image (le fond en cache est refait)."""
        ax.set_animated(on)
        if on and ax not in self._axes:
            self._axes.append(ax)
        elif not on and ax in self._axes:
            self._axes.remove(ax)
        self.invalidate()

    def invalidate(self):
        """Périme le fond et demande un rendu complet (qui le recapture)."""
        self._bg = None
        self.canvas.draw_idle()

    def _on_resize(self, _event):
        self._bg = None                 # un fond de mauvaise taille ne doit jamais être restauré

    def _on_draw(self, _event):
        self._bg = self.canvas.copy_from_bbox(self.fig.bbox)
        self._draw_animated()

    def _draw_animated(self):
        for ax in self._axes:           # d'abord les axes animés (leurs enfants animés sont exclus)...
            self.fig.draw_artist(ax)
        for a in self._artists:         # ... puis les artistes animés, déjà triés par zorder
            self.fig.draw_artist(a)

    def update(self):
        """Restaure le fond puis redessine uniquement les éléments animés."""
        if self._bg is None:            # pas encore de rendu complet (ou fond périmé) : on le déclenche
            self.canvas.draw_idle()
            return
        self.canvas.restore_region(self._bg)
        self._draw_animated()
        self.canvas.blit(self.fig.bbox)


class graphical_interface:
    """Supervision des USV. Trois « rôles » (choisis automatiquement) :
      "all"   : carte + panneau dans une seule fenêtre (SEPARATE_PANEL = False) ;
      "map"   : fenêtre de la carte, dans le processus principal ; lance le processus du panneau ;
      "panel" : fenêtre du panneau, dans le processus enfant (alimentée par une file de snapshots).

    Mode REPLAY (from_csv=True, ou replay=ReplaySource) : le run enregistré est relu avec une barre de
    lecture (play/pause, seek, vitesse). La pause fige alors le curseur temporel. Avec SEPARATE_PANEL, la
    carte pilote le curseur et le processus du panneau relit le même run et suit ce curseur.

    Le mode du panneau (GCS / SIM DEBUG) est partagé entre les deux fenêtres : en SIM DEBUG, la carte
    n'affiche plus que l'USV sélectionné, centré, avec ses vecteurs cinématiques et dynamiques.

    Légende interactive : un clic sur une entrée de la légende (symbole ou texte) masque / réaffiche les
    artistes correspondants, dans les deux vues (carte normale et SIM DEBUG). L'état est dans self.hidden."""

    VIEWS = {"terrain": "Terrain (SDF)", "costmap": "Costmap"}
    GAUGE = (0.42, 0.45, 0.54, 0.28)      # x, y, largeur, hauteur de la jauge (coordonnées de l'axe)
    # artistes « carte normale » d'un USV (masqués en SIM DEBUG)
    NORMAL_ARTISTS = ("arrow", "est_arrow", "des_arrow", "trail", "path", "estimate", "target", "target_label",
                      "eta")
    # parmi eux, ceux dont la visibilité n'est PAS recalculée à chaque image (à rétablir au réaffichage)
    STATIC_ARTISTS = ("arrow", "trail", "path", "estimate", "target")

    def __init__(self, parameters: dict,
                 get_static_snapshot: Callable[[], dict],
                 get_dynamic_snapshot: Callable[[], dict],
                 from_csv: bool = False, run_dir=None, replay: ReplaySource | None = None,
                 _role: str = None, _ipc: tuple = None, _colors: dict = None):
        # (_role, _ipc, _colors : usage interne, pour le processus du panneau)
        if replay is None and from_csv:            # run_dir=None : le run le plus récent de log/
            run_dir = Path(run_dir) if run_dir else latest_run()
            static = get_static_snapshot() if get_static_snapshot else read_static(run_dir)
            replay = ReplaySource(static, *read_frames(run_dir))
            replay.play()
        self.replay = replay
        self._replay_src = (Path(run_dir) if run_dir else None)    # dossier du run (relu par le processus du panneau)

        if replay is not None:
            get_dynamic_snapshot = replay.dynamic
            get_static_snapshot = get_static_snapshot or replay.static
            # replay : le curseur vit dans la carte ; le panneau (autre processus) le suit, voir _panel_replay_sync
            self.role = _role or ("map" if SEPARATE_PANEL else "all")
        elif _role is not None:
            self.role = _role
        elif SEPARATE_PANEL:
            self.role = "map"
        else:
            self.role = "all"
        self.has_map = self.role != "panel"
        self.has_panel = self.role in ("all", "panel")

        # Période de RENDU de la carte : indépendante du pas de simulation dt (qui appartient au clock de l'engine).
        self.dt = 1.0 / parameters.get("render_fps", RENDER_FPS_DEFAULT)
        # Période de rafraîchissement du panneau.
        default_panel = PANEL_FPS_SEPARATE if self.role in ("map", "panel") else PANEL_FPS
        self.panel_dt = 1.0 / parameters.get("panel_fps", default_panel)
        self._last_panel_t = 0.0                  # (rôle "all") dernier rafraîchissement du panneau
        self._sent_replay = None                  # dernier état de lecture envoyé au panneau (rôle "map")
        self._rp_seen_seek = None                 # (rôle "panel") dernier seek traité
        self._rp_last_i = -1                      # (rôle "panel") dernière frame traitée

        self.get_static_snapshot = get_static_snapshot
        _raw_dynamic = get_dynamic_snapshot
        # la force totale (propulsion + hydro + Coriolis) est recomposée ici, le snapshot ne la fournit plus
        self.get_dynamic_snapshot = lambda: _add_total_force(_raw_dynamic())
        self._last_k = None                       # dernier tick de simulation affiché
        self.artists: dict[str, dict] = {}        # un jeu d'artistes carte + données par USV
        self.view_layers: dict[str, list] = {key: [] for key in self.VIEWS}
        self.view_buttons: dict[str, Button] = {}
        self.wp_artists: list = []                # waypoints de la carte (masqués en SIM DEBUG)
        self.current_view = "terrain"
        self.selected_id = None                   # USV affiché dans le panneau latéral (boutons radio)
        self.panel: dict = {}                     # artistes du panneau (reconstruits à chaque changement d'USV)
        self._panel_axes: list = []
        self.panel_mode = DEFAULT_PANEL_MODE      # "gcs" ou "debug" (partagé avec la carte)
        self.debug_page = next(iter(DEBUG_PAGES))
        self.mode_buttons: dict[str, Button] = {}
        self.page_buttons: dict[str, Button] = {}
        self._radio_items: list = []
        self.follow = False                       # vue de suivi active ?
        self.usv_frame = False                    # SIM DEBUG : repère USV (coque vers le haut, le monde tourne)
        self.show_trace = True                    # SIM DEBUG : trace de l'USV affichée ?
        self.paused = False                       # affichage figé (la simulation continue) ; partagé entre les 2 fenêtres
        self.follow_w = FOLLOW_W0                 # largeur de la vue de suivi (m)
        self.debug_w = DEBUG_W0                   # largeur de la vue SIM DEBUG (m)
        self.zoom_buttons: dict[str, Button] = {}
        self.zoom_axes: dict[str, plt.Axes] = {}
        self.blitter = None                       # créé par setup_display
        self.dbg_info = None                      # bloc de texte de la carte SIM DEBUG
        self.dbg_north = self.dbg_north_lbl = None   # boussole (flèche Nord) du repère USV
        self.leg_map = self.leg_dbg = None        # légendes (carte normale / SIM DEBUG)

        # ---- légende interactive ----
        self.hidden: set = set()                  # clés d'artistes masquées par l'utilisateur (global, les 2 vues)
        self._leg_pick: dict = {}                 # artiste de légende (texte / symbole) -> (légende, clés)
        self._leg_items: list = []                # [(clés, [texte, symbole])] pour le style grisé

        # ---- communication entre les deux processus ----
        self._q_in = self._q_out = None           # file entrante / sortante (vue de CE processus)
        self._proc = None                         # processus du panneau (rôle "map")
        self._panel_dead_reported = False
        self._last_snap = None                    # dernier snapshot disponible pour le panneau
        self._init_colors = _colors or {}
        if _ipc is not None:
            self._q_in, self._q_out = _ipc

        self.vehicle: dict = {}                   # dimensions et limites (snapshot statique), lues par setup

        self.setup()
        if self.role == "map":
            self._spawn_panel(self.get_dynamic_snapshot())

    # ------------------------------------------------------------ état de pause
    @property
    def paused(self) -> bool:
        """En replay, l'unique état de pause est celui du ReplaySource."""
        return self._paused if self.replay is None else not self.replay.playing

    @paused.setter
    def paused(self, value: bool):
        self._paused = bool(value)

    # ------------------------------------------------------------ mode SIM DEBUG de la carte
    @property
    def debug_map(self) -> bool:
        """La carte est-elle en mode SIM DEBUG ? (fenêtre de carte présente et panneau en mode debug)"""
        return self.has_map and self.panel_mode == "debug"

    def _centered(self) -> bool:
        """La vue est-elle centrée sur l'USV sélectionné ? (suivi ou SIM DEBUG)"""
        return self.follow or self.debug_map

    @property
    def frame_on(self) -> bool:
        """SIM DEBUG en repère USV ? (coque fixe pointant vers le haut, le monde tourne autour)"""
        return self.debug_map and self.usv_frame

    def _view_w(self) -> float:
        """Largeur (m) de la vue centrée courante."""
        return self.debug_w if self.debug_map else self.follow_w

    # ------------------------------------------------------------ setup
    def setup(self):
        snap = self.get_dynamic_snapshot()
        if snap is None or self.get_static_snapshot() is None:
            raise RuntimeError("No snapshot available: engine.prime() must publish snapshots "
                               "(publish=True) before the GUI is created.")
        assets = snap["assets"]
        vehicle = self.get_static_snapshot().get("vehicle") or {}
        missing = [k for k in ("length", "width", "T_max", "alpha_max", "prop_lever") if vehicle.get(k) is None]
        if missing:
            raise RuntimeError(f"Static snapshot: missing 'vehicle' value(s): {', '.join(missing)}")
        self.vehicle = {k: float(v) for k, v in vehicle.items()}

        if self.role == "panel":                  # ---- fenêtre du panneau seule ----
            self.setup_display_panel()
            self.setup_panel()
            for asset in assets:
                self.add_asset(asset, self._init_colors.get(asset["id"]))
            return

        self.setup_display()
        self.setup_map()
        self.setup_controls()
        self.setup_legend()
        if self.has_panel:                        # rôle "all" : panneau dans la même fenêtre
            self.setup_panel()
        for asset in assets:
            self.add_asset(asset)
        if self.replay is not None:
            self.setup_transport()
        self.set_view(self.current_view)
        self._hug_map()
        if self.debug_map:                        # démarrage direct en SIM DEBUG (DEFAULT_PANEL_MODE)
            self._apply_map_mode()

    def setup_display(self):
        """Gabarit de la carte : [boutons + horloge | carte | légende]. Rôle "all" : le panneau de l'USV
        sélectionné occupe la colonne de droite de la même fenêtre ; rôle "map" : fenêtre dédiée à la carte
        (le panneau est dans l'autre processus). La carte garde un rapport d'aspect égal et ne remplit donc
        pas toute sa cellule : boutons et légende sont recollés à elle par _hug_map."""
        with_panel = self.has_panel
        self.fig = plt.figure(figsize=(20, 11) if with_panel else (10.5, 11))
        self.fig.patch.set_facecolor(BG_FIG)
        try:
            self.fig.canvas.manager.set_window_title("USV Supervision" if with_panel
                                                     else "USV Supervision · map")
        except Exception:
            pass

        bottom = 0.04 + (TRANSPORT_H if self.replay is not None else 0.0)   # place de la barre de lecture
        if with_panel:
            outer = self.fig.add_gridspec(1, 2, width_ratios=[2.0, SIDE_WIDTH], wspace=0.06,
                                          left=0.045, right=0.985, bottom=bottom, top=0.945)
            self._side = outer[0, 1]              # panneau latéral : une seule carte, celle de l'USV sélectionné
        else:
            outer = self.fig.add_gridspec(1, 1, left=0.075, right=0.985, bottom=bottom, top=0.945)
        left = outer[0, 0].subgridspec(3, 1, height_ratios=[0.6, 10.0, 1.7], hspace=0.0)
        self.ax_map = self.fig.add_subplot(left[1, 0])
        self.ax_map.set_facecolor(BG_AXES)
        self.ax_map.set_aspect("equal", adjustable="box")
        self.ax_map.tick_params(colors=TEXT, labelsize=10)
        for s in self.ax_map.spines.values():
            s.set_color(BORDER)
        self.ax_map.grid(True, linestyle="--", alpha=0.25, color="white")

        self.ui_scale = 1.0

        self.title = self.fig.suptitle("", color=TEXT, fontsize=13)
        self.fig.canvas.mpl_connect("key_press_event", self._on_key)
        self.fig.canvas.mpl_connect("pick_event", self._on_pick)      # clics sur la légende
        if with_panel:
            self.fig.canvas.mpl_connect("button_press_event", self._on_click)
        self.fig.canvas.mpl_connect("resize_event", self._hug_map)
        self.blitter = _Blitter(self.fig.canvas)   # redessin partiel de la carte (voir _Blitter)

    def setup_display_panel(self):
        """Fenêtre du panneau (processus enfant) : uniquement l'en-tête + boutons radio, le tableau de bord
        et les graphes de l'USV sélectionné."""
        self.fig = plt.figure(figsize=(9.5, 11))
        self.fig.patch.set_facecolor(BG_FIG)
        try:
            self.fig.canvas.manager.set_window_title("USV Supervision · panel")
        except Exception:
            pass
        outer = self.fig.add_gridspec(1, 1, left=0.06, right=0.975, bottom=0.04, top=0.965)
        self._side = outer[0, 0]
        self.ui_scale = 1.0
        self.fig.canvas.mpl_connect("key_press_event", self._on_key)
        self.fig.canvas.mpl_connect("button_press_event", self._on_click)

    def setup_map(self):
        snap = self.get_static_snapshot()
        x0, x1, y0, y1 = snap["bounds"]
        margin = max(snap["base_size"]) + 10
        ax = self.ax_map

        # --- Couche "terrain" : terrain continu (SDF échantillonnée) ---
        g = snap["terrain_grid"]
        xs, ys, d = np.asarray(g["x"]), np.asarray(g["y"]), np.asarray(g["d"])
        fill = ax.contourf(xs, ys, d, levels=[-1e9, 0], colors=[OBSTACLE], alpha=0.85, zorder=3)
        edge = ax.contour(xs, ys, d, levels=[0], colors=OBSTACLE_ED, linewidths=1.2, zorder=3)
        self.view_layers["terrain"] += _layer_artists(fill) + _layer_artists(edge)

        # --- Couche "costmap" : grille discrète, telle que A* la voit ---
        c = snap["costmap"]
        im = ax.imshow(np.asarray(c["cost"]), extent=c["extent"], origin="upper",
                       cmap=COST_CMAP, vmin=0, vmax=255,
                       interpolation="nearest", zorder=1)   # nearest : on veut voir les cases
        self.view_layers["costmap"].append(im)
        self.costmap_res = c["res"]

        # --- Waypoints (communs aux deux couches ; masqués en SIM DEBUG) ---
        for wp in snap["waypoints"]:
            pt, = ax.plot(wp["x"], wp["y"], "o", color=WAYPOINT, markersize=7,
                          markeredgecolor="black", zorder=4)
            ann = ax.annotate(str(wp["id"]), (wp["x"], wp["y"]), textcoords="offset points",
                              xytext=(6, 6), color=TEXT, fontsize=10, fontweight="bold", zorder=4)
            self.wp_artists += [pt, ann]

        ax.set_xlim(x0 - margin, x1 + margin)
        ax.set_ylim(y0 - margin, y1 + margin)
        # vue d'ensemble mémorisée : sert au retour depuis la vue de suivi et au rapport d'aspect
        self.home_xlim, self.home_ylim = ax.get_xlim(), ax.get_ylim()
        self.home_w = self.home_xlim[1] - self.home_xlim[0]
        self.home_h = self.home_ylim[1] - self.home_ylim[0]
        self.scenario_name = snap.get("name") or ""
        self.title.set_text(self.scenario_name)

        # --- Bloc d'informations de la carte SIM DEBUG (animé, coin haut-gauche) ---
        self.dbg_info = ax.text(0.012, 0.988, "", transform=ax.transAxes, ha="left", va="top",
                                color=TEXT, fontsize=9.5, family="monospace", zorder=20,
                                bbox=dict(boxstyle="round,pad=0.4", facecolor=BG_CARD,
                                          edgecolor=BORDER, alpha=0.85))
        self.dbg_info.set_visible(False)
        self.blitter.add(self.dbg_info)

        # --- Boussole (flèche Nord) de la carte SIM DEBUG en repère USV ---
        self.dbg_north = self._new_arrow(ax, TEXT, 2.4, "-", 12.0)
        self.dbg_north_lbl = ax.text(0.0, 0.0, "N", color=TEXT, fontsize=12, fontweight="bold",
                                     ha="center", va="center", zorder=12)
        self.dbg_north_lbl.set_visible(False)
        self.blitter.add(self.dbg_north_lbl)

    def setup_controls(self):
        """Au-dessus de la carte : boutons « segmented control » (couche affichée), bouton « Suivre USV »,
        pile + / − et valeur du zoom, horloge. Leur position exacte est fixée par _hug_map."""
        self.button_axes: dict[str, plt.Axes] = {}
        self._view_labels: dict[str, str] = {}
        for key, label in self.VIEWS.items():
            if key == "costmap":
                label += f" ({self.costmap_res:g} m)"
            ax = self.fig.add_axes([0.0, 0.0, 0.1, BUTTON_H])
            btn = Button(ax, label, color=BTN_OFF, hovercolor=BTN_HOVER)
            btn.label.set_color(TEXT)
            btn.label.set_fontsize(11)
            for sp in ax.spines.values():
                sp.set_color(BORDER)
            btn.on_clicked(lambda _evt, key=key: self._on_view_button(key))
            self._view_labels[key] = label
            self.view_buttons[key] = btn          # garder une référence, sinon le bouton est ramassé
            self.button_axes[key] = ax

        # ---- Bouton « Suivre USV » (bascule, désélectionnable) ----
        self.ax_follow = self.fig.add_axes([0.0, 0.0, 0.1, BUTTON_H])
        self.follow_button = Button(self.ax_follow, "Follow USV", color=BTN_OFF, hovercolor=BTN_HOVER)
        self.follow_button.label.set_color(TEXT)
        self.follow_button.label.set_fontsize(11)
        for sp in self.ax_follow.spines.values():
            sp.set_color(BORDER)
        self.follow_button.on_clicked(lambda _evt: self._on_follow_button())

        # ---- Pile verticale + / − ----
        for key, label, factor in (("in", "+", 1.0 / ZOOM_STEP), ("out", "\u2212", ZOOM_STEP)):
            ax = self.fig.add_axes([0.0, 0.0, 0.03, BUTTON_H / 2])
            btn = Button(ax, label, color=BTN_OFF, hovercolor=BTN_HOVER)
            btn.label.set_fontsize(11)
            btn.label.set_fontweight("bold")
            for sp in ax.spines.values():
                sp.set_color(BORDER)
            btn.on_clicked(lambda _evt, f=factor: self.zoom(f))
            self.zoom_buttons[key] = btn
            self.zoom_axes[key] = ax

        # ---- Valeur du zoom ----
        self.ax_zoom = self.fig.add_axes([0.0, 0.0, 0.1, BUTTON_H])
        self.ax_zoom.set_facecolor(BG_CARD)
        self.ax_zoom.set_xticks([])
        self.ax_zoom.set_yticks([])
        for sp in self.ax_zoom.spines.values():
            sp.set_color(BORDER)
        self.zoom_text = self.ax_zoom.text(0.5, 0.5, "", transform=self.ax_zoom.transAxes,
                                           ha="center", va="center", color=TEXT, fontsize=8.5,
                                           family="monospace", linespacing=1.0)

        # ---- Horloge (animée : mise à jour à la cadence de la carte, pas du panneau) ----
        self.ax_clock = self.fig.add_axes([0.0, 0.0, 0.1, BUTTON_H])
        self.ax_clock.set_facecolor(BG_CARD)
        self.ax_clock.set_xticks([])
        self.ax_clock.set_yticks([])
        for sp in self.ax_clock.spines.values():
            sp.set_color(BORDER)
        self.clock = self.ax_clock.text(0.5, 0.5, "t = --", transform=self.ax_clock.transAxes,
                                        ha="center", va="center", color=TEXT, fontsize=13,
                                        family="monospace", fontweight="bold")
        self.blitter.add(self.clock)
        self._refresh_follow_ui()

    def setup_legend(self):
        """Légendes sur 3 (carte) ou 4 (SIM DEBUG) colonnes, sous la carte (position fixée par _hug_map).
        Les deux occupent le même emplacement ; une seule est visible à la fois.
        Chaque entrée est un couple (symbole, clés d'artistes) : les clés désignent les artistes à masquer
        au clic (noms dans l'entrée de l'USV pour la carte normale, dans entry["dbg_art"] pour SIM DEBUG).
        None = entrée non cliquable (visibilité gérée ailleurs : couches Terrain / Costmap)."""
        self.ax_leg = self.fig.add_axes([0.0, 0.0, 0.5, LEGEND_H])
        self.ax_leg.axis("off")
        grey = TEXT_DIM
        map_entries = [   # remplissage par colonnes : 1-3 carte, 4-6 USV, 7-9 trajets
            (Patch(facecolor=OBSTACLE, edgecolor=OBSTACLE_ED, label="Obstacle / blocked cell"), None),
            (Line2D([], [], marker="o", ls="", color=WAYPOINT, markeredgecolor="black", label="Waypoint"), None),
            (Line2D([], [], marker="*", ls="", color=TARGET, markeredgecolor="black",
                    markersize=12, label="Current target"), ("target", "target_label")),
            (Line2D([], [], marker=">", ls="", color=grey, markersize=9, label="True position (heading)"),
             ("arrow",)),
            (Line2D([], [], marker="x", ls="", color="white", markeredgewidth=2, label="Estimated position"),
             ("estimate",)),
            (Line2D([], [], marker=">", ls="", color="white", markersize=6, label="Estimated heading"),
             ("est_arrow",)),
            (Line2D([], [], marker=">", ls="", color=TARGET, markersize=6, label="Desired heading"),
             ("des_arrow",)),
            (Line2D([], [], ls="-", color=grey, label="Travelled path"), ("trail",)),
            (Line2D([], [], ls="--", color=grey, label="Planned path"), ("path",)),
            (Line2D([], [], marker="D", ls="", markerfacecolor="none", markeredgecolor=TARGET,
                    label="Desired position η"), ("eta",)),
        ]
        self.leg_map = self.ax_leg.legend(handles=[h for h, _ in map_entries], loc="upper left", ncol=4,
                                          mode="expand", borderaxespad=0.0, columnspacing=1.0,
                                          handletextpad=0.6, labelspacing=0.6, fontsize=10,
                                          facecolor=BTN_OFF, edgecolor=BORDER, labelcolor=TEXT)
        self.ax_leg.add_artist(self.leg_map)        # conservée quand la 2e légende remplace ax.legend_
        self._arm_legend(self.leg_map, map_entries)

        dbg_entries = [   # remplissage par colonnes : 1 vitesses, 2 consignes / lacet, 3 forces, 4 propulseur
            (Line2D([], [], color=V_U, lw=3, label="u  surge velocity"), ("u",)),
            (Line2D([], [], color=V_V, lw=3, label="v  sway velocity"), ("v",)),
            (Line2D([], [], color=V_SOG, lw=3.5, label="SOG  velocity over ground"), ("sog",)),
            (Line2D([], [], color=V_EST, lw=2.5, ls=":", label="V̂  estimated velocity"), ("vest",)),
            (Line2D([], [], color=TARGET, lw=3, label="ψ des  desired heading"), ("des",)),
            (Line2D([], [], color=TARGET, lw=2.5, ls=":", label="ν des  desired velocity"), ("nudes",)),
            (Line2D([], [], color=TARGET, lw=2, ls="--", label="r des  (arc)"), ("rd_arc", "rd_head")),
            (Line2D([], [], color=V_R, lw=3, label="r  yaw rate (arc)"), ("r_arc", "r_head")),
            (Line2D([], [], color=F_PROP, lw=3, label="Propulsion force"), ("P",)),
            (Line2D([], [], color=F_HYDRO, lw=3, label="Hydro force"), ("H",)),
            (Line2D([], [], color=F_COR, lw=3, label="Coriolis force"), ("C",)),
            (Line2D([], [], color=F_TOT, lw=3, ls="--", label="Total = Prop + Hydro + Coriolis"), ("T",)),
            (Line2D([], [], color=THR_COLOR, lw=3, label="Thrust (applied)"), ("thr",)),
            (Line2D([], [], color=TARGET, lw=1.2, ls=":", label="Thrust (cmd)"), ("thr_cmd",)),
            (Line2D([], [], color=F_TOT, lw=2, ls="--", label="N  = Prop + Hydro + Coriolis (arc)"),
             ("N_arc", "N_head")),
        ]
        if not SHOW_NU_TAU_DES:
            dbg_entries = [(h, k) for h, k in dbg_entries if k[0] not in ("nudes", "rd_arc")]
        self.leg_dbg = self.ax_leg.legend(handles=[h for h, _ in dbg_entries], loc="upper left", ncol=4,
                                          mode="expand", borderaxespad=0.0, columnspacing=1.0,
                                          handletextpad=0.6, labelspacing=0.35, fontsize=8.5,
                                          facecolor=BTN_OFF, edgecolor=BORDER, labelcolor=TEXT)
        self._arm_legend(self.leg_dbg, dbg_entries)
        self.leg_dbg.set_visible(False)

    def setup_transport(self):
        """Barre de lecture (replay) dessinée à la main : le fond est statique (cache du blitter), le bouton,
        le marqueur, le temps et les vitesses sont animés. Position fixée par _hug_map."""
        self._wall = None               # horloge murale du dernier tick
        self._dragging = False
        self._seen_seek = None          # None : reconstruction forcée au prochain tick
        self._seen_playing = None
        self._last_i = -1
        for key in ("keymap.back", "keymap.forward"):       # les flèches servent au seek
            plt.rcParams[key] = [k for k in plt.rcParams[key] if k not in ("left", "right")]

        ax = self.ax_transport = self.fig.add_axes([0.0, 0.0, 0.5, TRANSPORT_AXIS_H])
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_facecolor(BG_CARD)
        for sp in ax.spines.values():
            sp.set_color(BORDER)

        x0, x1 = BAR_ZONE
        ax.add_patch(Rectangle((x0, 0.40), x1 - x0, 0.26, facecolor=GAUGE_BG, edgecolor=BORDER))
        for x in np.linspace(x0, x1, 11):
            ax.plot([x, x], [0.12, 0.30], color=BORDER, lw=1)

        def box(x, w):
            patch = ax.add_patch(Rectangle((x, 0.10), w, 0.80, facecolor=BTN_OFF, edgecolor=BORDER, zorder=2))
            self.blitter.add(patch)
            return patch

        def text(x, s="", **kw):
            t = ax.text(x, 0.5, s, ha="center", va="center", color=TEXT, zorder=4, **kw)
            self.blitter.add(t)
            return t

        self._play_box = box(PLAY_ZONE[0], PLAY_ZONE[1] - PLAY_ZONE[0])
        self._play_text = text(sum(PLAY_ZONE) / 2, fontsize=9)
        self._fill = ax.add_patch(Rectangle((x0, 0.40), 0.0, 0.26, facecolor=BTN_ON, edgecolor="none", zorder=2))
        self.blitter.add(self._fill)
        self._marker, = ax.plot([x0], [0.53], "o", color=TARGET, markersize=10, zorder=3)
        self.blitter.add(self._marker)
        self._time_text = text((x1 + SPEED_X0) / 2, fontsize=10, family="monospace")
        self._speed_boxes = []
        for i, s in enumerate(SPEEDS):
            x = SPEED_X0 + i * SPEED_STEP
            self._speed_boxes.append(box(x, SPEED_W))
            text(x + SPEED_W / 2, f"{s:g}×", fontsize=9)
        self._refresh_transport()

        canvas = self.fig.canvas
        canvas.mpl_connect("button_press_event", self._on_transport_press)
        canvas.mpl_connect("motion_notify_event", self._on_transport_motion)
        canvas.mpl_connect("button_release_event", self._on_transport_release)

    # ------------------------------------------------------------ légende interactive
    def _arm_legend(self, leg, entries: list):
        """Rend cliquables le texte et le symbole de chaque entrée de légende qui a des clés.
        Les textes et symboles d'une légende sont dans l'ordre des handles passés à legend()."""
        handles = getattr(leg, "legend_handles", None)
        if handles is None:                                   # matplotlib < 3.7
            handles = leg.legendHandles
        for (_, keys), txt, hd in zip(entries, leg.get_texts(), handles):
            if keys is None:
                continue
            txt.set_picker(True)
            hd.set_picker(True if isinstance(hd, Patch) else LEGEND_PICK_RADIUS)
            for art in (txt, hd):
                self._leg_pick[art] = (leg, keys)
            self._leg_items.append((keys, [txt, hd]))

    def _refresh_legend_style(self):
        """Entrées de légende grisées quand leurs artistes sont masqués."""
        for keys, arts in self._leg_items:
            alpha = LEGEND_HIDDEN_ALPHA if keys[0] in self.hidden else 1.0
            for art in arts:
                art.set_alpha(alpha)

    def _on_pick(self, event):
        """Clic sur une entrée de légende : bascule la visibilité de ses artistes (dans les deux vues,
        l'état étant porté par self.hidden)."""
        info = self._leg_pick.get(event.artist)
        if info is None:
            return
        leg, keys = info
        if not leg.get_visible():                             # la légende de l'autre vue est masquée
            return
        if getattr(event.mouseevent, "button", 1) != 1:
            return
        if keys[0] in self.hidden:
            self.hidden.difference_update(keys)
        else:
            self.hidden.update(keys)
        self._refresh_legend_style()
        self._redraw_map_now()                                # applique tout de suite (même en pause)
        self.blitter.invalidate()                             # la légende est dans le fond en cache

    def _apply_hidden_normal(self, entry: dict):
        """Carte normale : applique self.hidden. Les artistes dont la visibilité n'est pas recalculée
        à chaque image sont rétablis quand ils ne sont plus masqués."""
        for key in self.NORMAL_ARTISTS:
            if key in self.hidden:
                entry[key].set_visible(False)
            elif key in self.STATIC_ARTISTS:
                entry[key].set_visible(True)

    def _apply_hidden_debug(self, arts: dict):
        """SIM DEBUG : applique self.hidden (les flèches sont déjà (dé)masquées à chaque image par
        _set_arrow / _set_arc ; on ne fait que forcer le masquage)."""
        for key in self.hidden:
            if key in arts:
                arts[key].set_visible(False)

    def _hug_map(self, _event=None):
        """Recolle la rangée de contrôles au-dessus de la carte et la légende en dessous,
        à la largeur réelle de la carte (appelée au démarrage et à chaque redimensionnement)."""
        self.ax_map.apply_aspect()
        p = self.ax_map.get_position()
        y_top = p.y1 + 0.010
        bw, gap = 0.20 * p.width, 0.012 * p.width
        x = p.x0
        for ax in (*self.button_axes.values(), self.ax_follow):   # Terrain, Costmap, Suivre USV
            ax.set_position([x, y_top, bw, BUTTON_H])
            x += bw + gap
        zw, half = 0.05 * p.width, (BUTTON_H - 0.002) / 2          # pile + / − (deux demi-hauteurs)
        self.zoom_axes["in"].set_position([x, y_top + BUTTON_H - half, zw, half])
        self.zoom_axes["out"].set_position([x, y_top, zw, half])
        x += zw + gap
        vw = 0.11 * p.width                                        # valeur du zoom
        self.ax_zoom.set_position([x, y_top, vw, BUTTON_H])
        x += vw + gap
        self.ax_clock.set_position([x, y_top, max(p.x1 - x, 0.01), BUTTON_H])
        y_leg = p.y0 - 0.050 - LEGEND_H
        self.ax_leg.set_position([p.x0, y_leg, p.width, LEGEND_H])
        if self.replay is not None:                                # barre de lecture sous la légende
            self.ax_transport.set_position([p.x0, y_leg - 0.008 - TRANSPORT_AXIS_H, p.width, TRANSPORT_AXIS_H])

    # ------------------------------------------------------------ panneau latéral
    def setup_panel(self):
        """Squelette du panneau latéral : en-tête permanent (nom + id de l'USV à gauche, boutons radio
        de sélection à droite), boutons de mode juste en dessous ; le reste (tableau de bord + graphes)
        est reconstruit par _build_panel."""
        sc = self.ui_scale
        self.card = self._side.subgridspec(2, 1, height_ratios=[0.30, 9.4], hspace=0.14)

        ax_h = self.fig.add_subplot(self.card[0])
        ax_h.axis("off")
        ax_h.set_xlim(0, 1)
        ax_h.set_ylim(0, 1)
        self.header_text = ax_h.text(0.0, 0.5, "", color=TEXT, fontsize=16 * sc,
                                     fontweight="bold", va="center")
        self.header_line, = ax_h.plot([0, 1], [0, 0], color=TEXT, lw=2.5, solid_capstyle="butt",
                                      clip_on=False)

        # boutons radio : axe transparent posé sur la moitié droite de l'en-tête
        pos = self.card[0].get_position(self.fig)
        self.ax_radio = self.fig.add_axes([pos.x0 + RADIO_X * pos.width, pos.y0,
                                           (1.0 - RADIO_X) * pos.width, pos.height])
        self.ax_radio.patch.set_alpha(0.0)
        self._draw_radio()
        self._setup_mode_buttons(pos)

    def _setup_mode_buttons(self, header_pos):
        """Sous l'en-tête : à gauche GCS / SIM DEBUG, à droite les pages de la vue debug."""
        y = header_pos.y0 - 0.008 - MODE_BUTTON_H
        w = header_pos.width

        def make(x, width, label, callback):
            ax = self.fig.add_axes([x, y, width, MODE_BUTTON_H])
            btn = Button(ax, label, color=BTN_OFF, hovercolor=BTN_HOVER)
            btn.label.set_color(TEXT)
            btn.label.set_fontsize(9.5 * self.ui_scale)
            for spine in ax.spines.values():
                spine.set_color(BORDER)
            btn.on_clicked(callback)
            return btn

        for i, (key, label) in enumerate(PANEL_MODES.items()):
            self.mode_buttons[key] = make(header_pos.x0 + i * 0.19 * w, 0.18 * w, label,
                                          lambda _e, key=key: self.set_panel_mode(key))
        x_pages = header_pos.x0 + w * (1.0 - 0.17 * len(DEBUG_PAGES) + 0.01)
        for i, (key, label) in enumerate(DEBUG_PAGES.items()):
            self.page_buttons[key] = make(x_pages + i * 0.17 * w, 0.16 * w, label,
                                          lambda _e, key=key: self.set_debug_page(key))
        self._refresh_mode_buttons()

    def _refresh_mode_buttons(self):
        for buttons, current in ((self.mode_buttons, self.panel_mode), (self.page_buttons, self.debug_page)):
            for key, btn in buttons.items():
                active = key == current
                btn.color = BTN_ON if active else BTN_OFF
                btn.hovercolor = BTN_ON if active else BTN_HOVER
                btn.ax.set_facecolor(btn.color)
        for btn in self.page_buttons.values():           # pages : visibles et actives en mode debug seulement
            btn.ax.set_visible(self.panel_mode == "debug")
            btn.set_active(self.panel_mode == "debug")

    def set_panel_mode(self, mode: str, notify: bool = True):
        """Bascule GCS / SIM DEBUG. Le mode est partagé : le panneau change de contenu et la carte passe
        en vue SIM DEBUG (USV centré + vecteurs). En mode séparé, le changement est transmis à l'autre
        fenêtre (notify=False pour un changement reçu de l'autre fenêtre)."""
        if mode == self.panel_mode:
            return
        self.panel_mode = mode
        if self.has_panel:
            self._refresh_mode_buttons()
            self._rebuild_panel()
        if self.has_map:
            self._apply_map_mode()
        if notify and self._q_out is not None:
            try:
                self._q_out.put_nowait(("mode", mode))
            except queue.Full:
                pass

    def set_debug_page(self, page: str):
        if page == self.debug_page:
            return
        self.debug_page = page
        self._refresh_mode_buttons()
        if self.panel_mode == "debug":
            self._rebuild_panel()

    def _rebuild_panel(self):
        """Reconstruit le panneau et le remplit aussitôt (même si la simulation est en pause)."""
        if self.selected_id is None:
            return
        self._build_panel()
        self._render_panel()
        if self.role == "panel":
            self.fig.canvas.draw_idle()
        else:
            self.blitter.invalidate()

    def _render_panel(self):
        """Met à jour les artistes du panneau d'après le dernier snapshot connu."""
        snap = self._last_snap
        if snap is None or not self.panel:
            return
        asset = next((a for a in snap["assets"] if a["id"] == self.selected_id), None)
        if asset is not None:
            self._update_panel(self.artists[self.selected_id], asset, snap)

    def _draw_radio(self):
        """Dessine les boutons radio (un par USV, alignés horizontalement, dans la couleur de l'USV)."""
        ax = self.ax_radio
        ax.clear()
        ax.set_axis_off()
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.patch.set_alpha(0.0)
        self._radio_items = list(self.artists)
        n = len(self._radio_items)
        if n == 0:
            return
        cell = 1.0 / n
        fs = 11.0 * self.ui_scale if n <= 4 else 9.0 * self.ui_scale
        for i, aid in enumerate(self._radio_items):
            col = self.artists[aid]["color"]
            active = aid == self.selected_id
            x = i * cell + 0.03 * cell
            ax.plot([x], [0.5], "o", markersize=12, markerfacecolor="none", markeredgecolor=col,
                    markeredgewidth=1.8, clip_on=False)
            if active:
                ax.plot([x], [0.5], "o", markersize=6.5, color=col, clip_on=False)
            ax.text(x + 0.12 * cell, 0.5, str(aid), color=TEXT if active else TEXT_DIM, fontsize=fs,
                    fontweight="bold" if active else "normal", va="center", ha="left", clip_on=False)

    def _on_click(self, event):
        """Clic sur un bouton radio de l'en-tête : sélectionne l'USV correspondant."""
        if event.button != 1 or event.x is None or not self._radio_items:
            return
        if not self.ax_radio.bbox.contains(event.x, event.y):
            return
        x = self.ax_radio.transAxes.inverted().transform((event.x, event.y))[0]
        i = int(np.clip(np.floor(x * len(self._radio_items)), 0, len(self._radio_items) - 1))
        self.select_asset(self._radio_items[i])

    def select_asset(self, asset_id, notify: bool = True):
        """Sélectionne l'USV affiché dans le panneau et suivi par la caméra. En mode séparé, la sélection
        est transmise à l'autre fenêtre (notify=False pour une sélection reçue de l'autre fenêtre)."""
        if asset_id == self.selected_id or asset_id not in self.artists:
            return
        self.selected_id = asset_id
        if self.has_panel:
            self._build_panel()
            self._draw_radio()
            self._render_panel()                        # remplit tout de suite le panneau reconstruit
        if self.has_map and self._centered():
            if self.debug_map:
                self._redraw_map_now()                  # recentre et redessine les vecteurs du nouvel USV
            else:
                self._apply_follow()
        if self.role == "panel":
            self.fig.canvas.draw_idle()
        elif self.blitter is not None:
            self.blitter.invalidate()
        if notify and self._q_out is not None:
            try:
                self._q_out.put_nowait(("select", asset_id))
            except queue.Full:
                pass

    def _new_ax(self, spec, **kwargs):
        """Crée un axe du panneau et le mémorise pour pouvoir le détruire au changement d'USV."""
        ax = self.fig.add_subplot(spec, **kwargs)
        self._panel_axes.append(ax)
        return ax

    def _build_panel(self):
        """(Re)construit le corps du panneau (tableau de bord + graphes) pour l'USV sélectionné,
        dans sa couleur et avec ses échelles courantes."""
        for ax in self._panel_axes:
            ax.remove()
        self._panel_axes = []
        entry = self.artists[self.selected_id]
        color = entry["color"]
        self.header_text.set_text(f'{entry["type"]}  {self.selected_id}')
        self.header_text.set_color(color)
        self.header_line.set_color(color)
        if self.panel_mode == "gcs":
            self.panel = self._make_body(color, entry["lims"])
        else:
            self.panel = self._make_debug_body(self.debug_page, color)

    # ------------------------------------------------------------ USV
    def add_asset(self, asset: dict, color: str = None):
        """Crée les artistes carte (si fenêtre de carte) + les données (historiques, échelles ; si panneau)
        d'un USV, et l'ajoute aux boutons radio. Le premier USV reçu est sélectionné.
        Appelable aussi en cours de simulation."""
        slot = len(self.artists)
        color = color or ASSET_COLORS[slot % len(ASSET_COLORS)]
        pose = {k: float(np.nan_to_num(x)) for k, x in _unpack(asset).pose.items()}   # création des artistes
        entry = {"color": color, "type": asset["type"]}

        if self.has_map:
            entry["history"] = deque(maxlen=TRAIL_LEN)
            entry.update(self._make_map_artists(self.ax_map, color, pose))
            entry["dbg_art"] = self._make_debug_artists(self.ax_map, color)   # carte SIM DEBUG
            entry["dbg_peak"] = {"vel": 0.0, "force": 0.0, "rate": 0.0, "moment": 0.0}
            entry["dbg_shown"] = False
            self._apply_entry_mode(entry)
        if self.has_panel:
            entry.update({"hist": deque(), "dbg": deque(),
                          "dirty": set(),       # échelles élargies depuis le dernier rafraîchissement du panneau
                          "lims": {"speed_max": SPEED_MAX, "speed_lo": 0.0}})
        self.artists[asset["id"]] = entry
        if self.selected_id is None:
            self.selected_id = asset["id"]
            if self.has_panel:
                self._build_panel()
        if self.has_panel:
            self._draw_radio()
        return entry

    def _make_map_artists(self, ax, color: str, pose: dict) -> dict:
        """Jeu d'artistes d'un USV sur la carte. Tous sont animés : redessinés seuls par le blitter
        à la cadence de la carte, sans toucher au reste de la fenêtre."""
        arrow = ax.annotate("", xy=(pose["x"], pose["y"]), xytext=_tail(pose), zorder=7,
                            arrowprops=dict(arrowstyle="-|>", color=color, lw=3, mutation_scale=22))
        est_arrow = ax.annotate("", xy=(pose["x"], pose["y"]), xytext=_tail(pose, EST_ARROW_LEN), zorder=9,
                                arrowprops=dict(arrowstyle="-|>", color="white", lw=1.4, mutation_scale=12))
        des_arrow = ax.annotate("", xy=(pose["x"], pose["y"]), xytext=(pose["x"], pose["y"]), zorder=9,
                                arrowprops=dict(arrowstyle="-|>", color=TARGET, lw=1.6, mutation_scale=14))
        des_arrow.set_visible(False)
        trail, = ax.plot([], [], "-", color=color, lw=1.8, alpha=0.7, zorder=5)
        path, = ax.plot([], [], "--", color=color, lw=1.5, alpha=0.9, zorder=5)
        estimate, = ax.plot([], [], "x", color="white", markersize=8, markeredgewidth=2, zorder=8)
        target, = ax.plot([], [], "*", color=TARGET, markersize=16, markeredgecolor="black", zorder=8)
        # annotation_clip=False : sans cela, matplotlib masque l'annotation dès que son point xy (0, 0,
        # jamais mis à jour) sort de la vue, ce qui arrive en vue de suivi zoomée.
        label = ax.annotate("", (0, 0), color=TARGET, fontsize=10, fontweight="bold", zorder=8,
                            annotation_clip=False, clip_on=True)
        eta, = ax.plot([], [], "D", markerfacecolor="none", markeredgecolor=TARGET, markersize=8,
                       markeredgewidth=1.6, zorder=8)
        arts = {"arrow": arrow, "est_arrow": est_arrow, "des_arrow": des_arrow, "trail": trail, "path": path,
                "estimate": estimate, "target": target, "target_label": label, "eta": eta}
        for a in arts.values():
            self.blitter.add(a)
        return arts

    def _new_arrow(self, ax, color: str, lw: float, ls: str = "-", zorder: float = 10.0):
        """Flèche (annotation) animée, invisible au départ, mise à jour par _set_arrow."""
        arrow = ax.annotate("", xy=(0.0, 0.0), xytext=(0.0, 0.0), zorder=zorder, annotation_clip=False,
                            arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, linestyle=ls,
                                            mutation_scale=14, shrinkA=0, shrinkB=0))
        arrow.set_visible(False)
        self.blitter.add(arrow)
        return arrow

    def _make_debug_artists(self, ax, color: str) -> dict:
        """Artistes de la carte SIM DEBUG d'un USV : coque, vecteurs cinématiques (u, v, SOG, estimée, cap
        désiré, ν_des), forces (propulsion, hydro, Coriolis, total), poussée appliquée / commandée et arcs de
        rotation (r, r_des, N).
        Tous sont animés et invisibles tant que la carte n'est pas en mode SIM DEBUG."""
        hull = Polygon(np.zeros((5, 2)), closed=True, facecolor=color, edgecolor="white",
                       linewidth=1.4, alpha=0.95, zorder=7)
        ax.add_patch(hull)
        hull.set_visible(False)
        self.blitter.add(hull)
        trace, = ax.plot([], [], "-", color=color, lw=1.6, alpha=0.7, zorder=6)
        trace.set_visible(False)
        self.blitter.add(trace)
        arts = {"hull": hull, "trace": trace}
        specs = (   # clé, couleur, épaisseur, style, zorder
            ("u", V_U, 2.4, "-", 10.0), ("v", V_V, 2.4, "-", 10.0), ("sog", V_SOG, 3.4, "-", 11.0),
            ("vest", V_EST, 1.8, ":", 10.0), ("des", TARGET, 2.2, "-", 10.0),
            ("P", F_PROP, 2.4, "-", 10.0), ("H", F_HYDRO, 2.4, "-", 10.0), ("C", F_COR, 2.4, "-", 10.0),
            ("T", F_TOT, 3.0, "--", 11.0),
            ("thr", THR_COLOR, 3.4, "-", 11.2), ("thr_cmd", TARGET, 1.2, ":", 11.4),
            ("nudes", TARGET, 2.0, ":", 11.3),
            ("r_head", V_R, 2.2, "-", 10.0), ("rd_head", TARGET, 1.6, "-", 10.0),
            ("N_head", F_TOT, 2.0, "--", 10.0),
        )
        for key, c, lw, ls, z in specs:
            arts[key] = self._new_arrow(ax, c, lw, ls, z)
        r_arc, = ax.plot([], [], "-", color=V_R, lw=2.2, zorder=9)
        n_arc, = ax.plot([], [], "--", color=F_TOT, lw=2.0, zorder=9)
        rd_arc, = ax.plot([], [], "--", color=TARGET, lw=1.6, zorder=9)
        for key, line in (("r_arc", r_arc), ("N_arc", n_arc), ("rd_arc", rd_arc)):
            line.set_visible(False)
            self.blitter.add(line)
            arts[key] = line
        return arts

    def _apply_entry_mode(self, entry: dict):
        """Met la visibilité des artistes d'un USV en accord avec le mode de la carte. En mode normal,
        la visibilité des flèches de cap, de la cible, etc. est rétablie à chaque image."""
        if self.debug_map:
            for key in self.NORMAL_ARTISTS:
                entry[key].set_visible(False)
        else:
            for key in ("arrow", "trail", "path", "estimate"):
                entry[key].set_visible(True)
        for art in entry["dbg_art"].values():
            art.set_visible(False)
        entry["dbg_shown"] = False

    # ------------------------------------------------------- helpers de carte USV
    @staticmethod
    def _speed_ylim(lims: dict) -> tuple[float, float]:
        lo, hi = lims["speed_lo"], lims["speed_max"]
        span = hi - lo
        return lo - 0.08 * span, hi + 0.05 * span

    @staticmethod
    def _speed_bar_ylim(lims: dict) -> tuple[float, float]:
        hi = lims["speed_max"]
        return min(lims["speed_lo"], -0.25 * hi) * 1.1, hi * BAR_HEADROOM

    @staticmethod
    def _panel_style(ax, title: str, color: str, sc: float, text: bool = False):
        """Style commun d'un panneau de carte : fond, cadre de la couleur de l'USV, titre de rubrique.
        text=True : panneau de texte (axes 0-1 sans graduations). Renvoie l'objet titre."""
        ax.set_facecolor(BG_CARD)
        for s in ax.spines.values():
            s.set_color(color)
            s.set_linewidth(1.2)
        if text:
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.set_xticks([])
            ax.set_yticks([])
        return ax.set_title(title, loc="left", color=color, fontsize=9.5 * sc,
                            fontweight="bold", pad=4)

    @staticmethod
    def _make_rows(ax, rows: list, sc: float, fs: float = 11.5, meaning_x: float = 0.21) -> list:
        """Lignes « symbole | signification ........ valeur » réparties sur la hauteur du panneau.
        rows : liste de (symbole, signification) ; le symbole peut être du mathtext (entre signes dollar).
        Tout est aligné sur la même ligne de base. Renvoie les objets texte des valeurs."""
        n = len(rows)
        step = 0.92 / n
        values = []
        for i, (symbol, meaning) in enumerate(rows):
            top = 0.97 - i * step
            base = top - 0.68 * step
            if i:
                ax.plot([0.03, 0.97], [top, top], color=BORDER, lw=0.6, alpha=0.5, transform=ax.transAxes)
            ax.text(0.04, base, symbol, transform=ax.transAxes, color=TEXT, fontsize=(fs + 1) * sc,
                    va="baseline")
            ax.text(meaning_x, base, meaning, transform=ax.transAxes, color=TEXT_DIM, fontsize=(fs - 2.0) * sc,
                    va="baseline")
            values.append(ax.text(0.96, base, "", transform=ax.transAxes, color=TEXT, fontsize=fs * sc,
                                  ha="right", va="baseline", family="monospace", fontweight="bold"))
        return values

    def _make_bars(self, ax, title: str, labels: list, colors: list, ylim: tuple,
                   color: str, sc: float):
        """Histogramme instantané (une barre par grandeur, valeur écrite au bout de la barre)."""
        title_obj = self._panel_style(ax, title, color, sc)
        n = len(labels)
        ax.set_xlim(-0.6, n - 0.4)
        ax.set_ylim(*ylim)
        ax.set_axisbelow(True)
        ax.grid(True, axis="y", linestyle="--", alpha=0.25, color="white")
        bars = ax.bar(range(n), [0] * n, width=0.65, color=colors,
                      edgecolor="white", linewidth=0.8, zorder=3)
        ax.axhline(0, color=TEXT, lw=1, zorder=4)
        ax.set_xticks(range(n))
        ax.set_xticklabels(labels)
        ax.tick_params(colors=TEXT, labelsize=9 * sc)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        texts = [ax.text(i, 0, "", ha="center", va="bottom", color=TEXT, fontsize=9.5 * sc,
                         family="monospace", zorder=5, clip_on=False) for i in range(n)]
        return list(bars.patches), texts, title_obj

    @staticmethod
    def _set_bars(bars: list, texts: list, values) -> None:
        for rect, txt, val in zip(bars, texts, values):
            if not np.isfinite(val):                    # valeur absente (ex. pas de consigne) : barre vide
                rect.set_height(0.0)
                txt.set_text("--")
                txt.set_position((rect.get_x() + rect.get_width() / 2.0, 0.0))
                txt.set_va("bottom")
                continue
            rect.set_height(val)
            txt.set_text(f"{val:+.2f}")
            txt.set_position((rect.get_x() + rect.get_width() / 2.0, val))
            txt.set_va("bottom" if val >= 0 else "top")

    def _make_history(self, ax, title: str, color: str, sc: float, ylim: tuple) -> None:
        """Style d'un graphe temporel glissant."""
        self._panel_style(ax, title, color, sc)
        ax.grid(True, linestyle="--", alpha=0.25, color="white")
        ax.set_axisbelow(True)
        ax.tick_params(colors=TEXT, labelsize=8.5 * sc, pad=2)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.set_ylim(*ylim)

    # ------------------------------------------------------------ corps du panneau
    def _make_body(self, color: str, lims: dict) -> dict:
        """Corps du panneau de l'USV sélectionné, de haut en bas :
          tableau de bord : ESTIMATED SPEED (bandeau pleine largeur : vitesse estimée + jauge)
                            MISSION STATUS  | ERRORS   (cible, η_des, ν_des | erreurs de suivi et d'estimation)
                            GROUND TRUTH    | BELIEF   (x, y, ψ, u, v, r, β | x̂, ŷ, ψ̂, û, v̂, r̂, β̂)
          graphes         : [instantané | historique 30 s] pour
                            THRUST (T), AZIMUTH (α), SPEEDS (u, û, u_des).
        Les axes sont créés par _new_ax pour pouvoir être détruits au changement d'USV."""
        sc = self.ui_scale
        body = self.card[1].subgridspec(2, 1, height_ratios=[4.9, 4.5], hspace=0.13)
        dash = body[0].subgridspec(3, 2, height_ratios=[1.0, 1.75, 1.55], hspace=0.42, wspace=0.12)
        graphs = body[1].subgridspec(3, 2, width_ratios=[1.0, 2.6], height_ratios=[0.85, 1.6, 0.85],
                                     hspace=0.5, wspace=0.18)

        # ---------------- Dashboard ----------------
        ax_v = self._new_ax(dash[0, :])        # vitesse estimée + jauge (bandeau pleine largeur)
        ax_n = self._new_ax(dash[1, 0])        # mission : cible, consignes
        ax_k = self._new_ax(dash[2, 0])        # vérité terrain (simulateur)
        ax_e = self._new_ax(dash[2, 1])        # croyance / estimation (brain)
        self._panel_style(ax_v, "ESTIMATED SPEED", color, sc, text=True)
        self._panel_style(ax_n, "MISSION STATUS", color, sc, text=True)
        self._panel_style(ax_k, "GROUND TRUTH · body", color, sc, text=True)
        self._panel_style(ax_e, "BELIEF · brain", color, sc, text=True)

        # -- Speed: value, gauge, setpoint (bandeau horizontal)
        tax = ax_v.transAxes
        speed = ax_v.text(0.03, 0.55, "", transform=tax, color=TEXT, fontsize=26 * sc, fontweight="bold",
                          family="monospace", va="center")
        speed_kn = ax_v.text(0.37, 0.55, "", transform=tax, color=TEXT_DIM, fontsize=13 * sc,
                             family="monospace", ha="right", va="center")
        gx, gy, gw, gh = self.GAUGE
        gauge_lbl = ax_v.text(gx, gy - 0.09, "", transform=tax, color=TEXT_DIM, fontsize=10.5 * sc,
                              family="monospace", va="top")
        gauge_scale = ax_v.text(gx + gw, gy - 0.09, "", transform=tax, color=TEXT_DIM, fontsize=10.5 * sc,
                                family="monospace", ha="right", va="top")
        ax_v.add_patch(Rectangle((gx, gy), gw, gh, transform=tax, facecolor=GAUGE_BG,
                                 edgecolor=BORDER, lw=0.8, zorder=2))
        gauge_fill = ax_v.add_patch(Rectangle((gx, gy), 0.0, gh, transform=tax,
                                              facecolor=color, edgecolor="none", zorder=3))
        gauge_sp, = ax_v.plot([gx, gx], [gy - 0.07, gy + gh + 0.07], color=TARGET, lw=2.5,
                              transform=tax, zorder=5, solid_capstyle="butt")
        gauge_sp.set_visible(False)

        # -- Text sections: (variable, meaning) -> value
        rows_n = self._make_rows(ax_n, [
            ("WP", "Waypoint (cur / total)"),
            (r"$x_t,\ y_t$", "Target position"),
            (r"$d_t$", "Distance to target"),
            (r"$x_d,\ y_d$", "η des position"),
            (r"$\psi_{des}$", "η des heading"),
        ] + ([(r"$\nu_{des}$", "ν des (u, v, r)")] if SHOW_NU_TAU_DES else []), sc)
        rows_er = self._make_table(
            dash[1, 1], "ERRORS · tracking / estimation", ["des − est", "est − true"],
            ["Position [m]", "Heading ψ [°]", "Surge u [m/s]", "Sway v [m/s]", "Yaw r [°/s]"],
            color, label_w=0.38, note="Tracking: η (position, ψ)" + (" · ν (u, v, r)" if SHOW_NU_TAU_DES else ""))
        rows_k = self._make_rows(ax_k, [
            (r"$x,\ y$", "Position"),
            (r"$\psi$", "Heading"),
            (r"$u$", "Surge speed (forward)"),
            (r"$v$", "Sway speed (lateral)"),
            (r"$r$", "Yaw rate"),
            (r"$\beta$", "Drift angle"),
        ], sc)
        rows_e = self._make_rows(ax_e, [
            (r"$\hat{x},\ \hat{y}$", "Position"),
            (r"$\hat{\psi}$", "Heading"),
            (r"$\hat{u}$", "Surge speed (forward)"),
            (r"$\hat{v}$", "Sway speed (lateral)"),
            (r"$\hat{r}$", "Yaw rate"),
            (r"$\hat{\beta}$", "Drift angle"),
        ], sc)

        # ---------------- Graphs: instantaneous values (left) ----------------
        ax_tm = self._new_ax(graphs[0, 0])
        ax_am = self._new_ax(graphs[1, 0])
        ax_sm = self._new_ax(graphs[2, 0])
        t_max = self.vehicle["T_max"]                       # échelles fixes : pas d'auto-élargissement
        a_max = np.degrees(self.vehicle["alpha_max"])

        # -- barre T ∈ [0, T_max], commande en marqueur
        thrust_bars, thrust_texts, thrust_title = self._make_bars(
            ax_tm, "THRUST", ["T"], [THR_COLOR], (0.0, t_max * BAR_HEADROOM), color, sc)
        ax_tm.set_xlim(-0.8, 0.8)
        ax_tm.axhline(t_max, color=BAD_COLOR, lw=1.0, ls=":")
        thrust_cmd, = ax_tm.plot([], [], color=TARGET, lw=2.5, zorder=6, solid_capstyle="butt")

        # -- jauge α : cadran vu de dessus (haut = axe longitudinal, α positif antihoraire)
        self._panel_style(ax_am, "AZIMUTH α · ψ err", color, sc, text=True)
        card_a = ax_am                                      # textes dans les marges du cadre
        ax_am = card_a.inset_axes([0.0, 0.01, 1.0, 0.98])   # repère carré dans le cadre (détruit avec lui)
        ax_am.set_axis_off()
        ax_am.set_xlim(-1.75, 1.75)
        ax_am.set_ylim(-1.75, 1.75)
        ax_am.set_aspect("equal", adjustable="box")
        # -- cercle trigonométrique 360° : ψ_des - ψ̂ (0° = haut, positif antihoraire, comme α)
        th = np.linspace(0.0, 2.0 * np.pi, 181)
        ax_am.plot(1.38 * np.cos(th), 1.38 * np.sin(th), color=BORDER, lw=1.0, zorder=1)
        for ang, lbl in ((0, "0°"), (90, "+90"), (180, "180"), (-90, "−90")):
            c, s_ = np.cos(np.radians(90 + ang)), np.sin(np.radians(90 + ang))
            ax_am.plot([1.32 * c, 1.44 * c], [1.32 * s_, 1.44 * s_], color=TEXT_DIM, lw=1.0, zorder=2)
            ax_am.text(1.62 * c, 1.62 * s_, lbl, color=TEXT_DIM, fontsize=6.5 * sc, ha="center", va="center")
        psi_arc, = ax_am.plot([], [], color=PSI_ERR_COLOR, lw=2.6, zorder=4, solid_capstyle="butt")
        psi_ray, = ax_am.plot([], [], color=PSI_ERR_COLOR, lw=1.0, ls="--", zorder=4)
        psi_dot, = ax_am.plot([], [], "o", color=PSI_ERR_COLOR, markersize=6, zorder=7)
        psi_mirror, = ax_am.plot([], [], "o", color=PSI_ERR_COLOR, markersize=6, zorder=6,      # -ψ err (repère
                                 alpha=0.25, markeredgewidth=0)                                # pour la commande)
        psi_mirror_ray, = ax_am.plot([], [], color=PSI_ERR_COLOR, lw=1.0, ls="--", zorder=4, alpha=0.25)
        ax_am.add_patch(Wedge((0, 0), 1.0, 90.0 - a_max, 90.0 + a_max, width=0.28,
                              facecolor=GAUGE_BG, edgecolor=BORDER, lw=0.8, zorder=2))
        alpha_fill = ax_am.add_patch(Wedge((0, 0), 1.0, 90.0, 90.0, width=0.28,
                                           facecolor=ALPHA_COLOR, edgecolor="none", alpha=0.6, zorder=3))
        ax_am.plot([0, 0], [0.66, 1.08], color=TEXT_DIM, lw=1.0, zorder=4)
        for ang, lbl in ((a_max, f"+{a_max:.0f}°"), (-a_max, f"−{a_max:.0f}°")):
            th = np.radians(90.0 + ang)
            ax_am.text(1.17 * np.cos(th), 1.17 * np.sin(th), lbl, color=TEXT_DIM, fontsize=8 * sc,
                       ha="center", va="center")
        alpha_needle, = ax_am.plot([], [], color=ALPHA_COLOR, lw=3, zorder=5, solid_capstyle="round")
        alpha_cmd, = ax_am.plot([], [], color=TARGET, lw=2.5, zorder=6, solid_capstyle="butt")
        alpha_text = card_a.text(0.025, 0.04, "", transform=card_a.transAxes, color=TEXT, fontsize=8 * sc,
                                 family="monospace", ha="left", va="bottom")
        psi_text = card_a.text(0.975, 0.04, "", transform=card_a.transAxes, color=PSI_ERR_COLOR,
                               fontsize=8 * sc, family="monospace", ha="right", va="bottom")

        vel_bars, vel_texts, _ = self._make_bars(
            ax_sm, "SPEEDS (m/s)", [r"$u$", r"$\hat{u}$", r"$u_{des}$"][:2 + SHOW_NU_TAU_DES], [color, TEXT, TARGET][:2 + SHOW_NU_TAU_DES],
            self._speed_bar_ylim(lims), color, sc)

        # ---------------- Graphs: sliding histories (right) ----------------
        ax_ht = self._new_ax(graphs[0, 1])
        ax_ha = self._new_ax(graphs[1, 1], sharex=ax_ht)
        ax_s = self._new_ax(graphs[2, 1], sharex=ax_ht)
        self._make_history(ax_ht, f"Thrust T ({THRUST_UNIT}) · {HISTORY_S:g} s", color, sc,
                           (-0.06 * t_max, 1.45 * t_max))
        self._make_history(ax_ha, f"Azimuth α (°) · {HISTORY_S:g} s", color, sc, (-1.15 * a_max, 1.7 * a_max))
        self._make_history(ax_s, f"Speeds (m/s) · {HISTORY_S:g} s", color, sc,
                           self._speed_ylim(lims))
        ax_ht.set_xlim(-HISTORY_S, 0)
        ax_ht.set_xticks(np.linspace(-HISTORY_S, 0, 7))
        ax_ht.tick_params(labelbottom=False)        # l'axe des temps n'est écrit que sur le graphe du bas
        ax_ha.tick_params(labelbottom=False)
        ax_s.set_xlabel("time (s)", color=TEXT_DIM, fontsize=8.5 * sc, labelpad=1)
        for ax, level in ((ax_ht, 0.0), (ax_ht, t_max), (ax_ha, a_max), (ax_ha, -a_max)):
            ax.axhline(level, color=BORDER, lw=0.8, ls=":")
        ax_ha.axhline(0, color=TEXT, lw=0.8, alpha=0.6)

        line_tc, = ax_ht.plot([], [], color=TARGET, lw=1.3, ls="--", label="cmd")
        line_t, = ax_ht.plot([], [], color=THR_COLOR, lw=1.6, label="applied")
        line_ac, = ax_ha.plot([], [], color=TARGET, lw=1.3, ls="--", label="cmd")
        line_a, = ax_ha.plot([], [], color=ALPHA_COLOR, lw=1.6, label="applied")
        line_tc.set_zorder(3)                        # la commande reste visible par-dessus l'appliqué
        line_ac.set_zorder(3)
        line_u, = ax_s.plot([], [], color=color, lw=1.8, label=r"$u$ true")
        line_est, = ax_s.plot([], [], color=TEXT, lw=1.2, ls=":", label=r"$\hat{u}$ estimated")
        line_sp, = ax_s.plot([], [], color=TARGET, lw=1.3, ls="--", drawstyle="steps-post",
                             label=r"$u_{des}$ desired" if SHOW_NU_TAU_DES else "_nolegend_")
        for ax, ncol in ((ax_ht, 2), (ax_ha, 2), (ax_s, 3)):
            ax.legend(loc="upper left", ncol=ncol, fontsize=8.5 * sc, frameon=True, facecolor=BG_CARD,
                      edgecolor="none", framealpha=0.7, labelcolor=TEXT, borderaxespad=0.2,
                      handlelength=1.4, columnspacing=1.0)

        return {"dash_speed": speed, "dash_speed_kn": speed_kn,
                "gauge_fill": gauge_fill, "gauge_sp": gauge_sp,
                "gauge_lbl": gauge_lbl, "gauge_scale": gauge_scale,
                "rows_n": rows_n, "rows_er": rows_er, "rows_k": rows_k, "rows_e": rows_e,
                "thrust_bars": thrust_bars, "thrust_texts": thrust_texts, "thrust_title": thrust_title,
                "thrust_cmd": thrust_cmd, "alpha_fill": alpha_fill, "alpha_needle": alpha_needle,
                "alpha_cmd": alpha_cmd, "alpha_text": alpha_text,
                "psi_arc": psi_arc, "psi_ray": psi_ray, "psi_dot": psi_dot, "psi_mirror": psi_mirror, "psi_mirror_ray": psi_mirror_ray, "psi_text": psi_text,
                "ax_vbars": ax_sm, "vel_bars": vel_bars, "vel_texts": vel_texts, "ax_speed": ax_s,
                "line_tc": line_tc, "line_t": line_t, "line_ac": line_ac, "line_a": line_a,
                "line_u": line_u, "line_est": line_est, "line_sp": line_sp}

    # ------------------------------------------------------------ corps du panneau : SIM DEBUG
    def _make_strip(self, spec, title: str, labels: list, color: str) -> list:
        """Bandeau horizontal de valeurs (petit libellé au-dessus, valeur en dessous)."""
        sc = self.ui_scale
        ax = self._new_ax(spec)
        self._panel_style(ax, title, color, sc, text=True)
        values = []
        for i, label in enumerate(labels):
            x = (i + 0.5) / len(labels)
            ax.text(x, 0.73, label, ha="center", va="center", color=TEXT_DIM, fontsize=8 * sc)
            values.append(ax.text(x, 0.30, "--", ha="center", va="center", color=TEXT,
                                  fontsize=10 * sc, family="monospace", fontweight="bold"))
        return values

    def _make_table(self, spec, title: str, columns: list, rows: list, color: str,
                    label_w: float = 0.17, note: str = "") -> list:
        """Tableau de valeurs. Renvoie les objets texte : cells[ligne][colonne]."""
        sc = self.ui_scale
        ax = self._new_ax(spec)
        self._panel_style(ax, title, color, sc, text=True)
        bottom = 0.13 if note else 0.02
        step = (0.98 - bottom) / (len(rows) + 1)
        col_w = (0.99 - label_w) / len(columns)
        right = [label_w + (i + 1) * col_w - 0.006 for i in range(len(columns))]
        for x, name in zip(right, columns):
            ax.text(x, 0.98 - step / 2, name, ha="right", va="center", color=TEXT_DIM, fontsize=8.5 * sc)
        cells = []
        for j, name in enumerate(rows):
            y = 0.98 - (j + 1.5) * step
            ax.plot([0.01, 0.99], [y + step / 2] * 2, color=BORDER, lw=0.6, alpha=0.6)
            ax.text(0.015, y, name, va="center", color=TEXT, fontsize=9 * sc)
            cells.append([ax.text(x, y, "--", ha="right", va="center", color=TEXT, fontsize=9.5 * sc,
                                  family="monospace", fontweight="bold") for x in right])
        if note:
            ax.text(0.015, 0.06, note, va="center", color=TEXT_DIM, fontsize=7.8 * sc)
        return cells

    def _make_debug_body(self, page: str, color: str) -> dict:
        """Vue SIM DEBUG, de haut en bas : état de la simulation, tableaux de valeurs de la page,
        puis (zone séparée) les graphes temporels."""
        sc = self.ui_scale
        ratios = {"forces": [0.6, 1.8, 7.0],
                  "motion": [0.6, 2.4, 0.6, 5.6],
                  "actuators": [0.6, 1.0, 1.35, 1.35, 1.35, 0.6, 4.2]}[page]
        grid = self.card[1].subgridspec(len(ratios), 1, height_ratios=ratios, hspace=0.24)
        p = {"page": page}
        p["status"] = self._make_strip(grid[0], "SIMULATION", [
            "tick k", "sim time", "dt", "clearance", "thrust T", "angle α"], color)

        if page == "forces":
            p["forces"] = self._make_table(
                grid[1], "FORCE BALANCE · body frame",
                ["Propulsion", "Hydro", "Coriolis", "TOTAL = P+H+C", "ν̇ (accel.)", "TOTAL / ν̇"],
                ["X surge [N]", "Y sway [N]", "N yaw [N·m]"], color, label_w=0.14,
                note="TOTAL = Propulsion + Hydro + Coriolis.   TOTAL / ν̇ = apparent mass (kg) "
                     "or inertia (kg·m², computed with rad/s²).")
        elif page == "motion":
            p["state"] = self._make_table(
                grid[1], "STATE · truth vs estimate",
                ["Truth", "Estimate", "Est. − truth", "d/dt (truth)"],
                ["x [m]", "y [m]", "ψ heading [°]", "u surge [m/s]", "v sway [m/s]", "r yaw [°/s]"], color)
            p["kin"] = self._make_strip(grid[2], "KINEMATICS · truth", [
                "SOG m/s", "COG °", "drift β °", "u / u_max", "turn radius", "position est. error"], color)
        else:
            p["act"] = self._make_table(
                grid[1], "ACTUATOR CHAIN · command → thruster",
                ["Command", "Applied", "Applied − cmd", "% of limit"], ["T [N]", "α [°]"], color)
            state_cols = ["Desired", "Estimate", "Des. − est.", "Truth"]
            p["eta"] = self._make_table(grid[2], "CONTROL LOOPS · η (kinematic)", state_cols,
                                        ["x [m]", "y [m]", "ψ [°]"], color)
            p["nu"] = self._make_table(grid[3], "CONTROL LOOPS · ν (dynamic)", state_cols if SHOW_NU_TAU_DES else ["Estimate", "Truth"],
                                       ["u [m/s]", "v [m/s]", "r [°/s]"], color)
            tau_cols = (["τ desired", "T_prop realized", "Realized − des."] if SHOW_NU_TAU_DES
                        else ["T_prop realized"])
            p["tau"] = self._make_table(grid[4], "CONTROL LOOPS · τ", tau_cols,
                                        ["X [N]", "Y [N]", "N [N·m]"], color)
            p["err"] = self._make_strip(grid[5], "ESTIMATION ERRORS · estimate − truth", [
                "position m", "heading °", "u m/s", "v m/s", "r °/s"], color)

        # ---------------- zone des graphes ----------------
        ncols, specs = _DEBUG_PLOTS[page]
        nrows = (len(specs) + ncols - 1) // ncols
        graphs = grid[len(ratios) - 1].subgridspec(nrows, ncols, hspace=0.42, wspace=0.17)
        p["plots"] = []
        first = None
        for i, (title, series, scale, floor) in enumerate(specs):
            row, col = divmod(i, ncols)
            alone = i == len(specs) - 1 and col == 0           # dernier graphe seul sur sa ligne
            ax = self._new_ax(graphs[row, :] if alone else graphs[row, col], sharex=first)
            first = first or ax
            self._panel_style(ax, title, color, sc)
            ax.grid(True, linestyle="--", alpha=0.2, color="white")
            ax.set_axisbelow(True)
            ax.tick_params(colors=TEXT, labelsize=8 * sc, pad=2)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
            lines = [(field, ax.plot([], [], color=c, ls=ls, lw=1.5, label=label)[0])
                     for field, label, c, ls in series]
            if scale != "angle":
                ax.axhline(0, color=TEXT, lw=0.7, alpha=0.5)
            if scale in ("thrust", "alpha"):        # échelle et butées lues dans « vehicle » (fixes)
                lim = (self.vehicle["T_max"] if scale == "thrust" else np.degrees(self.vehicle["alpha_max"]))
                lo = 0.0 if scale == "thrust" else -lim
                for level in (lo, lim):
                    ax.axhline(level, color=BAD_COLOR, lw=1.0, ls=":")
                ax.set_ylim(lo - 0.08 * lim, 1.12 * lim)
            if page != "forces" or i == 0:              # forces : même légende pour les 3 axes
                ax.legend(loc="lower right", bbox_to_anchor=(1.0, 0.99), ncol=len(series),
                          fontsize=7.8 * sc, frameon=False, labelcolor=TEXT, borderaxespad=0.0,
                          handlelength=1.3, handletextpad=0.4, columnspacing=0.8)
            if row == nrows - 1:
                ax.set_xlabel("time (s)", color=TEXT_DIM, fontsize=8 * sc, labelpad=1)
            else:
                ax.tick_params(labelbottom=False)
            p["plots"].append((ax, lines, scale, floor))
        first.set_xlim(-HISTORY_S, 0)
        return p

    # ------------------------------------------------------------ vues
    def set_view(self, name: str):
        """Affiche la couche demandée (terrain SDF ou costmap) et met à jour les boutons."""
        self.current_view = name
        self._apply_map_layers()
        self._refresh_view_buttons()
        self.blitter.invalidate()                       # la carte statique a changé : fond à refaire

    def _apply_map_layers(self):
        """Visibilité de la carte statique : couche choisie + waypoints, sauf en SIM DEBUG (ni map, ni A*)."""
        dbg = self.debug_map
        for key, layers in self.view_layers.items():
            for art in layers:
                art.set_visible(key == self.current_view and not dbg)
        for art in self.wp_artists:
            art.set_visible(not dbg)

    def _refresh_view_buttons(self):
        """Paire de boutons au-dessus de la carte : Terrain / Costmap en GCS, Trace / Pause (Play quand
        l'affichage est en pause) en SIM DEBUG."""
        dbg = self.debug_map
        for key, btn in self.view_buttons.items():
            if dbg:
                if key == "terrain":
                    label, active = "Trace", self.show_trace
                else:
                    label, active = ("Play" if self.paused else "Pause"), self.paused
            else:
                label, active = self._view_labels[key], key == self.current_view
            btn.label.set_text(label)
            btn.color = BTN_ON if active else BTN_OFF
            btn.hovercolor = BTN_ON if active else BTN_HOVER
            btn.ax.set_facecolor(btn.color)
            btn.label.set_color(TEXT)
            btn.set_active(True)

    def _on_view_button(self, key: str):
        """Les deux boutons de gauche changent de rôle avec le mode : GCS = couche de carte,
        SIM DEBUG = Trace (1er) et Pause / Play (2e)."""
        if self.debug_map:
            if key == "terrain":
                self.set_trace(not self.show_trace)
            else:
                self.set_paused(not self.paused)
        else:
            self.set_view(key)

    def _on_follow_button(self):
        """GCS : Follow USV ; SIM DEBUG : USV frame."""
        if self.debug_map:
            self.set_usv_frame(not self.usv_frame)
        else:
            self.set_follow(not self.follow)

    def set_trace(self, on: bool):
        """SIM DEBUG : affiche / masque la trace de l'USV."""
        self.show_trace = bool(on)
        self._refresh_view_buttons()
        self._redraw_map_now()
        self.blitter.invalidate()

    def set_usv_frame(self, on: bool):
        """SIM DEBUG : repère USV. La coque reste fixe, pointant vers le haut ; vecteurs, trace et
        boussole (Nord) tournent autour d'elle."""
        on = bool(on)
        if on == self.usv_frame:
            return
        self.usv_frame = on
        self._apply_axes_style()
        self._refresh_follow_ui()
        self._redraw_map_now()
        self.blitter.invalidate()

    def _apply_axes_style(self):
        """En repère USV, la grille et les graduations du monde ne sont plus alignées avec la vue : masquées."""
        framed = self.frame_on
        if framed:
            self.ax_map.grid(False)
        else:
            self.ax_map.grid(True, linestyle="--", alpha=0.25, color="white")
        self.ax_map.tick_params(labelleft=not framed, labelbottom=not framed,
                                left=not framed, bottom=not framed)

    def set_paused(self, paused: bool, notify: bool = True):
        """Fige / reprend l'AFFICHAGE (la simulation continue). Les données (historiques, traces) continuent
        d'être enregistrées pendant la pause. État partagé entre les deux fenêtres (notify=False pour un
        changement reçu de l'autre fenêtre)."""
        paused = bool(paused)
        if self.replay is not None:                 # replay : la pause fige le CURSEUR (qui vit dans la carte)
            if self.role == "panel":
                self._send_to_map(("pause", paused))
            else:
                self._replay_set_paused(paused)
            return
        if paused == self.paused:
            return
        self.paused = paused
        if self.has_map:
            if not paused:                              # reprise : on rattrape la trace accumulée
                for entry in self.artists.values():
                    entry["history"].extend(entry.pop("held", ()))
            self.clock.set_color(WARN_COLOR if paused else TEXT)
            self._refresh_view_buttons()
            self.blitter.invalidate()
        if notify and self._q_out is not None:
            try:
                self._q_out.put_nowait(("pause", paused))
            except queue.Full:
                pass

    def _apply_map_mode(self):
        """Applique à la carte le mode courant (GCS ou SIM DEBUG) : couches, artistes de chaque USV,
        légende, bloc d'infos, boutons et vue. Appelée à chaque changement de mode du panneau."""
        dbg = self.debug_map
        if dbg:
            self.debug_w = float(np.clip(DEBUG_W0, DEBUG_MIN_W, self.home_w))
        self._apply_map_layers()
        for entry in self.artists.values():
            self._apply_entry_mode(entry)
        for art in (self.dbg_north, self.dbg_north_lbl):
            art.set_visible(False)                      # réaffichés par la mise à jour de la carte SIM DEBUG
        self._apply_axes_style()
        self.dbg_info.set_visible(dbg)
        self.leg_map.set_visible(not dbg)
        self.leg_dbg.set_visible(dbg)
        self._refresh_view_buttons()
        self._refresh_follow_ui()
        if not self._centered():                        # retour à la vue d'ensemble
            self.ax_map.set_xlim(*self.home_xlim)
            self.ax_map.set_ylim(*self.home_ylim)
        self._redraw_map_now()                          # artistes + recentrage (même si la simulation est en pause)
        self.blitter.set_axes_animated(self.ax_map, self._centered())   # invalide aussi le fond

    def _redraw_map_now(self):
        """Remet à jour les artistes de la carte d'après le dernier snapshot, sans attendre le prochain tick
        (changement de mode, de zoom ou d'USV, clic sur la légende pendant une pause). N'ajoute pas de point
        aux traces."""
        snap = self._last_snap or self.get_dynamic_snapshot()
        if snap is None:
            return
        for asset in snap["assets"]:
            entry = self.artists.get(asset["id"])
            if entry is not None:
                self._update_map_artists(entry, asset, record=False)
        if self._centered():
            self._apply_follow(snap)

    # ------------------------------------------------------------ vue de suivi
    def set_follow(self, on: bool):
        """Active / désactive la vue centrée sur l'USV sélectionné (indépendante de la couche affichée).
        En suivi, la carte est un axe « animé » : seule elle est redessinée à chaque image, le reste de
        la fenêtre (boutons, légende, panneau en fenêtre unique) reste dans le fond en cache.
        En SIM DEBUG la vue est déjà centrée : l'état du suivi est mémorisé et reprend à la sortie."""
        on = bool(on)
        if on == self.follow:
            return
        self.follow = on
        if not self.debug_map:
            if on:
                self.follow_w = float(np.clip(FOLLOW_W0, ZOOM_MIN_W, self.home_w))
                self._apply_follow()
            else:                                       # retour à la vue d'ensemble
                self.ax_map.set_xlim(*self.home_xlim)
                self.ax_map.set_ylim(*self.home_ylim)
        self._refresh_follow_ui()
        self.blitter.set_axes_animated(self.ax_map, self._centered())   # invalide aussi le fond

    def zoom(self, factor: float):
        """factor < 1 : zoom avant ; factor > 1 : zoom arrière. Sans effet hors vue centrée
        (suivi ou SIM DEBUG)."""
        if not self._centered():
            return
        if self.debug_map:
            self.debug_w = float(np.clip(self.debug_w * factor, DEBUG_MIN_W, self.home_w))
        else:
            self.follow_w = float(np.clip(self.follow_w * factor, ZOOM_MIN_W, self.home_w))
        self._apply_follow()
        self._refresh_follow_ui()
        if self.debug_map:
            self._redraw_map_now()                      # les flèches sont dimensionnées d'après la largeur de vue
        self.blitter.invalidate()

    def _apply_follow(self, snap=None):
        """Recentre ax_map sur l'USV sélectionné, en gardant le rapport d'aspect de la vue d'ensemble
        (sinon la boîte de la carte, en adjustable='box', se redimensionnerait)."""
        snap = snap or self._last_snap or self.get_dynamic_snapshot()
        if snap is None:
            return
        asset = next((a for a in snap["assets"] if a["id"] == self.selected_id), None)
        pose = None if asset is None else _unpack(asset).pose
        if pose is None or not np.isfinite(pose["x"] + pose["y"]):
            return
        w = self._view_w()
        h = w * self.home_h / self.home_w
        self.ax_map.set_xlim(pose["x"] - w / 2, pose["x"] + w / 2)
        self.ax_map.set_ylim(pose["y"] - h / 2, pose["y"] + h / 2)

    def _refresh_follow_ui(self):
        """Couleur du bouton de suivi (grisé en SIM DEBUG), état des boutons +/− et valeur du zoom."""
        dbg = self.debug_map
        btn = self.follow_button
        on = self.usv_frame if dbg else self.follow
        btn.label.set_text("USV frame" if dbg else "Follow USV")
        btn.color = BTN_ON if on else BTN_OFF
        btn.hovercolor = BTN_ON if on else BTN_HOVER
        btn.ax.set_facecolor(btn.color)
        btn.label.set_color(TEXT)
        btn.set_active(True)
        centered = self._centered()
        for b in self.zoom_buttons.values():
            b.label.set_color(TEXT if centered else TEXT_DIM)
        if centered:
            w = self._view_w()
            self.zoom_text.set_text(f"\u00d7{self.home_w / w:.1f}\n{w:.0f} m")
        else:
            self.zoom_text.set_text("zoom\n--")
        self.zoom_text.set_color(TEXT if centered else TEXT_DIM)

    def _on_key(self, event):
        if self.replay is not None and (self._panel_replay_key(event.key) if self.role == "panel"
                                        else self._replay_key(event.key)):
            return
        if event.key == "tab" and self.selected_id is not None:     # raccourci : USV suivant (les 2 fenêtres)
            ids = list(self.artists)
            self.select_asset(ids[(ids.index(self.selected_id) + 1) % len(ids)])
        elif event.key == "d":                                      # raccourci : GCS / SIM DEBUG (les 2 fenêtres)
            self.set_panel_mode("debug" if self.panel_mode == "gcs" else "gcs")
        elif event.key == " ":                                      # raccourci : pause / play (les 2 fenêtres)
            self.set_paused(not self.paused)
        elif not self.has_map:                                      # fenêtre du panneau : pas d'autre raccourci
            return
        elif event.key == "m" and not self.debug_map:                                      # raccourci : basculer terrain / costmap
            keys = list(self.VIEWS)
            self.set_view(keys[(keys.index(self.current_view) + 1) % len(keys)])
        elif event.key == "t" and self.debug_map:                 # raccourci : trace on/off (SIM DEBUG)
            self.set_trace(not self.show_trace)
        elif event.key == "u" and self.debug_map:                   # raccourci : repère USV on/off (SIM DEBUG)
            self.set_usv_frame(not self.usv_frame)
        elif event.key == "u" and not self.debug_map:               # raccourci : suivi USV on/off
            self.set_follow(not self.follow)
        elif event.key in ("+", "="):                               # zoom avant (vue centrée)
            self.zoom(1.0 / ZOOM_STEP)
        elif event.key in ("-", "_"):                               # zoom arrière (vue centrée)
            self.zoom(ZOOM_STEP)

    # ------------------------------------------------------- plein écran
    def _schedule_fullscreen(self):
        """Passe en plein écran une fois la fenêtre réellement affichée."""
        try:
            self._fs_timer = self.fig.canvas.new_timer(interval=150)
            self._fs_timer.single_shot = True
            self._fs_timer.add_callback(self._go_fullscreen)
            self._fs_timer.start()
        except Exception:
            self._go_fullscreen()

    def _go_fullscreen(self):
        mng = self.fig.canvas.manager
        if mng is None:
            return
        backend = matplotlib.get_backend().lower()
        try:
            if "macosx" not in backend:        # macosx : pas d'API plein écran (bouton vert de la fenêtre)
                mng.full_screen_toggle()
            return
        except Exception:
            pass
        for maximize in (lambda: mng.window.showMaximized(),            # Qt
                         lambda: mng.window.state("zoomed"),            # Tk (Windows)
                         lambda: mng.window.attributes("-zoomed", True)):   # Tk (Linux)
            try:
                maximize()
                return
            except Exception:
                continue

    # ------------------------------------------------- processus du panneau (rôle "map")
    def _spawn_panel(self, snap):
        """Lance le processus du panneau (contexte « spawn » : fork est dangereux avec Qt) et lui envoie
        le premier snapshot, avec lequel il construit son interface."""
        ctx = mp.get_context("spawn")
        self._q_out = ctx.Queue(maxsize=IPC_QUEUE_MAX)      # carte -> panneau (snapshots, sélection, mode, arrêt)
        self._q_in = ctx.Queue()                            # panneau -> carte (sélection, mode)
        params = {"panel_fps": 1.0 / self.panel_dt,
                  "vehicle": self.vehicle}             # le panneau n'a pas accès au snapshot statique
        if self.replay is not None:                    # le panneau relit le run (pas de snapshots perdus en file)
            if self._replay_src is not None:
                params["replay"] = {"run_dir": str(self._replay_src)}
            else:                                      # dossier inconnu : les frames sont copiées dans le processus
                params["replay"] = {"frames": self.replay.frames, "times": self.replay.times}
        self._proc = ctx.Process(target=_panel_process_main, args=(self._q_out, self._q_in, params),
                                 daemon=True, name="usv-panel")
        self._proc.start()
        if snap is not None:
            self._send_snapshot(snap)

    def _send_snapshot(self, snap):
        """Envoie au panneau le snapshot courant, allégé. File pleine : le snapshot est abandonné
        (la carte ne doit jamais attendre le panneau)."""
        if self._proc is None:
            return
        if not self._proc.is_alive():
            if not self._panel_dead_reported:
                self._panel_dead_reported = True
                print(f"[GUI] panel process stopped (exit code {self._proc.exitcode}): the map keeps running alone.")
            return
        payload = {"time": snap["time"], "k": snap.get("k"),
                   "dt": snap.get("dt"),
                   "assets": [_light_asset(a) for a in snap["assets"]]}
        colors = {aid: e["color"] for aid, e in self.artists.items()}
        try:
            self._q_out.put_nowait(("snap", payload, colors))
        except queue.Full:
            pass

    def _poll_ipc(self):
        """(rôle "map") Lit les messages du panneau : sélection d'USV ou changement de mode (GCS / SIM DEBUG)
        faits dans l'autre fenêtre."""
        if self._q_in is None:
            return
        while True:
            try:
                msg = self._q_in.get_nowait()
            except queue.Empty:
                break
            if msg[0] == "select":
                self.select_asset(msg[1], notify=False)
            elif msg[0] == "mode":
                self.set_panel_mode(msg[1], notify=False)
            elif msg[0] == "pause":
                self.set_paused(msg[1], notify=False)
            elif msg[0] == "replay_key" and self.replay is not None:
                self._replay_key(msg[1])

    def _send_to_map(self, msg):
        if self._q_out is not None:
            try:
                self._q_out.put_nowait(msg)
            except queue.Full:
                pass

    def _shutdown_panel(self):
        proc = self._proc
        if proc is None:
            return
        try:
            if proc.is_alive():
                try:
                    self._q_out.put_nowait(("quit",))
                except Exception:
                    pass
                proc.join(timeout=2.0)
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=1.0)
        except Exception:
            pass
        for q in (self._q_out, self._q_in):
            try:
                q.cancel_join_thread()
                q.close()
            except Exception:
                pass

    # ------------------------------------------------- boucle du panneau (rôle "panel")
    def _panel_ingest(self, snap: dict, colors: dict):
        """Intègre un snapshot reçu : crée les nouveaux USV et alimente historiques et échelles
        (à CHAQUE tick reçu, pour que les courbes n'aient pas de trous)."""
        if not self.paused:                             # pause : les données continuent, l'affichage reste figé
            self._last_snap = snap
        for asset in snap["assets"]:
            entry = self.artists.get(asset["id"])
            if entry is None:
                entry = self.add_asset(asset, colors.get(asset["id"]))
            self._update_data(entry, asset, snap["time"])

    def _panel_refresh(self):
        """Met à jour les textes / barres / graphes du panneau d'après le dernier snapshot, puis redessine."""
        if self._last_snap is None or not self.panel:
            return
        self._render_panel()
        self.fig.canvas.draw_idle()

    def _panel_poll(self):
        """Timer du panneau : vide la file (tous les snapshots reçus alimentent les historiques),
        puis ne redessine qu'une fois."""
        got = False
        replay_state = None
        while True:
            try:
                msg = self._q_in.get_nowait()
            except queue.Empty:
                break
            kind = msg[0]
            if kind == "snap":
                self._panel_ingest(msg[1], msg[2])
                got = got or not self.paused
            elif kind == "select":
                self.select_asset(msg[1], notify=False)
            elif kind == "mode":                        # mode GCS / SIM DEBUG changé dans la fenêtre de la carte
                self.set_panel_mode(msg[1], notify=False)
            elif kind == "pause":
                self.set_paused(msg[1], notify=False)
            elif kind == "replay":                      # position de lecture de la carte : seul le dernier compte
                replay_state = msg[1:]
            elif kind == "quit":
                self.timer.stop()
                plt.close(self.fig)
                return
        if replay_state is not None and self.replay is not None:
            got = self._panel_replay_sync(*replay_state) or got
        if got:
            self._panel_refresh()

    # ------------------------------------------------------------ replay : barre de lecture
    def _refresh_transport(self):
        src = self.replay
        x0, x1 = BAR_ZONE
        x = x0 + (x1 - x0) * (src.t_sim / src.t_end if src.t_end > 0 else 0.0)
        self._fill.set_width(x - x0)
        self._marker.set_data([x], [0.53])
        self._time_text.set_text(f"{src.t_sim:6.1f} / {src.t_end:.1f} s")
        self._play_text.set_text("❚❚ Pause" if src.playing else "▶ Play")
        self._play_box.set_facecolor(BTN_ON if src.playing else BTN_OFF)
        for s, patch in zip(SPEEDS, self._speed_boxes):
            patch.set_facecolor(BTN_ON if s == src.speed else BTN_OFF)

    def _axis_x(self, event) -> float:
        return float(self.ax_transport.transAxes.inverted().transform((event.x, event.y))[0])

    def _seek_to_x(self, x: float):
        x0, x1 = BAR_ZONE
        self.replay.seek(float(np.clip((x - x0) / (x1 - x0), 0.0, 1.0)) * self.replay.t_end)

    def _on_transport_press(self, event):
        if event.inaxes is not self.ax_transport or event.button != 1:
            return
        x = self._axis_x(event)
        if PLAY_ZONE[0] <= x <= PLAY_ZONE[1]:
            self.set_paused(not self.paused)
        elif BAR_ZONE[0] - 0.012 <= x <= BAR_ZONE[1] + 0.012:
            self._dragging = True
            self._seek_to_x(x)              # le redessin est fait au prochain tick du timer (coalescé)
        else:
            for i, s in enumerate(SPEEDS):
                if 0.0 <= x - (SPEED_X0 + i * SPEED_STEP) <= SPEED_W:
                    self.replay.set_speed(s)
                    self._refresh_transport()
                    self.blitter.update()

    def _on_transport_motion(self, event):
        # pendant un drag on suit la souris en pixels, même si elle sort de l'axe
        if self._dragging and event.x is not None:
            self._seek_to_x(self._axis_x(event))

    def _on_transport_release(self, event):
        if not self._dragging or event.button != 1:
            return
        self._dragging = False
        self._seen_seek = None              # reconstruction finale, panneau compris

    def _replay_key(self, key) -> bool:
        src = self.replay
        if key in ("left", "right"):
            src.seek(src.t_sim + (SEEK_STEP if key == "right" else -SEEK_STEP))
        elif key and key[-1] in "[]":       # tolère « ctrl+alt+[ » (AltGr sur AZERTY)
            src.step_speed(1 if key[-1] == "]" else -1)
        else:
            return False
        self._refresh_transport()
        self.update()
        self.blitter.update()
        return True

    def _replay_set_paused(self, paused: bool):
        self.replay.pause() if paused else self.replay.play()
        self.update()

    # ------------------------------------------------------------ replay : lecture et historiques
    def _replay_advance(self) -> bool:
        """Appelée en tête de update(). True s'il y a une nouvelle frame à dessiner."""
        src = self.replay
        now = time.perf_counter()
        wall_dt = 0.0 if self._wall is None else now - self._wall
        self._wall = now
        if not self._dragging:
            src.tick(wall_dt)

        i = src.k_index
        forced = self._seen_seek is None
        jumped = forced or (src.seek_count != self._seen_seek and i != self._last_i)
        self._seen_seek = src.seek_count
        changed = jumped or i != self._last_i
        if jumped:
            self._reset_history(src.t_sim)
            # drag : panneau non redessiné (rendu complet trop lent) ; sinon redessin immédiat
            self._last_panel_t = float("inf") if self._dragging else 0.0
        elif changed:
            for j in range(self._last_i + 1, i):    # frames sautées : historiques seulement
                self._feed(src.frames[j])
        self._last_i = i

        self._refresh_transport()
        if src.playing != self._seen_playing:
            self._seen_playing = src.playing
            self.clock.set_color(TEXT if src.playing else WARN_COLOR)
            self._refresh_view_buttons()
            if not src.playing and not self._dragging:
                self._render_panel()
                self._last_panel_t = 0.0
            self.blitter.invalidate()
        if self.role == "map":
            self._send_replay_state()
        return changed

    def _send_replay_state(self):
        """(rôle "map") Position de lecture envoyée au panneau, seulement quand elle change."""
        src = self.replay
        state = (src.k_index, src.seek_count, src.playing, src.speed)
        if state == self._sent_replay or self._q_out is None:
            return
        try:
            self._q_out.put_nowait(("replay", src.t_sim, src.seek_count, src.playing, src.speed))
            self._sent_replay = state
        except queue.Full:
            pass                                    # réessayé au prochain tick : l'état est idempotent

    def _panel_replay_key(self, key) -> bool:
        """(rôle "panel") Flèches et [ ] : transmis à la carte, qui possède le curseur."""
        if key in ("left", "right") or (key and key[-1] in "[]"):
            self._send_to_map(("replay_key", key))
            return True
        return False

    def _panel_replay_sync(self, t_sim: float, seek_count: int, playing: bool, speed: float) -> bool:
        """(rôle "panel") Amène les historiques à la position de la carte : frames intermédiaires nourries une
        à une (pas de trou dans les courbes), reconstruction complète après un seek. True si le panneau
        a changé et doit être redessiné."""
        src = self.replay
        src.t_sim, src.playing, src.speed = t_sim, playing, speed
        i = src.k_index
        jumped = self._rp_seen_seek is None or seek_count != self._rp_seen_seek or i < self._rp_last_i
        if not jumped and i == self._rp_last_i:
            return False
        if jumped:
            self._reset_history(t_sim)                      # frames [début, i[
            first = i
        else:
            first = self._rp_last_i + 1
        for j in range(first, i + 1):
            self._feed(src.frames[j])
        src.seek_count = self._rp_seen_seek = seek_count
        self._rp_last_i = i
        self._last_snap = src.frames[i]
        return True
    def _feed(self, frame: dict, data: bool = True):
        """Frame consommée sans être dessinée : trace carte, et historiques du panneau si data."""
        _add_total_force(frame)
        for asset in frame["assets"]:
            entry = self.artists.get(asset["id"]) or self.add_asset(asset)
            if self.has_map:
                pose = _unpack(asset).pose
                entry["history"].append((pose["x"], pose["y"]))
            if data and self.has_panel:
                self._update_data(entry, asset, frame["time"])

    def _reset_history(self, t_target: float):
        """Vide les historiques et les reconstruit jusqu'à la frame précédant t_target ; la frame
        cible passe ensuite par le chemin normal de update(). Les artistes ne sont pas recréés."""
        src = self.replay
        end = src.index_at(t_target)
        hist_start = int(np.searchsorted(src.times, src.times[end] - HISTORY_S))
        for entry in self.artists.values():
            for key in ("history", "hist", "dbg"):
                if key in entry:                    # selon le rôle : carte (history) et / ou panneau (hist, dbg)
                    entry[key].clear()
        start = min(hist_start, max(0, end + 1 - TRAIL_LEN)) if self.has_map else hist_start
        for i in range(start, end):
            # au-delà de la fenêtre des graphes, seul le point de trace sert (seek plus rapide)
            self._feed(src.frames[i], data=i >= hist_start)
        self._last_k = None

    # ----------------------------------------------------------- update
    def run(self):
        # Timer maison + blitting (FuncAnimation forcerait un rendu complet de la figure à chaque image).
        self.timer = self.fig.canvas.new_timer(
            interval=int((self.panel_dt if self.role == "panel" else self.dt) * 1000))
        self.timer.add_callback(self._panel_poll if self.role == "panel" else self.update)
        self.timer.start()
        if AUTO_PLACE_WINDOWS and self.role in ("map", "panel"):
            _place_window(self.fig, "left" if self.role == "map" else "right")
        elif FULLSCREEN and self.role == "all":
            self._schedule_fullscreen()
        try:
            plt.show()
        finally:
            self._shutdown_panel()

    def update(self, _=None):
        if self.role == "map":
            self._poll_ipc()                        # sélection / mode choisis dans la fenêtre du panneau
        if self.replay is not None and not self._replay_advance():
            return
        snap = self.get_dynamic_snapshot()
        if snap is None:
            return
        # Rendu et simulation ne sont pas synchronisés : on ne traite que les NOUVEAUX ticks,
        # sinon les traces et historiques recevraient des points dupliqués.
        k = snap.get("k")
        if k is not None:
            if k == self._last_k:
                return
            self._last_k = k

        if self.paused and self.replay is None:                             # affichage figé : on garde les données, pas le rendu
            t_now = snap["time"]
            for asset in snap["assets"]:
                entry = self.artists.get(asset["id"])
                if entry is None:
                    entry = self.add_asset(asset)
                pose = _unpack(asset).pose
                entry.setdefault("held", []).append((pose["x"], pose["y"]))   # trace rattrapée à la reprise
                if self.has_panel:
                    self._update_data(entry, asset, t_now)
            if self.role == "map":
                self._send_snapshot(snap)           # le panneau continue d'enregistrer ses historiques
            return

        # Fenêtre unique : le panneau n'est rafraîchi (et la figure entière redessinée) qu'à PANEL_FPS ;
        # entre deux, seuls les éléments animés de la carte sont redessinés (blitting).
        panel_due = False
        if self.role == "all":
            now = time.perf_counter()
            if now - self._last_panel_t >= self.panel_dt:
                self._last_panel_t = now
                panel_due = True

        t_now = snap["time"]
        self._last_snap = snap
        self.clock.set_text(f"t = {t_now:.1f} s")
        for asset in snap["assets"]:
            entry = self.artists.get(asset["id"])
            if entry is None:                       # nouvel USV arrivé en cours de simulation
                entry = self.add_asset(asset)
            self._update_map_artists(entry, asset)
            if self.has_panel:                      # rôle "all" : données à chaque tick, panneau à PANEL_FPS
                self._update_data(entry, asset, t_now)
                if panel_due and asset["id"] == self.selected_id and self.panel:
                    self._update_panel(entry, asset, snap)
        if self._centered():                        # vue de suivi / SIM DEBUG : recentrage à chaque image
            self._apply_follow(snap)

        if self.role == "map" and self.replay is None:
            self._send_snapshot(snap)               # le panneau (autre processus) fait le reste

        if panel_due:
            self.fig.canvas.draw_idle()             # rendu complet : panneau à jour, fond recapturé
        else:
            self.blitter.update()                   # redessin partiel : carte animée + horloge

    def _update_map_artists(self, entry: dict, asset: dict, record: bool = True):
        """Met à jour, pour TOUS les USV et à chaque tick, les artistes de la carte (animés :
        redessinés seuls par le blitter). record=False : redessin sans ajouter de point à la trace.
        En SIM DEBUG, seule la carte de debug de l'USV sélectionné est mise à jour.
        Les artistes masqués par la légende (self.hidden) sont forcés invisibles en fin de mise à jour,
        car la visibilité de certains est recalculée à chaque image."""
        d = _unpack(asset)
        pose = d.pose
        if record:
            entry["history"].append((pose["x"], pose["y"]))     # la trace continue d'être enregistrée en SIM DEBUG
        if self.debug_map:
            self._update_map_debug(entry, asset, d)
            return

        est, tgt, psi_des = d.est, d.tgt, d.psi_des

        has_pose = bool(np.isfinite(pose["x"] + pose["y"] + pose["psi_rad"]))
        entry["arrow"].set_visible(has_pose)
        if has_pose:
            entry["arrow"].set_position(_tail(pose))
            entry["arrow"].xy = (pose["x"], pose["y"])
        has_xy = bool(np.isfinite(est["x"]) and np.isfinite(est["y"]))
        has_psi = has_xy and bool(np.isfinite(est["psi_rad"]))
        entry["est_arrow"].set_visible(has_psi)
        if has_psi:
            entry["est_arrow"].set_position(_tail(est, EST_ARROW_LEN))
            entry["est_arrow"].xy = (est["x"], est["y"])
        if psi_des is None or not has_xy:
            entry["des_arrow"].set_visible(False)
        else:
            entry["des_arrow"].set_position((est["x"], est["y"]))
            entry["des_arrow"].xy = (est["x"] + np.cos(psi_des) * DES_ARROW_LEN,
                                     est["y"] + np.sin(psi_des) * DES_ARROW_LEN)
            entry["des_arrow"].set_visible(True)
        if entry["history"]:
            trail_x, trail_y = zip(*entry["history"])
            entry["trail"].set_data(trail_x, trail_y)
        else:
            entry["trail"].set_data([], [])
        entry["estimate"].set_data([est["x"]] if has_xy else [], [est["y"]] if has_xy else [])
        # chemin mis en cache par (asset, plan.version) : la ligne n'est reconstruite qu'au changement de version
        if "plan_version" not in entry or entry["plan_version"] != d.plan_version:
            entry["plan_version"] = d.plan_version
            path = d.path or []
            entry["path"].set_data([_num(p.get("x")) for p in path], [_num(p.get("y")) for p in path])
        if tgt is None or tgt.get("x") is None or tgt.get("y") is None:
            entry["target"].set_data([], [])
            entry["target_label"].set_visible(False)
        else:
            entry["target"].set_data([tgt["x"]], [tgt["y"]])
            entry["target_label"].set_text(f'TARGET {asset["id"]}')
            entry["target_label"].set_position((tgt["x"], tgt["y"] - 3))
            entry["target_label"].set_visible(True)
        # η_des : marqueur discret, seulement si la position désirée diffère de la cible courante
        ex, ey = d.eta_des["x"], d.eta_des["y"]
        show_eta = bool(np.isfinite(ex + ey)) and (
            tgt is None or not np.hypot(ex - _num(tgt.get("x")), ey - _num(tgt.get("y"))) <= ETA_DIFF_TOL)
        entry["eta"].set_data([ex] if show_eta else [], [ey] if show_eta else [])
        entry["eta"].set_visible(show_eta)
        self._apply_hidden_normal(entry)

    # ------------------------------------------------------- carte SIM DEBUG
    @staticmethod
    def _set_arrow(arrow, x0: float, y0: float, dx: float, dy: float, min_len: float) -> None:
        """Place une flèche de (x0, y0) à (x0 + dx, y0 + dy) ; masquée si trop courte ou non finie."""
        if not (np.isfinite(dx) and np.isfinite(dy)) or np.hypot(dx, dy) < min_len:
            arrow.set_visible(False)
            return
        arrow.set_position((x0, y0))
        arrow.xy = (x0 + dx, y0 + dy)
        arrow.set_visible(True)

    @staticmethod
    def _set_arc(arc, head, x0: float, y0: float, radius: float, start: float, sweep: float,
                 min_sweep: float = 0.03) -> None:
        """Arc de cercle centré en (x0, y0), de l'angle `start` sur `sweep` radians (signé), avec une
        pointe de flèche à son extrémité ; masqué si le balayage est négligeable ou non fini."""
        if not np.isfinite(sweep) or abs(sweep) < min_sweep:
            arc.set_visible(False)
            head.set_visible(False)
            return
        th = start + np.linspace(0.0, sweep, 24)
        xs, ys = x0 + radius * np.cos(th), y0 + radius * np.sin(th)
        arc.set_data(xs, ys)
        arc.set_visible(True)
        head.set_position((xs[-3], ys[-3]))
        head.xy = (xs[-1], ys[-1])
        head.set_visible(True)

    @staticmethod
    def _track_peak(peaks: dict, key: str, cur: float, floor: float) -> float:
        """Échelle automatique d'un groupe de vecteurs : suit le pic récent (décroissance lente) pour que
        les flèches gardent une longueur stable, sans rester écrasées après un pic ponctuel."""
        cur = cur if np.isfinite(cur) else 0.0
        peaks[key] = max(cur, peaks[key] * DEBUG_PEAK_DECAY, floor)
        return peaks[key]

    def _update_map_debug(self, entry: dict, asset: dict, d: SimpleNamespace):
        """Carte en SIM DEBUG : seul l'USV sélectionné est dessiné (coque + vecteurs), la vue étant centrée
        sur lui (_apply_follow). Vecteurs :
          cinématique : u, v (v posée au bout de u), SOG = u + v, vitesse estimée (û, v̂), cap désiré ψ_des ;
                        arc de lacet r autour de la coque ;
          consignes   : ν_des (u_des, v_des, repère corps) et arc r_des, masqués tant que nu_des est None ;
          dynamique   : forces propulsion / hydro / Coriolis / total (repère corps -> monde),
                        poussée appliquée et commandée à la poupe (ψ + α), arc du moment de lacet N total.
        Chaque groupe a sa propre échelle (affichée dans le bloc d'infos), suivie automatiquement.
        Les vecteurs masqués via la légende (self.hidden) sont forcés invisibles en fin de fonction ;
        leur échelle continue d'être suivie (les autres vecteurs gardent la même longueur)."""
        arts = entry["dbg_art"]
        if asset["id"] != self.selected_id:
            if entry["dbg_shown"]:
                for art in arts.values():
                    art.set_visible(False)
                entry["dbg_shown"] = False
            return
        entry["dbg_shown"] = True

        x0, y0, psi = d.pose["x"], d.pose["y"], d.pose["psi_rad"]
        rot = (np.pi / 2.0 - psi) if self.frame_on else 0.0   # repère USV : rotation du monde autour de l'USV
        psi_d = psi + rot                                   # cap DESSINÉ (π/2 = vers le haut en repère USV)
        peaks = entry["dbg_peak"]
        w = self.debug_w
        span = min(w, w * self.home_h / self.home_w)        # plus petite dimension de la vue (m)
        lmax = DEBUG_ARROW_FRAC * span                      # longueur d'une flèche à pleine échelle (m)
        min_len = 0.02 * lmax
        arrow = self._set_arrow

        # ---- coque (pointe vers l'avant) ----
        c, s = np.cos(psi_d), np.sin(psi_d)
        half_l, half_w = self.vehicle["length"] / 2.0, self.vehicle["width"] / 2.0
        body = np.array([[half_l, 0.0], [half_l / 2.0, half_w], [-half_l, half_w],
                         [-half_l, -half_w], [half_l / 2.0, -half_w]])
        arts["hull"].set_xy(body @ np.array([[c, s], [-s, c]]) + (x0, y0))
        arts["hull"].set_visible(bool(np.isfinite(x0 + y0 + psi_d)))

        # ---- vitesses (échelle commune, en m/s) ----
        ux, uy = _rot(d.u, 0.0, psi_d)                        # avance
        vx, vy = _rot(0.0, d.v, psi_d)                        # dérive
        sx, sy = ux + vx, uy + vy                           # vitesse sur le fond
        if np.isfinite(d.u_hat):
            psi_hat = d.est["psi_rad"] if np.isfinite(d.est["psi_rad"]) else psi
            ex, ey = _rot(d.u_hat, d.v_hat if np.isfinite(d.v_hat) else 0.0, psi_hat + rot)
        else:
            ex = ey = np.nan
        dx_u, dy_v = _rot(d.nu_des["u"], d.nu_des["v"], psi_d)     # ν_des (NaN -> flèche masquée)
        vel_cur = max((x for x in (np.hypot(sx, sy), abs(d.u), abs(d.v), np.hypot(ex, ey), np.hypot(dx_u, dy_v))
                       if np.isfinite(x)), default=0.0)
        vpeak = self._track_peak(peaks, "vel", vel_cur, DEBUG_VEL_FLOOR)
        kv = lmax / vpeak
        arrow(arts["u"], x0, y0, ux * kv, uy * kv, min_len)
        arrow(arts["v"], x0 + ux * kv, y0 + uy * kv, vx * kv, vy * kv, min_len)
        arrow(arts["sog"], x0, y0, sx * kv, sy * kv, min_len)
        arrow(arts["vest"], x0, y0, ex * kv, ey * kv, min_len)
        arrow(arts["nudes"], x0, y0, dx_u * kv, dy_v * kv, min_len)

        # ---- cap désiré (longueur fixe) ----
        if d.psi_des is None:
            arts["des"].set_visible(False)
        else:
            arrow(arts["des"], x0, y0, np.cos(d.psi_des + rot) * lmax, np.sin(d.psi_des + rot) * lmax, min_len)

        # ---- forces et poussées (échelle commune, en N) ----
        forces = {}
        for key, (_, src) in zip("PHCT", _FORCE_SOURCES):
            fx = _dig(asset, f"debug.forces.{src}.X")
            fy = _dig(asset, f"debug.forces.{src}.Y")
            forces[key] = _rot(fx, fy, psi_d)
        f_vals = [np.hypot(fx, fy) for fx, fy in forces.values()] + [abs(d.T), abs(d.T_cmd)]
        fpeak = self._track_peak(peaks, "force", max((x for x in f_vals if np.isfinite(x)), default=0.0),
                                 DEBUG_FORCE_FLOOR)
        kf = lmax / fpeak
        for key, (fx, fy) in forces.items():
            arrow(arts[key], x0, y0, fx * kf, fy * kf, min_len)
        # propulseur orientable : une seule poussée, ancrée en (-prop_lever, 0), dirigée à ψ + α
        mx, my = _rot(-self.vehicle["prop_lever"], 0.0, psi_d)
        for key, thrust, angle in (("thr", d.T, d.alpha), ("thr_cmd", d.T_cmd, d.alpha_cmd)):
            tx, ty = _rot(thrust * kf, 0.0, psi_d + angle)
            arrow(arts[key], x0 + mx, y0 + my, tx, ty, min_len)

        # ---- arcs de rotation : vitesse de lacet r et moment de lacet total N ----
        n_tot = _dig(asset, "debug.forces.total.N")
        r_des = d.nu_des["r"]
        rpeak = self._track_peak(peaks, "rate", float(np.fmax(abs(d.r), abs(r_des))), DEBUG_RATE_FLOOR)
        npeak = self._track_peak(peaks, "moment", abs(n_tot), DEBUG_MOMENT_FLOOR)
        radius = max(0.09 * span, 0.75 * self.vehicle["length"])
        stern = psi_d + np.pi                                 # les arcs partent de la poupe, sens du lacet
        self._set_arc(arts["r_arc"], arts["r_head"], x0, y0, radius, stern, d.r / rpeak * DEBUG_ARC_SWEEP)
        self._set_arc(arts["rd_arc"], arts["rd_head"], x0, y0, 1.15 * radius, stern,
                      r_des / rpeak * DEBUG_ARC_SWEEP)
        self._set_arc(arts["N_arc"], arts["N_head"], x0, y0, 1.3 * radius, stern,
                      n_tot / npeak * DEBUG_ARC_SWEEP)

        # ---- trace (chemin parcouru ; tourne avec le monde en repère USV) ----
        hist = entry["history"]
        if self.show_trace and len(hist) > 1:
            pts = np.asarray(hist, dtype=float)
            dx, dy = pts[:, 0] - x0, pts[:, 1] - y0
            cr, sr = np.cos(rot), np.sin(rot)
            arts["trace"].set_data(x0 + cr * dx - sr * dy, y0 + sr * dx + cr * dy)
            arts["trace"].set_visible(True)
        else:
            arts["trace"].set_visible(False)

        # ---- boussole : flèche Nord (repère USV uniquement) ----
        if self.frame_on:
            h = w * self.home_h / self.home_w
            cx, cy = x0 + 0.36 * w, y0 + 0.34 * h
            ang, length = np.pi / 2.0 + rot, 0.10 * span
            arrow(self.dbg_north, cx, cy, length * np.cos(ang), length * np.sin(ang), 0.0)
            self.dbg_north_lbl.set_position((cx + 1.3 * length * np.cos(ang), cy + 1.3 * length * np.sin(ang)))
            self.dbg_north_lbl.set_visible(True)
        else:
            self.dbg_north.set_visible(False)
            self.dbg_north_lbl.set_visible(False)

        # ---- masquage choisi dans la légende ----
        self._apply_hidden_debug(arts)

        # ---- bloc d'informations : valeurs clés et échelles ----
        sog = float(np.hypot(d.u, d.v))
        drift = _drift_deg(d.u, d.v) if np.isfinite(d.u + d.v) else np.nan
        self.dbg_info.set_text("\n".join((
            f'{entry["type"]} {asset["id"]} · SIM DEBUG' + (" · USV frame" if self.frame_on else ""),
            f"ψ {_fmt(np.degrees(psi) % 360.0, '5.1f', '°')}   SOG {_fmt(sog, '4.2f', ' m/s')}"
            f"   β {_fmt(drift, '+5.1f', '°')}",
            f"velocities : full length = {vpeak:.2f} m/s",
            f"forces     : full length = {fpeak:.1f} N",
            f"arcs ({np.degrees(DEBUG_ARC_SWEEP):.0f}°) : r = {np.degrees(rpeak):.1f} °/s,  N = {npeak:.1f} N·m")))

    def _update_data(self, entry: dict, asset: dict, t_now: float):
        """Données du panneau (échelles qui s'élargissent, historique glissant), alimentées à CHAQUE tick
        pour tous les USV, même quand le panneau n'est pas redessiné."""
        d = _unpack(asset)
        lims = entry["lims"]
        changed = set()                                 # T et α ont des échelles fixes (« vehicle »)
        u_des = d.nu_des["u"]
        speeds = [x for x in (d.u, d.u_hat, u_des) if np.isfinite(x)]
        need = max(speeds, default=0.0)
        if need > lims["speed_max"]:
            lims["speed_max"] = _nice(need)
            changed.add("speed")
        low = min(speeds, default=0.0)
        if low < lims["speed_lo"]:
            lims["speed_lo"] = -_nice(-low)
            changed.add("speed")
        entry["dirty"] |= changed                       # cumulé jusqu'au prochain rafraîchissement du panneau

        h = entry["hist"]
        if h and t_now < h[-1][0]:                      # simulation relancée : on repart de zéro
            h.clear()
        h.append((t_now, d.T, np.degrees(d.alpha), d.T_cmd, np.degrees(d.alpha_cmd), d.u, d.u_hat, u_des))
        while h[0][0] < t_now - HISTORY_S:
            h.popleft()

        g = entry["dbg"]
        if g and t_now < g[-1][0]:
            g.clear()
        g.append((t_now, *(_dig(asset, path) * factor for _, path, factor in _DEBUG_FIELDS)))
        while g[0][0] < t_now - HISTORY_S:
            g.popleft()

    def _update_panel(self, entry: dict, asset: dict, snap: dict):
        if self.panel_mode == "gcs":
            self._update_gcs(entry, asset, snap["time"])
        else:
            self._update_debug(entry, asset, snap)

    def _update_gcs(self, entry: dict, asset: dict, t_now: float):
        """Rafraîchit textes, barres et graphes du panneau pour l'USV sélectionné."""
        d = _unpack(asset)
        belief = d.belief
        pose, est, tgt, psi_des = d.pose, d.est, d.tgt, d.psi_des
        u, v, r, u_hat, v_hat, r_hat = d.u, d.v, d.r, d.u_hat, d.v_hat, d.r_hat
        eta, nu = d.eta_des, d.nu_des
        u_des = nu["u"]
        lims = entry["lims"]
        h = entry["hist"]
        changed = entry["dirty"]
        entry["dirty"] = set()
        p = self.panel

        # ---- échelles du panneau ----
        if "speed" in changed:
            p["ax_speed"].set_ylim(*self._speed_ylim(lims))
            p["ax_vbars"].set_ylim(*self._speed_bar_ylim(lims))

        # ---- ESTIMATED SPEED : valeur estimée + jauge avec consigne ----
        vmax = lims["speed_max"]
        gx, _, gw, _ = self.GAUGE
        p["dash_speed"].set_text(_fmt(u_hat, ".2f", " m/s"))
        p["dash_speed_kn"].set_text(_fmt(u_hat * MS_TO_KN, ".1f", " kn"))
        p["gauge_fill"].set_width(gw * float(np.clip(u_hat / vmax, 0.0, 1.0)) if np.isfinite(u_hat) else 0.0)
        p["gauge_scale"].set_text(f"0-{vmax:g} m/s")
        if not np.isfinite(u_des):
            p["gauge_sp"].set_visible(False)
            p["gauge_lbl"].set_text("no setpoint" if SHOW_NU_TAU_DES else "")
            p["gauge_lbl"].set_color(TEXT_DIM)
        else:
            x_sp = gx + gw * float(np.clip(u_des / vmax, 0.0, 1.0))
            p["gauge_sp"].set_xdata([x_sp, x_sp])
            p["gauge_sp"].set_visible(True)
            speed_err = u_des - u_hat                              # consigne - estimée
            p["gauge_lbl"].set_text(f"u_des {u_des:.2f}  u_des-û {_fmt(speed_err, '+.2f')}")
            p["gauge_lbl"].set_color(OK_COLOR if abs(speed_err) <= SPEED_TOL else WARN_COLOR)

        # ---- MISSION STATUS : cible, consignes η_des et ν_des ----
        rn = p["rows_n"]
        path_index = d.belief.get("path_index")
        rn[0].set_text(f"{path_index}/{d.n_path}" if d.n_path and path_index is not None else "--")
        tx, ty = (_num(None if tgt is None else tgt.get(k)) for k in ("x", "y"))
        has_tgt = np.isfinite(tx + ty)
        rn[1].set_text(f"{tx:.1f}, {ty:.1f} m" if has_tgt else "--")
        rn[2].set_text(_fmt(np.hypot(tx - est["x"], ty - est["y"]), ".1f", " m"))
        rn[3].set_text(f'{eta["x"]:.1f}, {eta["y"]:.1f} m' if np.isfinite(eta["x"] + eta["y"]) else "--")
        rn[4].set_text(_fmt(np.degrees(eta["psi_rad"]) % 360.0, ".1f", " °"))
        if SHOW_NU_TAU_DES:
            rn[5].set_text(f'{_fmt(nu["u"], "+.2f")} {_fmt(nu["v"], "+.2f")} '
                           f'{_fmt(np.degrees(nu["r"]), "+.1f", "°/s")}')

        # ---- ERRORS : suivi (η_des - η̂, ν_des - ν̂) et estimation (estimé - vrai) ----
        rr = p["rows_er"]
        e_psi = _wrap_deg(psi_des - est["psi_rad"]) if psi_des is not None else np.nan
        # ---- erreur de cap sur le cercle trigonométrique du cadran α ----
        if np.isfinite(e_psi):
            th = np.radians(90.0 + np.linspace(0.0, e_psi, 90))
            p["psi_arc"].set_data(1.38 * np.cos(th), 1.38 * np.sin(th))
            p["psi_ray"].set_data([0.0, 1.38 * np.cos(th[-1])], [0.0, 1.38 * np.sin(th[-1])])
            p["psi_dot"].set_data([1.38 * np.cos(th[-1])], [1.38 * np.sin(th[-1])])
            th_m = np.radians(90.0 - e_psi)                # symétrique par rapport à l'axe 0°
            p["psi_mirror"].set_data([1.38 * np.cos(th_m)], [1.38 * np.sin(th_m)])
            p["psi_mirror_ray"].set_data([0.0, 1.38 * np.cos(th_m)], [0.0, 1.38 * np.sin(th_m)])
        else:
            for key in ("psi_arc", "psi_ray", "psi_dot", "psi_mirror", "psi_mirror_ray"):
                p[key].set_data([], [])
        p["psi_text"].set_text(f'ψ err\n{_fmt(e_psi, "+.1f", "°")}')
        tracking = (                                       # (valeur, format, tolérance ou None)
            (np.hypot(eta["x"] - est["x"], eta["y"] - est["y"]), ".2f", None),
            (e_psi, "+.1f", HEADING_TOL_DEG),
            (u_des - u_hat, "+.2f", SPEED_TOL),
            (nu["v"] - v_hat, "+.2f", V_TOL),
            (np.degrees(nu["r"] - r_hat), "+.1f", R_TOL_DEG),
        )
        estimation = (
            (np.hypot(pose["x"] - est["x"], pose["y"] - est["y"]), ".2f"),
            (_wrap_deg(est["psi_rad"] - pose["psi_rad"]), "+.1f"),
            (u_hat - u, "+.2f"),
            (v_hat - v, "+.2f"),
            (np.degrees(r_hat - r), "+.1f"),
        )
        for row, (cells, (err, spec, tol), (est_err, est_spec)) in enumerate(zip(rr, tracking, estimation)):
            cells[0].set_text(_fmt(err, spec) if SHOW_NU_TAU_DES or row < 2 else "")
            cells[0].set_color(TEXT if tol is None or not np.isfinite(err) else
                               OK_COLOR if abs(err) <= tol else WARN_COLOR)
            cells[1].set_text(_fmt(est_err, est_spec))

        # ---- GROUND TRUTH (simulateur) ----
        rk = p["rows_k"]
        rk[0].set_text(f'{pose["x"]:.1f}, {pose["y"]:.1f} m' if np.isfinite(pose["x"] + pose["y"]) else "--")
        rk[1].set_text(_fmt(np.degrees(pose["psi_rad"]) % 360.0, ".1f", " °"))
        rk[2].set_text(_fmt(u, "+.2f", " m/s"))
        rk[3].set_text(_fmt(v, "+.2f", " m/s"))
        rk[4].set_text(_fmt(np.degrees(r), "+.1f", " °/s"))
        rk[5].set_text(f"{_drift_deg(u, v):+.1f} °" if np.isfinite(u + v) else "--")

        # ---- BELIEF (brain) : mêmes grandeurs que la vérité terrain, version estimée ----
        re = p["rows_e"]
        has_xy = np.isfinite(est["x"]) and np.isfinite(est["y"])
        re[0].set_text(f'{est["x"]:.1f}, {est["y"]:.1f} m' if has_xy else "--")
        re[1].set_text(_fmt(np.degrees(est["psi_rad"]) % 360.0, ".1f", " °"))
        re[2].set_text(_fmt(u_hat, "+.2f", " m/s"))
        re[3].set_text(_fmt(v_hat, "+.2f", " m/s"))
        re[4].set_text(_fmt(np.degrees(r_hat), "+.1f", " °/s"))
        re[5].set_text(f"{_drift_deg(u_hat, v_hat):+.1f} °" if np.isfinite(u_hat + v_hat) else "--")

        # ---- propulseur : barre T, jauge α (commande en marqueur) ----
        self._set_bars(p["thrust_bars"], p["thrust_texts"], (d.T,))
        p["thrust_cmd"].set_data([-0.42, 0.42] if np.isfinite(d.T_cmd) else [],
                                 [d.T_cmd, d.T_cmd] if np.isfinite(d.T_cmd) else [])
        a_deg, ac_deg = np.degrees(d.alpha), np.degrees(d.alpha_cmd)
        if np.isfinite(a_deg):                             # α > 0 : antihoraire (90° = axe longitudinal)
            p["alpha_fill"].set_theta1(90.0 + min(a_deg, 0.0))
            p["alpha_fill"].set_theta2(90.0 + max(a_deg, 0.0))
            th = np.radians(90.0 + a_deg)
            p["alpha_needle"].set_data([0.0, 0.95 * np.cos(th)], [0.0, 0.95 * np.sin(th)])
        else:
            p["alpha_needle"].set_data([], [])
        p["alpha_fill"].set_visible(bool(np.isfinite(a_deg)))
        if np.isfinite(ac_deg):
            th = np.radians(90.0 + ac_deg)
            p["alpha_cmd"].set_data([0.66 * np.cos(th), 1.08 * np.cos(th)],
                                    [0.66 * np.sin(th), 1.08 * np.sin(th)])
        else:
            p["alpha_cmd"].set_data([], [])
        p["alpha_text"].set_text(f'α\n{_fmt(a_deg, "+.1f", "°")}\ncmd\n{_fmt(ac_deg, "+.1f", "°")}')
        p["thrust_title"].set_text(f'T {_fmt(d.T, ".1f", " " + THRUST_UNIT)} · α {_fmt(a_deg, "+.1f", "°")}')
        self._set_bars(p["vel_bars"], p["vel_texts"], (u, u_hat, u_des))

        # ---- historiques glissants ----
        a = np.asarray(h, dtype=float)
        x = a[:, 0] - t_now                             # 0 = maintenant, négatif = passé
        for col, key in enumerate(("line_t", "line_a", "line_tc", "line_ac", "line_u", "line_est", "line_sp"), 1):
            p[key].set_data(x, a[:, col])

    def _update_debug(self, entry: dict, asset: dict, snap: dict):
        """Rafraîchit les tableaux et graphes de la page SIM DEBUG affichée."""
        p = self.panel
        val = lambda path, factor=1.0: _dig(asset, path) * factor
        put = lambda cell, x, spec="+.2f", suffix="": cell.set_text(_fmt(x, spec, suffix))

        # ---- bandeau simulation ----
        st = p["status"]
        put(st[0], _num(snap.get("k")), ".0f")
        put(st[1], snap["time"], ".2f", " s")
        put(st[2], _num(snap.get("dt")) * 1000.0, ".1f", " ms")
        clearance = val("debug.environment.clearance")
        put(st[3], clearance, ".1f", " m")
        st[3].set_color(BAD_COLOR if clearance <= 0 else
                        WARN_COLOR if clearance < CLEARANCE_WARN else TEXT)
        flags = (asset.get("debug") or {}).get("actuators") or {}
        for cell, key in ((st[4], "T_saturated"), (st[5], "alpha_saturated")):
            flag = flags.get(key)
            cell.set_text("--" if flag is None else "▲ SATURATED" if flag else "● OK")
            cell.set_color(TEXT if flag is None else BAD_COLOR if flag else OK_COLOR)

        if p["page"] == "forces":
            for j, (axis, acc, unit, acc_unit) in enumerate((
                    ("X", "u_dot", "kg", "m/s²"), ("Y", "v_dot", "kg", "m/s²"),
                    ("N", "r_dot", "kg·m²", "°/s²"))):
                row = p["forces"][j]
                f = [val(f"debug.forces.{src}.{axis}") for _, src in _FORCE_SOURCES]
                for cell, x in zip(row[:4], f):
                    put(cell, x)
                a = val(f"debug.forces.nu_dot.{acc}")
                put(row[4], a * (_R2D if axis == "N" else 1.0), "+.3f", " " + acc_unit)
                ratio = f[3] / a if np.isfinite(a) and abs(a) > ACCEL_MIN else np.nan
                put(row[5], ratio, ".2f", " " + unit)

        elif p["page"] == "motion":
            d = _unpack(asset)
            psi = d.pose["psi_rad"]
            truth = [d.pose["x"], d.pose["y"], np.degrees(psi) % 360.0, d.u, d.v, np.degrees(d.r)]
            est = [d.est["x"], d.est["y"], np.degrees(d.est["psi_rad"]) % 360.0,
                   d.u_hat, d.v_hat, np.degrees(d.r_hat)]
            rate = [d.u * np.cos(psi) - d.v * np.sin(psi), d.u * np.sin(psi) + d.v * np.cos(psi),
                    np.degrees(d.r), val("debug.forces.nu_dot.u_dot"), val("debug.forces.nu_dot.v_dot"),
                    val("debug.forces.nu_dot.r_dot", _R2D)]
            for j, cells in enumerate(p["state"]):
                err = est[j] - truth[j]
                if j == 2:                                      # écart d'angle ramené dans ±180°
                    err = _wrap_deg(np.radians(err))
                put(cells[0], truth[j])
                put(cells[1], est[j])
                put(cells[2], err)
                put(cells[3], rate[j], "+.3f")
            kin = p["kin"]
            sog = val("debug.kinematics.sog")
            put(kin[0], sog, ".2f")
            put(kin[1], val("debug.kinematics.cog", _R2D) % 360.0, ".1f")
            put(kin[2], val("debug.kinematics.beta", _R2D), "+.1f")
            put(kin[3], val("debug.kinematics.u_ratio", 100.0), ".0f", " %")
            put(kin[4], sog / abs(d.r) if abs(d.r) > 0.01 else np.nan, ".1f", " m")
            put(kin[5], val("debug.errors.pos"), ".2f", " m")

        else:
            d = _unpack(asset)
            # ---- chaîne actionneur : commande, appliqué, écart, % de la limite ----
            chain = (("T", d.T_cmd, d.T, val("debug.actuators.T_err"), self.vehicle["T_max"], 1.0),
                     ("alpha", d.alpha_cmd, d.alpha, val("debug.actuators.alpha_err"),
                      self.vehicle["alpha_max"], _R2D))
            for cells, (name, cmd, applied, err, limit, factor) in zip(p["act"], chain):
                put(cells[0], cmd * factor)
                put(cells[1], applied * factor)
                put(cells[2], err * factor)
                put(cells[3], 100.0 * abs(applied) / limit if limit else np.nan, ".0f", " %")
                cells[0].set_color(BAD_COLOR if flags.get(f"{name}_saturated") else TEXT)

            # ---- boucles de contrôle : η, ν, τ ----
            eta, nu, tau, est, pose = d.eta_des, d.nu_des, d.tau_des, d.est, d.pose
            deg = lambda x: np.degrees(x) % 360.0
            wrapped = lambda x: _wrap_deg(x) if np.isfinite(x) else np.nan
            psi_err = val("debug.control.psi_err")
            eta_rows = (
                (eta["x"], est["x"], eta["x"] - est["x"], pose["x"]),
                (eta["y"], est["y"], eta["y"] - est["y"], pose["y"]),
                (deg(eta["psi_rad"]), deg(est["psi_rad"]), wrapped(psi_err), deg(pose["psi_rad"])),
            )
            nu_rows = (
                (nu["u"], d.u_hat, val("debug.control.u_err"), d.u),
                (nu["v"], d.v_hat, nu["v"] - d.v_hat, d.v),
                (np.degrees(nu["r"]), np.degrees(d.r_hat), np.degrees(nu["r"] - d.r_hat), np.degrees(d.r)),
            )
            if not SHOW_NU_TAU_DES:
                nu_rows = tuple((row[1], row[3]) for row in nu_rows)
            for table, rows, spec in ((p["eta"], eta_rows, "+.2f"), (p["nu"], nu_rows, "+.2f")):
                for j, (cells, values) in enumerate(zip(table, rows)):
                    for c, (cell, x) in enumerate(zip(cells, values)):
                        angle = table is p["eta"] and j == 2 and c != 2
                        put(cell, x, ".1f" if angle else spec)
            x_tol = TAU_TOL_FRAC * self.vehicle["T_max"]
            tolerances = (x_tol, None, x_tol * self.vehicle["prop_lever"])     # Y : sous-actionné, jamais WARN
            for axis, cells, tol in zip("XYN", p["tau"], tolerances):
                realized = val(f"debug.forces.propulsion.{axis}")
                if not SHOW_NU_TAU_DES:
                    put(cells[0], realized)
                    continue
                gap = realized - tau[axis]
                put(cells[0], tau[axis])
                put(cells[1], realized)
                put(cells[2], gap)
                cells[2].set_color(WARN_COLOR if tol is not None and np.isfinite(gap) and abs(gap) > tol else TEXT)
            for cell, (key, factor) in zip(p["err"], (("pos", 1.0), ("psi", _R2D), ("u", 1.0),
                                                      ("v", 1.0), ("r", _R2D))):
                put(cell, val(f"debug.errors.{key}", factor))

        # ---- graphes temporels ----
        if not entry["dbg"]:
            return
        a = np.asarray(entry["dbg"], dtype=float)
        t = a[:, 0] - snap["time"]
        for ax, lines, scale, floor in p["plots"]:
            data = {field: a[:, _DEBUG_COL[field]] for field, _ in lines}
            if scale == "angle":                    # caps déroulés : pas de saut à 360°
                psi = np.unwrap(a[:, _DEBUG_COL["psi"]])
                psi += 360.0 / _R2D * -np.floor(psi[-1] / (2.0 * np.pi))
                for field in data:
                    delta = a[:, _DEBUG_COL[field]] - a[:, _DEBUG_COL["psi"]]
                    data[field] = (psi + (delta + np.pi) % (2.0 * np.pi) - np.pi) * _R2D
            for field, line in lines:
                line.set_data(t, data[field])
            finite = np.concatenate([y[np.isfinite(y)] for y in data.values()])
            if scale == "angle":
                if finite.size:
                    lo, hi = float(finite.min()), float(finite.max())
                    mid, half = (lo + hi) / 2.0, max((hi - lo) / 2.0, floor) * 1.1
                    ax.set_ylim(mid - half, mid + half)
                continue
            if scale in ("thrust", "alpha"):        # échelle fixe, posée à la construction
                continue
            peak = float(np.abs(finite).max()) if finite.size else 0.0
            lim = _nice(max(peak, floor))
            ax.set_ylim(-0.05 * lim if scale == "pos" else -lim, lim)


def _panel_process_main(q_in, q_out, params: dict):
    """Point d'entrée du processus du panneau (doit rester au niveau module pour être importable par
    « spawn »). Attend le premier snapshot du processus principal, construit la fenêtre du panneau,
    puis tourne sur sa propre boucle Qt, à sa propre cadence."""
    msg = q_in.get(timeout=120)                         # ("snap", snapshot, couleurs)
    snap, colors = msg[1], msg[2]
    static = {"vehicle": params["vehicle"]}
    replay = None
    if "replay" in params:                              # replay : le panneau relit le run et suit le curseur de la carte
        rp = params["replay"]
        frames, times = read_frames(rp["run_dir"]) if "run_dir" in rp else (rp["frames"], rp["times"])
        replay = ReplaySource(static, frames, times)
    gui = graphical_interface(params, lambda: static, lambda: snap, replay=replay,
                              _role="panel", _ipc=(q_in, q_out), _colors=colors)
    gui._panel_ingest(snap, colors)
    gui._panel_refresh()
    gui.run()