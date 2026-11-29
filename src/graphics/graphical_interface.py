import multiprocessing as mp
import queue
import time
from collections import deque
from types import SimpleNamespace
from typing import Callable

import matplotlib
matplotlib.use("QtAgg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.artist import Artist
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Polygon, Rectangle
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
RENDER_FPS_DEFAULT = 30       # cadence de la carte (surchargeable par parameters["render_fps"])
PANEL_FPS = 5                 # panneau, fenêtre unique (le rendu complet fait saccader la carte)
PANEL_FPS_SEPARATE = 20       # panneau, mode séparé (n'affecte plus la carte : tu peux monter plus haut)
                              # surchargeable par parameters["panel_fps"]

ARROW_LEN = 5.0
EST_ARROW_LEN = 4.0
DES_ARROW_LEN = 12.0     # longueur de la flèche de cap désiré sur la carte (m)
TRAIL_LEN = 2000
BUTTON_H = 0.032         # hauteur (fraction de la fenêtre) de la rangée boutons / horloge au-dessus de la carte
LEGEND_H = 0.085         # hauteur (fraction de la fenêtre) de la légende sous la carte
LEGEND_HIDDEN_ALPHA = 0.3   # opacité d'une entrée de légende dont les artistes sont masqués
LEGEND_PICK_RADIUS = 6      # rayon de clic (points) sur les symboles de la légende

# ---- Options d'interface ----
FULLSCREEN = False        # plein écran à l'ouverture ('f' pour basculer ensuite) ; fenêtre unique seulement
SIDE_WIDTH = 1.75        # largeur du panneau latéral relative à la carte (qui vaut 2.0)
RADIO_X = 0.42           # début (fraction de la largeur du panneau) de la zone des boutons radio dans l'en-tête
MOTOR_LIM = 1.0          # amplitude initiale des commandes moteurs Ul/Ur (s'élargit toute seule si dépassée)
THRUST_LIM = 1.0         # amplitude initiale des poussées Tl/Tr (s'élargit toute seule si dépassée)
THRUST_UNIT = "N"        # unité affichée pour la poussée (à adapter à ton modèle)
SPEED_MAX = 5.0          # échelle initiale de la jauge / du graphe de vitesse, en m/s (s'élargit toute seule)
SPEED_TOL = 0.25         # écart |v - consigne| (m/s) en dessous duquel l'écart s'affiche en "OK"
HISTORY_S = 30.0         # fenêtre glissante des mini-graphes temporels, en secondes
BAR_HEADROOM = 1.25      # marge au-dessus des barres pour afficher les valeurs
SETPOINT_KEY = "desired_speed"      # clé (dans belief, ou à la racine de l'asset) de la vitesse désirée, optionnelle
HEADING_KEY = "desired_heading"     # idem pour le cap désiré (en radians, repère monde), optionnel
HEADING_TOL_DEG = 5.0               # écart de cap (°) en dessous duquel il s'affiche en "OK"
MS_TO_KN = 1.0 / 0.514444

# ---- Vue de suivi ----
FOLLOW_W0 = 80.0         # largeur de vue (m) à l'activation du suivi
ZOOM_STEP = 1.4          # facteur appliqué par clic sur + / −
ZOOM_MIN_W = 30.0        # largeur de vue minimale (m) ; > 2 × DES_ARROW_LEN pour garder la flèche de cap visible

# ---- Carte en mode SIM DEBUG (USV centré, sans carte ni A*) ----
DEBUG_W0 = 30.0          # largeur de vue (m) à l'activation du mode SIM DEBUG
DEBUG_MIN_W = 6.0        # largeur de vue minimale (m) en SIM DEBUG (zoom +/−)
DEBUG_HULL_L = 2.0       # longueur de la coque dessinée (m)   <-- à adapter à ton USV
DEBUG_HULL_W = 0.9       # largeur de la coque dessinée (m)    <-- à adapter à ton USV
MOTOR_Y_SIGN = 1.0       # côté du moteur L dans le repère corps : +1 si l'axe y pointe vers la gauche, -1 sinon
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
CMD_L       = "#b86a62"   # commande bâbord (Ul) : brique
CMD_R       = "#6a9e7f"   # commande tribord (Ur) : vert sauge
THR_L       = "#d4a39c"   # poussée bâbord (Tl) : brique clair
THR_R       = "#97c0a6"   # poussée tribord (Tr) : sauge clair
OK_COLOR    = "#74a384"
WARN_COLOR  = "#cf9a5c"
ASSET_COLORS = ["#6fb0c8", "#9d8bb8", "#d7dbe0", "#d09a62", "#c48aa3"]   # bleu acier, mauve, blanc cassé, ambre, rose poudré
BAD_COLOR   = "#e06c63"

# ---- Panneau : modes d'affichage et vue SIM DEBUG ----
PANEL_MODES = {"gcs": "GCS", "debug": "SIM DEBUG"}
DEBUG_PAGES = {"forces": "Forces", "motion": "Motion", "actuators": "Actuators"}
DEFAULT_PANEL_MODE = "gcs"
MODE_BUTTON_H = 0.026       # hauteur (fraction de la fenêtre) des boutons de mode, sous l'en-tête
MOTOR_CMD_SAT = 255.0       # butée des commandes moteurs Ul / Ur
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


def _get_setpoint(asset: dict, key: str = SETPOINT_KEY):
    """Consigne du contrôleur (vitesse ou cap) si elle est exposée dans le snapshot, sinon None."""
    for src in (asset.get("belief", {}), asset):
        sp = src.get(key)
        if sp is not None:
            return float(sp)
    return None


def _num(x) -> float:
    """float(x), ou NaN si la valeur est absente."""
    return np.nan if x is None else float(x)


def _get_est_speed(belief: dict) -> tuple[float, float, float]:
    """(û, v̂, r̂) depuis belief["estimated_speed"] (NaN si absente).
    Accepte le nouveau format dict {"u_hat", "v_hat", "r_hat"} ou l'ancien format (float = û seul)."""
    ev = belief.get("estimated_speed")
    if isinstance(ev, dict):
        return _num(ev.get("u_hat")), _num(ev.get("v_hat")), _num(ev.get("r_hat"))
    return _num(ev), np.nan, np.nan


def _fmt(val: float, spec: str, suffix: str = "") -> str:
    """Formate une valeur ; « -- » si elle est absente / non finie."""
    return f"{val:{spec}}{suffix}" if np.isfinite(val) else "--"


def _drift_deg(u: float, v: float) -> float:
    """Angle de dérive β = atan2(v, u) en degrés (0 si quasiment à l'arrêt ou valeur absente)."""
    if not (np.isfinite(u) and np.isfinite(v)) or np.hypot(u, v) <= 0.05:
        return 0.0
    return float(np.degrees(np.arctan2(v, u)))


def _unpack(asset: dict) -> SimpleNamespace:
    """Grandeurs d'un USV extraites du snapshot (utilisé par la carte, les données et le panneau).
    Accepte un asset complet ou allégé (« _path_len » remplace alors le trajet complet)."""
    truth, belief = asset["truth"], asset["belief"]
    spd = truth["speed"]
    u_hat, v_hat, r_hat = _get_est_speed(belief)
    path = belief.get("path")
    n_path = belief["_path_len"] if "_path_len" in belief else (len(path) if path else 0)
    return SimpleNamespace(
        belief=belief, pose=truth["pose"],
        est={k: _num((belief.get("estimated_pose") or {}).get(k)) for k in ("x", "y", "psi_rad")},
        u=spd["u"], v=spd["v"], r=spd["r"],                       # vérité : avance, dérive, lacet
        ul=truth["motor_commands"]["Ul"], ur=truth["motor_commands"]["Ur"],
        tl=truth["Thrust"]["Tl"], tr=truth["Thrust"]["Tr"],
        u_hat=u_hat, v_hat=v_hat, r_hat=r_hat,                    # estimation : avance, dérive, lacet
        path=path, n_path=n_path, tgt=belief["ongoing_target"],
        sp=_get_setpoint(asset), psi_des=_get_setpoint(asset, HEADING_KEY))


_R2D = 180.0 / np.pi
_FORCE_SOURCES = (("p", "propulsion"), ("h", "hydro"), ("c", "coriolis"), ("t", "total"))


def _add_total_force(snap):
    """Ajoute debug.forces.total = propulsion + hydro + coriolis (X, Y, N) à chaque asset.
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
        forces["total"] = {ax: float(sum(p[ax] for p in parts)) for ax in "XYN"}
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
    ("psi_des", "belief.desired_heading", 1.0), ("u_des", "belief.desired_speed", 1.0),
    ("Ul", "debug.actuators.cmd.Ul", 1.0), ("Ur", "debug.actuators.cmd.Ur", 1.0),
    ("Tlc", "debug.actuators.thrust_cmd.Tl", 1.0), ("Trc", "debug.actuators.thrust_cmd.Tr", 1.0),
    ("Tl", "debug.actuators.thrust.Tl", 1.0), ("Tr", "debug.actuators.thrust.Tr", 1.0),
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
# types : "sym" (centrée sur 0), "pos" (à partir de 0), "angle" (caps déroulés, en degrés)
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
        ("u, v [m/s]", [("u", "u", F_PROP, "-"), ("u_hat", "û", F_PROP, ":"),
                        ("v", "v", F_HYDRO, "-"), ("v_hat", "v̂", F_HYDRO, ":")], "sym", 0.5),
        ("u̇, v̇ [m/s²]", [("du", "u̇", F_PROP, "-"), ("dv", "v̇", F_HYDRO, "-")], "sym", 0.2),
        ("r [°/s]", [("r", "r", F_PROP, "-"), ("r_hat", "r̂", F_HYDRO, ":")], "sym", 5.0),
        ("ṙ [°/s²]", [("dr", "ṙ", F_PROP, "-")], "sym", 5.0),
        ("Angles [°]", [("psi", "ψ", F_TOT, "-"), ("cog", "COG", F_HYDRO, "-"),
                        ("psi_des", "ψ des", TARGET, "--")], "angle", 10.0),
        ("Drift β [°]", [("beta", "β", F_PROP, "-")], "sym", 5.0),
    ]),
    "actuators": (2, [
        ("Motor cmd", [("Ul", "Ul (L)", CMD_L, "-"), ("Ur", "Ur (R)", CMD_R, "-")], "sym", MOTOR_CMD_SAT),
        ("Speed loop [m/s]", [("u_des", "u des", TARGET, "--"), ("u_hat", "û", F_PROP, "-"),
                              ("u", "u", F_TOT, ":")], "sym", 0.5),
        ("Left thrust [N]", [("Tlc", "cmd", TARGET, "--"), ("Tl", "applied", THR_L, "-")], "sym", 1.0),
        ("Heading error, des − est [°]", [("psi_err", "error", F_PROP, "-")], "sym", 5.0),
        ("Right thrust [N]", [("Trc", "cmd", TARGET, "--"), ("Tr", "applied", THR_R, "-")], "sym", 1.0),
        ("Position est. error [m]", [("e_pos", "‖p̂ − p‖", F_PROP, "-")], "pos", 0.5),
    ]),
}


def _light_asset(asset: dict) -> dict:
    """Copie allégée d'un asset pour l'envoi au panneau : le trajet planifié (potentiellement long,
    et inutile au panneau) est remplacé par sa longueur."""
    belief = asset["belief"]
    light_belief = {k: v for k, v in belief.items() if k != "path"}
    light_belief["_path_len"] = len(belief.get("path") or ())
    out = {k: v for k, v in asset.items() if k != "belief"}
    out["belief"] = light_belief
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

    Le mode du panneau (GCS / SIM DEBUG) est partagé entre les deux fenêtres : en SIM DEBUG, la carte
    n'affiche plus que l'USV sélectionné, centré, avec ses vecteurs cinématiques et dynamiques.

    Légende interactive : un clic sur une entrée de la légende (symbole ou texte) masque / réaffiche les
    artistes correspondants, dans les deux vues (carte normale et SIM DEBUG). L'état est dans self.hidden."""

    VIEWS = {"terrain": "Terrain (SDF)", "costmap": "Costmap"}
    GAUGE = (0.42, 0.45, 0.54, 0.28)      # x, y, largeur, hauteur de la jauge (coordonnées de l'axe)
    # artistes « carte normale » d'un USV (masqués en SIM DEBUG)
    NORMAL_ARTISTS = ("arrow", "est_arrow", "des_arrow", "trail", "path", "estimate", "target", "target_label")
    # parmi eux, ceux dont la visibilité n'est PAS recalculée à chaque image (à rétablir au réaffichage)
    STATIC_ARTISTS = ("arrow", "trail", "path", "estimate", "target")

    def __init__(self, parameters: dict,
                 get_static_snapshot: Callable[[], dict],
                 get_dynamic_snapshot: Callable[[], dict],
                 _role: str = None, _ipc: tuple = None, _colors: dict = None):
        # (_role, _ipc, _colors : usage interne, pour le processus du panneau)
        if _role is not None:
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

        self.setup()
        if self.role == "map":
            self._spawn_panel(self.get_dynamic_snapshot())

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

        if with_panel:
            outer = self.fig.add_gridspec(1, 2, width_ratios=[2.0, SIDE_WIDTH], wspace=0.06,
                                          left=0.045, right=0.985, bottom=0.04, top=0.945)
            self._side = outer[0, 1]              # panneau latéral : une seule carte, celle de l'USV sélectionné
        else:
            outer = self.fig.add_gridspec(1, 1, left=0.075, right=0.985, bottom=0.04, top=0.945)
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
        ]
        self.leg_map = self.ax_leg.legend(handles=[h for h, _ in map_entries], loc="upper left", ncol=3,
                                          mode="expand", borderaxespad=0.0, columnspacing=1.0,
                                          handletextpad=0.6, labelspacing=0.6, fontsize=10,
                                          facecolor=BTN_OFF, edgecolor=BORDER, labelcolor=TEXT)
        self.ax_leg.add_artist(self.leg_map)        # conservée quand la 2e légende remplace ax.legend_
        self._arm_legend(self.leg_map, map_entries)

        dbg_entries = [   # remplissage par colonnes : 1 vitesses, 2 estimation / cap / lacet, 3-4 forces
            (Line2D([], [], color=V_U, lw=3, label="u  surge velocity"), ("u",)),
            (Line2D([], [], color=V_V, lw=3, label="v  sway velocity"), ("v",)),
            (Line2D([], [], color=V_SOG, lw=3.5, label="SOG  velocity over ground"), ("sog",)),
            (Line2D([], [], color=V_EST, lw=2.5, ls=":", label="V̂  estimated velocity"), ("vest",)),
            (Line2D([], [], color=TARGET, lw=3, label="ψ des  desired heading"), ("des",)),
            (Line2D([], [], color=V_R, lw=3, label="r  yaw rate (arc)"), ("r_arc", "r_head")),
            (Line2D([], [], color=F_PROP, lw=3, label="Propulsion force"), ("P",)),
            (Line2D([], [], color=F_HYDRO, lw=3, label="Hydro force"), ("H",)),
            (Line2D([], [], color=F_COR, lw=3, label="Coriolis force"), ("C",)),
            (Line2D([], [], color=F_TOT, lw=3, ls="--", label="Total = Prop + Hydro + Coriolis"), ("T",)),
            (Line2D([], [], color=THR_L, lw=3, label="Tl / Tr  thrust (at motors)"), ("Tl", "Tr")),
            (Line2D([], [], color=F_TOT, lw=2, ls="--", label="N  = Prop + Hydro + Coriolis (arc)"),
             ("N_arc", "N_head")),
        ]
        self.leg_dbg = self.ax_leg.legend(handles=[h for h, _ in dbg_entries], loc="upper left", ncol=4,
                                          mode="expand", borderaxespad=0.0, columnspacing=1.0,
                                          handletextpad=0.6, labelspacing=0.6, fontsize=9,
                                          facecolor=BTN_OFF, edgecolor=BORDER, labelcolor=TEXT)
        self._arm_legend(self.leg_dbg, dbg_entries)
        self.leg_dbg.set_visible(False)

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
        self.ax_leg.set_position([p.x0, p.y0 - 0.050 - LEGEND_H, p.width, LEGEND_H])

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
        pose = asset["truth"]["pose"]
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
                          "lims": {"motor_lim": MOTOR_LIM, "thrust_lim": THRUST_LIM,
                                   "speed_max": SPEED_MAX, "speed_lo": 0.0}})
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
        arts = {"arrow": arrow, "est_arrow": est_arrow, "des_arrow": des_arrow, "trail": trail, "path": path,
                "estimate": estimate, "target": target, "target_label": label}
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
        désiré), forces (propulsion, hydro, Coriolis, total), poussées Tl / Tr et arcs de rotation (r, N).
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
            ("Tl", THR_L, 3.0, "-", 10.0), ("Tr", THR_R, 3.0, "-", 10.0),
            ("r_head", V_R, 2.2, "-", 10.0), ("N_head", F_TOT, 2.0, "--", 10.0),
        )
        for key, c, lw, ls, z in specs:
            arts[key] = self._new_arrow(ax, c, lw, ls, z)
        r_arc, = ax.plot([], [], "-", color=V_R, lw=2.2, zorder=9)
        n_arc, = ax.plot([], [], "--", color=F_TOT, lw=2.0, zorder=9)
        for key, line in (("r_arc", r_arc), ("N_arc", n_arc)):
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
                            MISSION STATUS  | ERRORS   (cible, consignes | erreurs de suivi et d'estimation)
                            GROUND TRUTH    | BELIEF   (x, y, ψ, u, v, r, β | x̂, ŷ, ψ̂, û, v̂, r̂, β̂)
          graphes         : [histogramme | historique 30 s] pour
                            MOTOR COMMANDS (Ul, Ur), THRUST (Tl, Tr), SPEEDS (u, û, u_des).
        Les axes sont créés par _new_ax pour pouvoir être détruits au changement d'USV."""
        sc = self.ui_scale
        body = self.card[1].subgridspec(2, 1, height_ratios=[4.9, 4.5], hspace=0.13)
        dash = body[0].subgridspec(3, 2, height_ratios=[1.0, 1.75, 1.55], hspace=0.42, wspace=0.12)
        graphs = body[1].subgridspec(3, 2, width_ratios=[1.0, 2.6], hspace=0.5, wspace=0.18)

        # ---------------- Dashboard ----------------
        ax_v = self._new_ax(dash[0, :])        # vitesse estimée + jauge (bandeau pleine largeur)
        ax_n = self._new_ax(dash[1, 0])        # mission : cible, consignes
        ax_er = self._new_ax(dash[1, 1])       # erreurs : suivi + estimation
        ax_k = self._new_ax(dash[2, 0])        # vérité terrain (simulateur)
        ax_e = self._new_ax(dash[2, 1])        # croyance / estimation (brain)
        self._panel_style(ax_v, "ESTIMATED SPEED", color, sc, text=True)
        self._panel_style(ax_n, "MISSION STATUS", color, sc, text=True)
        self._panel_style(ax_er, "ERRORS · tracking / estimation", color, sc, text=True)
        self._panel_style(ax_k, "GROUND TRUTH · body", color, sc, text=True)
        self._panel_style(ax_e, "BELIEF · brain", color, sc, text=True)

        # -- Speed: value, gauge, setpoint (bandeau horizontal)
        tr = ax_v.transAxes
        speed = ax_v.text(0.03, 0.55, "", transform=tr, color=TEXT, fontsize=26 * sc, fontweight="bold",
                          family="monospace", va="center")
        speed_kn = ax_v.text(0.37, 0.55, "", transform=tr, color=TEXT_DIM, fontsize=13 * sc,
                             family="monospace", ha="right", va="center")
        gx, gy, gw, gh = self.GAUGE
        gauge_lbl = ax_v.text(gx, gy - 0.09, "", transform=tr, color=TEXT_DIM, fontsize=10.5 * sc,
                              family="monospace", va="top")
        gauge_scale = ax_v.text(gx + gw, gy - 0.09, "", transform=tr, color=TEXT_DIM, fontsize=10.5 * sc,
                                family="monospace", ha="right", va="top")
        ax_v.add_patch(Rectangle((gx, gy), gw, gh, transform=tr, facecolor=GAUGE_BG,
                                 edgecolor=BORDER, lw=0.8, zorder=2))
        gauge_fill = ax_v.add_patch(Rectangle((gx, gy), 0.0, gh, transform=tr,
                                              facecolor=color, edgecolor="none", zorder=3))
        gauge_sp, = ax_v.plot([gx, gx], [gy - 0.07, gy + gh + 0.07], color=TARGET, lw=2.5,
                              transform=tr, zorder=5, solid_capstyle="butt")
        gauge_sp.set_visible(False)

        # -- Text sections: (variable, meaning) -> value
        rows_n = self._make_rows(ax_n, [
            ("WP", "Waypoint (cur / total)"),
            (r"$x_t,\ y_t$", "Target position"),
            (r"$d_t$", "Distance to target"),
            (r"$\psi_{des}$", "Desired heading"),
            (r"$u_{des}$", "Desired speed"),
        ], sc)
        rows_er = self._make_rows(ax_er, [
            (r"$\psi_{des}-\hat{\psi}$", "Heading (tracking)"),
            (r"$u_{des}-\hat{u}$", "Speed (tracking)"),
            (r"$\Vert\hat{p}-p\Vert$", "Position (estim.)"),
            (r"$\hat{\psi}-\psi$", "Heading (estim.)"),
            (r"$\hat{u}-u$", "Surge speed (estim.)"),
            (r"$\hat{v}-v$", "Sway speed (estim.)"),
            (r"$\hat{r}-r$", "Yaw rate (estim.)"),
        ], sc, meaning_x=0.33)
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

        # ---------------- Graphs: histograms (left) ----------------
        ax_cm = self._new_ax(graphs[0, 0])
        ax_tm = self._new_ax(graphs[1, 0])
        ax_sm = self._new_ax(graphs[2, 0])
        ml, tl_ = lims["motor_lim"], lims["thrust_lim"]

        motor_bars, motor_texts, _ = self._make_bars(
            ax_cm, "MOTOR COMMANDS", ["L·Ul", "R·Ur"], [CMD_L, CMD_R],
            (-ml * BAR_HEADROOM, ml * BAR_HEADROOM), color, sc)
        thrust_bars, thrust_texts, thrust_title = self._make_bars(
            ax_tm, "THRUST", ["L·Tl", "R·Tr"], [THR_L, THR_R],
            (-tl_ * BAR_HEADROOM, tl_ * BAR_HEADROOM), color, sc)
        vel_bars, vel_texts, _ = self._make_bars(
            ax_sm, "SPEEDS (m/s)", [r"$u$", r"$\hat{u}$", r"$u_{des}$"], [color, TEXT, TARGET],
            self._speed_bar_ylim(lims), color, sc)

        # ---------------- Graphs: sliding histories (right) ----------------
        ax_c = self._new_ax(graphs[0, 1])
        ax_t = self._new_ax(graphs[1, 1], sharex=ax_c)
        ax_s = self._new_ax(graphs[2, 1], sharex=ax_c)
        self._make_history(ax_c, f"Motor commands Ul / Ur · {HISTORY_S:g} s", color, sc,
                           (-ml * 1.08, ml * 1.08))
        self._make_history(ax_t, f"Thrust Tl / Tr ({THRUST_UNIT}) · {HISTORY_S:g} s", color, sc,
                           (-tl_ * 1.08, tl_ * 1.08))
        self._make_history(ax_s, f"Speeds (m/s) · {HISTORY_S:g} s", color, sc,
                           self._speed_ylim(lims))
        ax_c.set_xlim(-HISTORY_S, 0)
        ax_c.set_xticks(np.linspace(-HISTORY_S, 0, 7))
        ax_c.tick_params(labelbottom=False)         # l'axe des temps n'est écrit que sur le graphe du bas
        ax_t.tick_params(labelbottom=False)
        ax_s.set_xlabel("time (s)", color=TEXT_DIM, fontsize=8.5 * sc, labelpad=1)
        for ax in (ax_c, ax_t):
            ax.axhline(0, color=TEXT, lw=0.8, alpha=0.6)

        line_ul, = ax_c.plot([], [], color=CMD_L, lw=1.4, label="Ul (L)")
        line_ur, = ax_c.plot([], [], color=CMD_R, lw=1.4, label="Ur (R)")
        line_tl, = ax_t.plot([], [], color=THR_L, lw=1.4, label="Tl (L)")
        line_tr, = ax_t.plot([], [], color=THR_R, lw=1.4, label="Tr (R)")
        line_u, = ax_s.plot([], [], color=color, lw=1.8, label=r"$u$ true")
        line_est, = ax_s.plot([], [], color=TEXT, lw=1.2, ls=":", label=r"$\hat{u}$ estimated")
        line_sp, = ax_s.plot([], [], color=TARGET, lw=1.3, ls="--", drawstyle="steps-post",
                             label=r"$u_{des}$ desired")
        for ax, ncol in ((ax_c, 2), (ax_t, 2), (ax_s, 3)):
            ax.legend(loc="upper left", ncol=ncol, fontsize=8.5 * sc, frameon=True, facecolor=BG_CARD,
                      edgecolor="none", framealpha=0.7, labelcolor=TEXT, borderaxespad=0.2,
                      handlelength=1.4, columnspacing=1.0)

        return {"dash_speed": speed, "dash_speed_kn": speed_kn,
                "gauge_fill": gauge_fill, "gauge_sp": gauge_sp,
                "gauge_lbl": gauge_lbl, "gauge_scale": gauge_scale,
                "rows_n": rows_n, "rows_er": rows_er, "rows_k": rows_k, "rows_e": rows_e,
                "ax_motor": ax_cm, "motor_bars": motor_bars, "motor_texts": motor_texts,
                "ax_thrust": ax_tm, "thrust_bars": thrust_bars, "thrust_texts": thrust_texts,
                "thrust_title": thrust_title,
                "ax_vbars": ax_sm, "vel_bars": vel_bars, "vel_texts": vel_texts,
                "ax_cmd": ax_c, "ax_thr": ax_t, "ax_speed": ax_s,
                "line_ul": line_ul, "line_ur": line_ur, "line_tl": line_tl, "line_tr": line_tr,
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
                  "actuators": [0.6, 1.5, 1.05, 0.6, 5.4]}[page]
        grid = self.card[1].subgridspec(len(ratios), 1, height_ratios=ratios, hspace=0.24)
        p = {"page": page}
        p["status"] = self._make_strip(grid[0], "SIMULATION", [
            "tick k", "sim time", "dt", "real-time ×", "clearance", "motor cmd", "thrust"], color)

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
                grid[1], "ACTUATOR CHAIN · command → thrust",
                ["Motor cmd", "Thrust cmd [N]", "Thrust [N]", "Thrust − cmd"],
                ["Left (L)", "Right (R)", "Sum L + R", "Diff R − L"], color)
            p["ctl"] = self._make_table(
                grid[2], "CONTROL LOOPS",
                ["Desired", "Estimate", "Des. − est.", "Truth"],
                ["Speed u [m/s]", "Heading ψ [°]"], color)
            p["err"] = self._make_strip(grid[3], "ESTIMATION ERRORS · estimate − truth", [
                "position m", "heading °", "u m/s", "v m/s", "r °/s"], color)

        # ---------------- zone des graphes ----------------
        ncols, specs = _DEBUG_PLOTS[page]
        graphs = grid[len(ratios) - 1].subgridspec(len(specs) // ncols, ncols, hspace=0.42, wspace=0.17)
        p["plots"] = []
        first = None
        for i, (title, series, scale, floor) in enumerate(specs):
            row, col = divmod(i, ncols)
            ax = self._new_ax(graphs[row, col], sharex=first)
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
            if title == "Motor cmd":
                for level in (-MOTOR_CMD_SAT, MOTOR_CMD_SAT):
                    ax.axhline(level, color=BAD_COLOR, lw=1.0, ls=":")
            if page != "forces" or i == 0:              # forces : même légende pour les 3 axes
                ax.legend(loc="lower right", bbox_to_anchor=(1.0, 0.99), ncol=len(series),
                          fontsize=7.8 * sc, frameon=False, labelcolor=TEXT, borderaxespad=0.0,
                          handlelength=1.3, handletextpad=0.4, columnspacing=0.8)
            if i >= len(specs) - ncols:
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
        pose = next((a["truth"]["pose"] for a in snap["assets"] if a["id"] == self.selected_id), None)
        if pose is None:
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
        params = {"panel_fps": 1.0 / self.panel_dt}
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
                   "dt": snap.get("dt"), "timing": snap.get("timing"),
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
            elif kind == "quit":
                self.timer.stop()
                plt.close(self.fig)
                return
        if got:
            self._panel_refresh()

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

        if self.paused:                             # affichage figé : on garde les données, pas le rendu
            t_now = snap["time"]
            for asset in snap["assets"]:
                entry = self.artists.get(asset["id"])
                if entry is None:
                    entry = self.add_asset(asset)
                pose = asset["truth"]["pose"]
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

        if self.role == "map":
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
        path = d.path or []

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
        entry["path"].set_data([p["x"] for p in path], [p["y"] for p in path])
        if tgt is None:
            entry["target"].set_data([], [])
            entry["target_label"].set_visible(False)
        else:
            entry["target"].set_data([tgt["x"]], [tgt["y"]])
            entry["target_label"].set_text(f'TARGET {asset["id"]}')
            entry["target_label"].set_position((tgt["x"], tgt["y"] - 3))
            entry["target_label"].set_visible(True)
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
          dynamique   : forces propulsion / hydro / Coriolis / total (repère corps -> monde),
                        poussées Tl / Tr aux moteurs, arc du moment de lacet N total.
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
        half_l, half_w = DEBUG_HULL_L / 2.0, DEBUG_HULL_W / 2.0
        body = np.array([[half_l, 0.0], [half_l / 2.0, half_w], [-half_l, half_w],
                         [-half_l, -half_w], [half_l / 2.0, -half_w]])
        arts["hull"].set_xy(body @ np.array([[c, s], [-s, c]]) + (x0, y0))
        arts["hull"].set_visible(True)

        # ---- vitesses (échelle commune, en m/s) ----
        ux, uy = _rot(d.u, 0.0, psi_d)                        # avance
        vx, vy = _rot(0.0, d.v, psi_d)                        # dérive
        sx, sy = ux + vx, uy + vy                           # vitesse sur le fond
        if np.isfinite(d.u_hat):
            psi_hat = d.est["psi_rad"] if np.isfinite(d.est["psi_rad"]) else psi
            ex, ey = _rot(d.u_hat, d.v_hat if np.isfinite(d.v_hat) else 0.0, psi_hat + rot)
        else:
            ex = ey = np.nan
        vel_cur = max((x for x in (np.hypot(sx, sy), abs(d.u), abs(d.v), np.hypot(ex, ey))
                       if np.isfinite(x)), default=0.0)
        vpeak = self._track_peak(peaks, "vel", vel_cur, DEBUG_VEL_FLOOR)
        kv = lmax / vpeak
        arrow(arts["u"], x0, y0, ux * kv, uy * kv, min_len)
        arrow(arts["v"], x0 + ux * kv, y0 + uy * kv, vx * kv, vy * kv, min_len)
        arrow(arts["sog"], x0, y0, sx * kv, sy * kv, min_len)
        arrow(arts["vest"], x0, y0, ex * kv, ey * kv, min_len)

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
        tl = _dig(asset, "debug.actuators.thrust.Tl")
        tr = _dig(asset, "debug.actuators.thrust.Tr")
        tl = tl if np.isfinite(tl) else d.tl                # repli sur la poussée de la vérité terrain
        tr = tr if np.isfinite(tr) else d.tr
        f_vals = [np.hypot(fx, fy) for fx, fy in forces.values()] + [abs(tl), abs(tr)]
        fpeak = self._track_peak(peaks, "force", max((x for x in f_vals if np.isfinite(x)), default=0.0),
                                 DEBUG_FORCE_FLOOR)
        kf = lmax / fpeak
        for key, (fx, fy) in forces.items():
            arrow(arts[key], x0, y0, fx * kf, fy * kf, min_len)
        for key, thrust, side in (("Tl", tl, 1.0), ("Tr", tr, -1.0)):     # flèches posées sur les moteurs (poupe)
            mx, my = _rot(-half_l, side * MOTOR_Y_SIGN * half_w, psi_d)
            tx, ty = _rot(thrust * kf, 0.0, psi_d)
            arrow(arts[key], x0 + mx, y0 + my, tx, ty, min_len)

        # ---- arcs de rotation : vitesse de lacet r et moment de lacet total N ----
        n_tot = _dig(asset, "debug.forces.total.N")
        rpeak = self._track_peak(peaks, "rate", abs(d.r), DEBUG_RATE_FLOOR)
        npeak = self._track_peak(peaks, "moment", abs(n_tot), DEBUG_MOMENT_FLOOR)
        radius = max(0.09 * span, 0.75 * DEBUG_HULL_L)
        stern = psi_d + np.pi                                 # les arcs partent de la poupe, sens du lacet
        self._set_arc(arts["r_arc"], arts["r_head"], x0, y0, radius, stern, d.r / rpeak * DEBUG_ARC_SWEEP)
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
        self.dbg_info.set_text("\n".join((
            f'{entry["type"]} {asset["id"]} · SIM DEBUG' + (" · USV frame" if self.frame_on else ""),
            f"ψ {np.degrees(psi) % 360.0:5.1f}°   SOG {sog:4.2f} m/s   β {_drift_deg(d.u, d.v):+5.1f}°",
            f"velocities : full length = {vpeak:.2f} m/s",
            f"forces     : full length = {fpeak:.1f} N",
            f"arcs ({np.degrees(DEBUG_ARC_SWEEP):.0f}°) : r = {np.degrees(rpeak):.1f} °/s,  N = {npeak:.1f} N·m")))

    def _update_data(self, entry: dict, asset: dict, t_now: float):
        """Données du panneau (échelles qui s'élargissent, historique glissant), alimentées à CHAQUE tick
        pour tous les USV, même quand le panneau n'est pas redessiné."""
        d = _unpack(asset)
        lims = entry["lims"]
        changed = set()
        peak = max(abs(d.ul), abs(d.ur))
        if peak > lims["motor_lim"]:
            lims["motor_lim"] = _nice(peak)
            changed.add("motor")
        peak = max(abs(d.tl), abs(d.tr))
        if peak > lims["thrust_lim"]:
            lims["thrust_lim"] = _nice(peak)
            changed.add("thrust")
        speeds = [x for x in (d.u, d.u_hat, d.sp) if x is not None and np.isfinite(x)]
        need = max(speeds, default=0.0)
        if need > lims["speed_max"]:
            lims["speed_max"] = _nice(need)
            changed.add("speed")
        low = min((x for x in (d.u, d.u_hat) if np.isfinite(x)), default=0.0)
        if low < lims["speed_lo"]:
            lims["speed_lo"] = -_nice(-low)
            changed.add("speed")
        entry["dirty"] |= changed                       # cumulé jusqu'au prochain rafraîchissement du panneau

        h = entry["hist"]
        if h and t_now < h[-1][0]:                      # simulation relancée : on repart de zéro
            h.clear()
        h.append((t_now, d.ul, d.ur, d.tl, d.tr, d.u, d.u_hat, np.nan if d.sp is None else d.sp))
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
        pose, est, tgt, sp, psi_des = d.pose, d.est, d.tgt, d.sp, d.psi_des
        u, v, r, u_hat, v_hat, r_hat = d.u, d.v, d.r, d.u_hat, d.v_hat, d.r_hat
        ul, ur, tl, tr = d.ul, d.ur, d.tl, d.tr
        lims = entry["lims"]
        h = entry["hist"]
        changed = entry["dirty"]
        entry["dirty"] = set()
        p = self.panel

        # ---- échelles du panneau ----
        if "motor" in changed:
            lim = lims["motor_lim"]
            p["ax_motor"].set_ylim(-lim * BAR_HEADROOM, lim * BAR_HEADROOM)
            p["ax_cmd"].set_ylim(-lim * 1.08, lim * 1.08)
        if "thrust" in changed:
            lim = lims["thrust_lim"]
            p["ax_thrust"].set_ylim(-lim * BAR_HEADROOM, lim * BAR_HEADROOM)
            p["ax_thr"].set_ylim(-lim * 1.08, lim * 1.08)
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
        if sp is None:
            p["gauge_sp"].set_visible(False)
            p["gauge_lbl"].set_text("no setpoint")
            p["gauge_lbl"].set_color(TEXT_DIM)
            speed_err = None
        else:
            x_sp = gx + gw * float(np.clip(sp / vmax, 0.0, 1.0))
            p["gauge_sp"].set_xdata([x_sp, x_sp])
            p["gauge_sp"].set_visible(True)
            speed_err = sp - u_hat if np.isfinite(u_hat) else None     # consigne - estimée
            err_txt = "--" if speed_err is None else f"{speed_err:+.2f}"
            p["gauge_lbl"].set_text(f"u_des {sp:.2f}  u_des-û {err_txt}")
            ok = speed_err is not None and abs(speed_err) <= SPEED_TOL
            p["gauge_lbl"].set_color(OK_COLOR if ok else WARN_COLOR)

        # ---- MISSION STATUS : cible, consignes ----
        rn = p["rows_n"]
        rn[0].set_text(f'{belief["path_index"]}/{d.n_path}' if d.n_path else "--")
        if tgt is None:
            rn[1].set_text("--")
            rn[2].set_text("--")
        else:
            rn[1].set_text(f'{tgt["x"]:.1f}, {tgt["y"]:.1f} m')
            rn[2].set_text(_fmt(np.hypot(tgt["x"] - est["x"], tgt["y"] - est["y"]), ".1f", " m"))
        rn[3].set_text("--" if psi_des is None else f"{np.degrees(psi_des) % 360.0:.1f} °")
        rn[4].set_text("--" if sp is None else f"{sp:.2f} m/s")

        # ---- ERRORS : suivi (consigne - estimé) puis estimation (estimé - vrai) ----
        rr = p["rows_er"]
        if psi_des is None or not np.isfinite(est["psi_rad"]):
            rr[0].set_text("--")
            rr[0].set_color(TEXT)
        else:
            herr = _wrap_deg(psi_des - est["psi_rad"])
            rr[0].set_text(f"{herr:+.1f} °")
            rr[0].set_color(OK_COLOR if abs(herr) <= HEADING_TOL_DEG else WARN_COLOR)
        if speed_err is None:
            rr[1].set_text("--")
            rr[1].set_color(TEXT)
        else:
            rr[1].set_text(f"{speed_err:+.2f} m/s")
            rr[1].set_color(OK_COLOR if abs(speed_err) <= SPEED_TOL else WARN_COLOR)
        rr[2].set_text(_fmt(np.hypot(pose["x"] - est["x"], pose["y"] - est["y"]), ".2f", " m"))
        rr[3].set_text(_fmt(_wrap_deg(est["psi_rad"] - pose["psi_rad"]), "+.1f", " °"))
        rr[4].set_text(_fmt(u_hat - u, "+.2f", " m/s"))
        rr[5].set_text(_fmt(v_hat - v, "+.2f", " m/s"))
        rr[6].set_text(_fmt(np.degrees(r_hat - r), "+.1f", " °/s"))

        # ---- GROUND TRUTH (simulateur) ----
        rk = p["rows_k"]
        rk[0].set_text(f'{pose["x"]:.1f}, {pose["y"]:.1f} m')
        rk[1].set_text(f'{np.degrees(pose["psi_rad"]) % 360.0:.1f} °')
        rk[2].set_text(f"{u:+.2f} m/s")
        rk[3].set_text(f"{v:+.2f} m/s")
        rk[4].set_text(f"{np.degrees(r):+.1f} °/s")
        rk[5].set_text(f"{_drift_deg(u, v):+.1f} °")

        # ---- BELIEF (brain) : mêmes grandeurs que la vérité terrain, version estimée ----
        re = p["rows_e"]
        has_xy = np.isfinite(est["x"]) and np.isfinite(est["y"])
        re[0].set_text(f'{est["x"]:.1f}, {est["y"]:.1f} m' if has_xy else "--")
        re[1].set_text(_fmt(np.degrees(est["psi_rad"]) % 360.0, ".1f", " °"))
        re[2].set_text(_fmt(u_hat, "+.2f", " m/s"))
        re[3].set_text(_fmt(v_hat, "+.2f", " m/s"))
        re[4].set_text(_fmt(np.degrees(r_hat), "+.1f", " °/s"))
        re[5].set_text(f"{_drift_deg(u_hat, v_hat):+.1f} °" if np.isfinite(u_hat + v_hat) else "--")

        # ---- histogrammes ----
        self._set_bars(p["motor_bars"], p["motor_texts"], (ul, ur))
        self._set_bars(p["thrust_bars"], p["thrust_texts"], (tl, tr))
        self._set_bars(p["vel_bars"], p["vel_texts"], (u, u_hat, np.nan if sp is None else sp))
        p["thrust_title"].set_text(f"THRUST  Σ {tl + tr:+.2f} {THRUST_UNIT}")

        # ---- historiques glissants ----
        a = np.asarray(h, dtype=float)
        x = a[:, 0] - t_now                             # 0 = maintenant, négatif = passé
        p["line_ul"].set_data(x, a[:, 1])
        p["line_ur"].set_data(x, a[:, 2])
        p["line_tl"].set_data(x, a[:, 3])
        p["line_tr"].set_data(x, a[:, 4])
        p["line_u"].set_data(x, a[:, 5])
        p["line_est"].set_data(x, a[:, 6])
        p["line_sp"].set_data(x, a[:, 7])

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
        put(st[3], _num((snap.get("timing") or {}).get("real_time_factor")), ".2f")
        clearance = val("debug.environment.clearance")
        put(st[4], clearance, ".1f", " m")
        st[4].set_color(BAD_COLOR if clearance <= 0 else
                        WARN_COLOR if clearance < CLEARANCE_WARN else TEXT)
        flags = (asset.get("debug") or {}).get("actuators") or {}
        for cell, key in ((st[5], "cmd_saturated"), (st[6], "thrust_saturated")):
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
            cmd = [val("debug.actuators.cmd.Ul"), val("debug.actuators.cmd.Ur")]
            tc = [val("debug.actuators.thrust_cmd.Tl"), val("debug.actuators.thrust_cmd.Tr")]
            th = [val("debug.actuators.thrust.Tl"), val("debug.actuators.thrust.Tr")]
            columns = [cmd, tc, th, [th[0] - tc[0], th[1] - tc[1]]]
            for c, (left, right) in enumerate(columns):
                for j, x in enumerate((left, right, left + right, right - left)):
                    put(p["act"][j][c], x, "+.2f")
            for j in range(2):
                p["act"][j][0].set_color(BAD_COLOR if abs(cmd[j]) >= MOTOR_CMD_SAT else TEXT)

            u_row, psi_row = p["ctl"]
            put(u_row[0], val("belief.desired_speed"))
            put(u_row[1], val("belief.estimated_speed.u_hat"))
            put(u_row[2], val("debug.control.u_err"))
            put(u_row[3], val("truth.speed.u"))
            put(psi_row[0], val("belief.desired_heading", _R2D) % 360.0, ".1f")
            put(psi_row[1], val("belief.estimated_pose.psi_rad", _R2D) % 360.0, ".1f")
            put(psi_row[2], val("debug.control.psi_err", _R2D), "+.1f")
            put(psi_row[3], val("truth.pose.psi_rad", _R2D) % 360.0, ".1f")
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
            peak = float(np.abs(finite).max()) if finite.size else 0.0
            lim = _nice(max(peak, floor))
            ax.set_ylim(-0.05 * lim if scale == "pos" else -lim, lim)


def _panel_process_main(q_in, q_out, params: dict):
    """Point d'entrée du processus du panneau (doit rester au niveau module pour être importable par
    « spawn »). Attend le premier snapshot du processus principal, construit la fenêtre du panneau,
    puis tourne sur sa propre boucle Qt, à sa propre cadence."""
    msg = q_in.get(timeout=120)                         # ("snap", snapshot, couleurs)
    snap, colors = msg[1], msg[2]
    gui = graphical_interface(params, lambda: {}, lambda: snap,
                              _role="panel", _ipc=(q_in, q_out), _colors=colors)
    gui._panel_ingest(snap, colors)
    gui._panel_refresh()
    gui.run()