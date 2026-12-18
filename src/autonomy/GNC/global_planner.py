import numpy as np
import math
import heapq
import matplotlib.pyplot as plt


def A_star(grid_map:np.ndarray, cost_map:np.ndarray, start_ind:tuple, goal_ind:tuple, blocked_threshold:int = 255,  w = 0.1, wp_min_dist:float  =  15) -> list[tuple] | None:

    # g_score: calculated path cost from start to current
    # h_score: estimated cost from current to end. euclidian distance
    # f_score: g_score + h_score

    if start_ind is None or goal_ind is None:
        print("start or goal outside the grid")
        return None
    start_ind, goal_ind = tuple(start_ind), tuple(goal_ind)

    if cost_map[start_ind] >= blocked_threshold: 
        print("start node is an obstacle")
        return None
    if cost_map[goal_ind] >= blocked_threshold: 
        print("end node is an obstacle")
        return None
    

    g_score_dict : dict[tuple, float] = {start_ind:0.0}
    h_start_score = math.hypot(goal_ind[0]-start_ind[0], goal_ind[1]-start_ind[1])
    f_start_score = g_score_dict[start_ind] + h_start_score
    
    open_heap = [(f_start_score, start_ind)]
    closed_set = set()
    parent_dict : dict[tuple, tuple]= {start_ind:None}

    def reconstructed_path(current_ind):
        path_in_coords = []
        while current_ind is not None:
            if len(path_in_coords) == 0 or math.hypot(grid_map[current_ind][0]-path_in_coords[-1][0],
                                            grid_map[current_ind][1]-path_in_coords[-1][1]) >= wp_min_dist:
                path_in_coords.append(grid_map[current_ind])
            current_ind = parent_dict[current_ind]
        return path_in_coords[::-1]


    while open_heap:
        f_current_score, current_ind = heapq.heappop(open_heap) # selects the lement with the lowest f_score

        #checks if wa already treated. (one node can appera multiple times in the heap with old outdated f_scores)
        if current_ind in closed_set:
            continue

        # Check if goal_node is reached
        if current_ind == goal_ind:
            return reconstructed_path(current_ind)

        closed_set.add(current_ind)

        # Check all neighboring nodes
        potential_nb_list = [((current_ind[0] + di, current_ind[1] + dj), math.hypot(di, dj))
                          for di in (-1, 0, 1) for dj in (-1, 0, 1)
                          if (di, dj) != (0,0)]
        
        for potential_nb, nb_dist in potential_nb_list:

            if 0 <= potential_nb[0] < cost_map.shape[0] and  0 <= potential_nb[1] < cost_map.shape[1]:
                nb_ind = (potential_nb[0], potential_nb[1])
            else:
                continue

            # Was nb already set as current? is it blocked?
            if nb_ind in closed_set or cost_map[nb_ind] >= blocked_threshold:
                continue

            tentative_g = g_score_dict[current_ind] + nb_dist * (1 + w *cost_map[nb_ind])

            # Was nb already seen ? (seen => inside open_heap  => inside g_score_dict)
            # if so, is the new g_score better then the existing one?
            if nb_ind not in g_score_dict or tentative_g < g_score_dict[nb_ind]: # if first true, second not executed so no error.
                parent_dict[nb_ind] = current_ind
                g_score_dict[nb_ind] = tentative_g
                h_score_nb_ind = math.hypot(goal_ind[0] - nb_ind[0], goal_ind[1] - nb_ind[1])
                f_score_nb_ind = tentative_g + h_score_nb_ind
                heapq.heappush(open_heap, (f_score_nb_ind, nb_ind))

    #open_list is empty and no node equals goal_node: No path available.
    return None

def smooth_path_with_hermite_spline(path_in_coords:list[tuple], wp_min_dist:float = 0.5) -> list[tuple]:
    """
    Using Hermite spline method
    """

    # Generate the tangeant vectors for each waypoint
    tangents = []
    for i in range(len(path_in_coords)):
        if i == 0:
            tangent = (path_in_coords[i+1][0] - path_in_coords[i][0],
                       path_in_coords[i+1][1] - path_in_coords[i][1])
        elif i == len(path_in_coords)-1:
            tangent = (path_in_coords[i][0] - path_in_coords[i-1][0],
                       path_in_coords[i][1] - path_in_coords[i-1][1])
        else:
            tangent = ((path_in_coords[i+1][0] - path_in_coords[i-1][0])/2,
                       (path_in_coords[i+1][1] - path_in_coords[i-1][1])/2)
        tangents.append(tangent)

    # Generate the smoothed path using Hermite spline interpolation
    smoothed_path = []
    for i in range(len(path_in_coords)-1):
        
        P0, P1 = path_in_coords[i], path_in_coords[i+1]
        T0, T1 = tangents[i], tangents[i+1]
        t_values = np.linspace(0, 1, 10) # 10 is arbitrary
        
        for t in t_values:
            h00 = 2*t**3 - 3*t**2 + 1
            h10 = t**3 - 2*t**2 + t
            h01 = -2*t**3 + 3*t**2
            h11 = t**3 - t**2

            x = h00*P0[0] + h10*T0[0] + h01*P1[0] + h11*T1[0]
            y = h00*P0[1] + h10*T0[1] + h01*P1[1] + h11*T1[1]


            if len(smoothed_path) == 0 or math.hypot(x - smoothed_path[-1][0], 
                                                     y - smoothed_path[-1][1]) >= wp_min_dist:
                smoothed_path.append((x, y))

    return smoothed_path
    
import numpy as np
import math
import heapq


def AWJ_Theta_star(grid_map: np.ndarray, cost_map: np.ndarray, start_ind: tuple, goal_ind: tuple,
                   blocked_threshold: int = 255, w=0.1, wp_min_dist: float = 0.0,
                   adaptive_weight: bool = True, obs_radius: int = 2) -> list[tuple] | None:
    """
    Adaptive Weighted Jump Theta* (Ni et al., Discover Applied Sciences 2025, 7:1343).

    Same inputs / outputs as A_star:
      grid_map : array (H, W, 2) giving the coordinates of each cell
      cost_map : array (H, W), cell >= blocked_threshold is an obstacle
      returns  : list of coordinates (grid_map values) from start to goal, or None

    Extra (optional) parameters:
      adaptive_weight : if False, omega = 1 (plain J-Theta*, h admissible)
      obs_radius      : half-size of the window used to count obstacles ("obs" in the paper)

    Notes:
      - Moves: 8-connected, no corner cutting (a diagonal step needs both orthogonal cells free),
        which is stricter than A_star and is the rule standard JPS forced-neighbor pruning relies on.
      - Edge cost is the same as in A_star: dist * (1 + w * cost[cell]) summed over the cells crossed.
      - JPS assumes uniform costs. Here, a jump stops as soon as the cell cost changes, so the
        algorithm stays correct on a cost map (it just jumps less on non-uniform terrain).
      - Because Theta* produces sparse any-angle vertices, wp_min_dist defaults to 0: a
        distance filter could remove real corners and make the path cross obstacles.
    """

    if start_ind is None or goal_ind is None:
        print("start or goal outside the grid")
        return None
    start, goal = tuple(start_ind), tuple(goal_ind)

    if cost_map[start] >= blocked_threshold:
        print("start node is an obstacle")
        return None
    if cost_map[goal] >= blocked_threshold:
        print("end node is an obstacle")
        return None

    H, W = cost_map.shape
    costs = cost_map.tolist()                       # python lists: faster scalar access
    free = (cost_map < blocked_threshold).tolist()

    def walk(i, j):
        return 0 <= i < H and 0 <= j < W and free[i][j]

    # ------------------------------------------------------------------ line of sight + cost
    def line_cost(a, b):
        """
        Exact grid traversal of the segment a->b (cell centers). Returns the cost
        sum(length_in_cell * (1 + w * cost[cell])), or None if the segment crosses an obstacle
        (or squeezes through a corner shared by two obstacles).
        """
        i, j = a
        dx, dy = b[0] - i, b[1] - j
        if dx == 0 and dy == 0:
            return 0.0
        adx, ady = abs(dx), abs(dy)
        sx = 1 if dx > 0 else -1
        sy = 1 if dy > 0 else -1
        length = math.hypot(dx, dy)
        INF = float("inf")
        kx = ky = 0
        t = 0.0
        total = 0.0
        while True:
            # next cell-boundary crossing along x and y, as integers over a common denominator
            if adx == 0:
                tx, ty, den = INF, 2 * ky + 1, 2 * ady
            elif ady == 0:
                tx, ty, den = 2 * kx + 1, INF, 2 * adx
            else:
                tx, ty, den = (2 * kx + 1) * ady, (2 * ky + 1) * adx, 2 * adx * ady
            tmin = min(tx, ty)
            t_next = min(tmin / den, 1.0)
            total += (t_next - t) * length * (1 + w * costs[i][j])
            if tmin >= den:
                return total
            t = t_next
            if tx < ty:
                i += sx; kx += 1
            elif ty < tx:
                j += sy; ky += 1
            else:                                       # passes exactly through a cell corner
                if not walk(i + sx, j) or not walk(i, j + sy):
                    return None
                i += sx; j += sy; kx += 1; ky += 1
            if not walk(i, j):
                return None

    # ------------------------------------------------------------------ jump (JPS)
    def jump(x, y, dx, dy):
        while True:
            nx, ny = x + dx, y + dy
            if not walk(nx, ny):
                return None
            if dx and dy and (not walk(x + dx, y) or not walk(x, y + dy)):
                return None                             # no corner cutting
            if (nx, ny) == goal:
                return goal
            if costs[nx][ny] != costs[x][y]:            # terrain change => stop here
                return (nx, ny)
            if dx and dy:
                if jump(nx, ny, dx, 0) is not None or jump(nx, ny, 0, dy) is not None:
                    return (nx, ny)
            elif dx:                                    # forced neighbors (obstacle behind a side cell)
                if (not walk(nx - dx, ny + 1) and walk(nx, ny + 1)) or \
                   (not walk(nx - dx, ny - 1) and walk(nx, ny - 1)):
                    return (nx, ny)
            else:
                if (not walk(nx + 1, ny - dy) and walk(nx + 1, ny)) or \
                   (not walk(nx - 1, ny - dy) and walk(nx - 1, ny)):
                    return (nx, ny)
            x, y = nx, ny

    ALL_DIRS = [(di, dj) for di in (-1, 0, 1) for dj in (-1, 0, 1) if (di, dj) != (0, 0)]

    def directions(node):
        d = dir_dict.get(node)
        if d is None:
            return ALL_DIRS
        dx, dy = d
        x, y = node
        px, py = x - dx, y - dy
        if 0 <= px < H and 0 <= py < W and costs[px][py] != costs[x][y]:
            return ALL_DIRS                             # entered a new terrain: no safe pruning
        if dx and dy:
            return [(dx, dy), (dx, 0), (0, dy)]
        dirs = [d]
        if dx:
            for sy in (1, -1):
                if not walk(x - dx, y + sy) and walk(x, y + sy):
                    dirs += [(0, sy), (dx, sy)]
        else:
            for sx in (1, -1):
                if not walk(x + sx, y - dy) and walk(x + sx, y):
                    dirs += [(sx, 0), (sx, dy)]
        return dirs

    # ------------------------------------------------------------------ adaptive heuristic
    obs_cache: dict[tuple, int] = {}

    def obstacles_near(node):
        if node not in obs_cache:
            i, j = node
            i0, i1 = max(0, i - obs_radius), min(H, i + obs_radius + 1)
            j0, j1 = max(0, j - obs_radius), min(W, j + obs_radius + 1)
            window = cost_map[i0:i1, j0:j1]
            obs_cache[node] = int(np.count_nonzero(window >= blocked_threshold))
        return obs_cache[node]

    def heuristic(node):
        h_basic = math.hypot(goal[0] - node[0], goal[1] - node[1])
        if not adaptive_weight or h_basic == 0:
            return h_basic
        H_ratio = math.hypot(node[0] - start[0], node[1] - start[1]) / h_basic    # eq. (4)
        omega = 1.0 + math.exp(-(H_ratio + obstacles_near(node)))                 # eq. (3), in (1, 2]
        return omega * h_basic                                                    # eq. (2)

    # ------------------------------------------------------------------ search
    g_dict: dict[tuple, float] = {start: 0.0}
    parent_dict: dict[tuple, tuple | None] = {start: None}
    dir_dict: dict[tuple, tuple] = {}
    closed_set = set()
    open_heap = [(heuristic(start), start)]

    def reconstructed_path(current):
        path = []
        while current is not None:
            c = tuple(grid_map[current])
            if len(path) == 0 or math.hypot(c[0] - path[-1][0], c[1] - path[-1][1]) >= wp_min_dist:
                path.append(c)
            current = parent_dict[current]
        path = path[::-1]
        # always keep the real start point
        s = tuple(grid_map[start])
        if path[0] != s:
            if len(path) > 1:
                path[0] = s
            else:
                path.insert(0, s)
        return path

    while open_heap:
        _, current = heapq.heappop(open_heap)

        if current in closed_set:
            continue
        if current == goal:
            return reconstructed_path(current)
        closed_set.add(current)

        par = parent_dict[current]
        for d in directions(current):
            jp = jump(current[0], current[1], d[0], d[1])
            if jp is None or jp in closed_set:
                continue

            # Theta* update: try parent(current) -> jp (line of sight), and current -> jp
            best_g, best_parent = None, None
            if par is not None:
                c2 = line_cost(par, jp)
                if c2 is not None:
                    best_g, best_parent = g_dict[par] + c2, par
            c1 = line_cost(current, jp)
            if c1 is None:
                continue
            g1 = g_dict[current] + c1
            if best_g is None or g1 < best_g:
                best_g, best_parent = g1, current

            # node screening: only keep jp if it improves on what is already known
            if jp not in g_dict or best_g < g_dict[jp]:
                g_dict[jp] = best_g
                parent_dict[jp] = best_parent
                dir_dict[jp] = d
                heapq.heappush(open_heap, (best_g + heuristic(jp), jp))

    return None