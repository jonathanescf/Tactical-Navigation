import numpy as np
import math
import heapq
import matplotlib.pyplot as plt





def create_global_path(grid_map:np.ndarray, cost_map:np.ndarray, start_ind:tuple, goal_ind:tuple, blocked_threshold:int = 255, w = 0.1, wp_min_dist:float = 0):
    
    # path = A_star(grid_map, cost_map, start_ind, goal_ind, blocked_threshold, w, wp_min_dist)
    path = lazy_THETA_star(grid_map, cost_map, start_ind, goal_ind, blocked_threshold, w, wp_min_dist)
    # path = smooth_path_with_hermite_spline(path, wp_min_dist= 1)
    # path = round_path_corners(path, turn_radius = 10.0, arc_step = 1, min_turn_angle = math.radians(45))
    
    return path 


def A_star(grid_map:np.ndarray,
           cost_map:np.ndarray,
           start_ind:tuple,
           goal_ind:tuple,
           blocked_threshold:int = 255,
           w = 0.1,
           wp_min_dist:float = 15) -> list[tuple] | None:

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
  

def lazy_THETA_star(grid_map:np.ndarray, 
               cost_map:np.ndarray, 
               start_ind:tuple, 
               goal_ind:tuple, 
               blocked_threshold:int = 255,  
               w = 0.1, 
               wp_min_dist:float = 15) -> list[tuple] | None:
    
    # g_score: calculated path cost from start to current
    # h_score: estimated cost from current to end. euclidian distance
    # f_score: g_score + h_score
    
    #! Change of plan, better to act on a binary grid for this algo.
    cost_map[cost_map < 255] = 0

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
    parent_dict : dict[tuple, tuple]= {start_ind:start_ind}
    
    def h_score(nb_ind, nb_dist):
        return nb_dist * (1 + w *cost_map[nb_ind])

    def reconstructed_path(current_ind):
        path_in_coords = []
        while True:
            if len(path_in_coords) == 0 or math.hypot(grid_map[current_ind][0]-path_in_coords[-1][0],
                                            grid_map[current_ind][1]-path_in_coords[-1][1]) >= wp_min_dist:
                path_in_coords.append(grid_map[current_ind])
            if parent_dict[current_ind] == current_ind:   # start atteint
                break
            current_ind = parent_dict[current_ind]
        return path_in_coords[::-1]

    def bresenham(a, b):
        (i0, j0), (i1, j1) = a, b
        di, dj = abs(i1 - i0), abs(j1 - j0)
        si = 1 if i1 > i0 else -1
        sj = 1 if j1 > j0 else -1
        err = di - dj
        cells = [(i0, j0)]
        while (i0, j0) != (i1, j1):
            e2 = 2 * err
            if e2 > -dj:
                err -= dj; i0 += si
            if e2 < di:
                err += di; j0 += sj
            cells.append((i0, j0))
        return cells

    def line_cost(a, b, cost_map, blocked_threshold, w):
            ''' None si le segment a->b traverse un obstacle,
            sinon longueur * (1 + w * coût moyen des cellules traversées).
            Pour deux cellules adjacentes = h_score(b, dist). '''
            cells = bresenham(a, b)
            cell_costs = [float(cost_map[c]) for c in cells[1:]]   # on exclut a lui-même

            if not cell_costs:                              # a == b
                return 0.0
            if max(cell_costs) >= blocked_threshold:        # obstacle sur le segment
                return None

            length = math.hypot(b[0] - a[0], b[1] - a[1])
            mean_cost = sum(cell_costs) / len(cell_costs)
            return length * (1 + w * mean_cost)
        
    while open_heap:
        f_current_score, current_ind = heapq.heappop(open_heap) # selects the element with the lowest f_score

        #checks if wa already treated. (one node can appera multiple times in the heap with old outdated f_scores)
        if current_ind in closed_set:
            continue
        
        # Check all neighboring nodes
        potential_nb_list = [((current_ind[0] + di, current_ind[1] + dj), math.hypot(di, dj))
                          for di in (-1, 0, 1) for dj in (-1, 0, 1)
                          if (di, dj) != (0,0)]

       
        ### Set vertex to correct the LOS assumption
        parent_ind = parent_dict[current_ind]
        #not correcting on start_ind
        if parent_ind is not None:
            seg_cost = line_cost(parent_ind, current_ind, cost_map, blocked_threshold, w)            
            # if within LOS
            if seg_cost is not None:
                # we recompute g with the actual cost and not the heuristic h
                g_score_dict[current_ind] = g_score_dict[parent_ind] + seg_cost
            else:
                # blkocked LOS 
                best_g, best_parent = math.inf, None
                for nb, nb_dist in potential_nb_list:
                    if nb in closed_set:  # un nœud fermé est forcément dans la grille
                        cand_g = g_score_dict[nb] + h_score(current_ind, nb_dist)
                        if cand_g < best_g:
                            best_g, best_parent = cand_g, nb
                if best_parent is not None:
                    parent_dict[current_ind] = best_parent
                    g_score_dict[current_ind] = best_g
        ### end of set vertex

        # Check if goal_node is reached
        if current_ind == goal_ind:
            return reconstructed_path(current_ind)

        closed_set.add(current_ind)
        
        # reading agagin because the parent might have changed, parent_ind might be outdated
        parent_ind = parent_dict[current_ind]
        for potential_nb, nb_dist in potential_nb_list:

            if 0 <= potential_nb[0] < cost_map.shape[0] and  0 <= potential_nb[1] < cost_map.shape[1]:
                nb_ind = (potential_nb[0], potential_nb[1])
            else:
                continue

            # Was nb already set as current? is it blocked?
            if nb_ind in closed_set or cost_map[nb_ind] >= blocked_threshold:
                continue

            # assuming parent is within los of neighbor so compute g of neighbors from parent
            nb_dist_from_parent = math.hypot(nb_ind[0] - parent_ind[0], nb_ind[1] - parent_ind[1])
            tentative_g = g_score_dict[parent_ind] + h_score(nb_ind, nb_dist_from_parent)

            # Was nb already seen ? (seen => inside open_heap  => inside g_score_dict)
            # if so, is the new g_score better then the existing one?
            if nb_ind not in g_score_dict or tentative_g < g_score_dict[nb_ind]: # if first true, second not executed so no error.
                parent_dict[nb_ind] = parent_ind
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