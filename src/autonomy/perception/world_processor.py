import cv2
import numpy as np
import matplotlib.pyplot as plt

class process_world: 
    def __init__(self, 
                 specs,
                 discret_terrain_occupancy_grid, 
                 discrete_terrain_res, 
                 discrete_terrain_origin, 
                 low_res,  
                 decay_length):
        self.discrete_terrain_occupancy = discret_terrain_occupancy_grid   #outside input, we could say it comes from satelite or a aerial drone
        self.discrete_terrain_origin = discrete_terrain_origin #coords of top left corner (NW corner)
        self.discrete_terrain_res = discrete_terrain_res #size of one cell in discrete terrain

        # Eahc of these following maps is used for the logic in autonomy, it is of lower resolution
        self.low_res = low_res # size of one cell in the computed gridmaps
        self.occupancy_gridmap = self.build_occupancy_gridmap()
        self.coord_gridmap = self.build_coord_gridmap()
        self.inflated_occupancy_gridmap = self.inflate(self.occupancy_gridmap, specs["length"])
        self.cost_gridmap = self.build_cost_gridmap(self.inflated_occupancy_gridmap, decay_length)

    def build_occupancy_gridmap(self):

        factor = round(self.low_res / self.discrete_terrain_res)

        h, w = self.discrete_terrain_occupancy.shape
        pad_h = (-h) % factor
        pad_w = (-w) % factor
        padded = np.pad(self.discrete_terrain_occupancy, ((0, pad_h), (0, pad_w)),
                        mode="constant", constant_values=0)

        H, W = padded.shape
        blocks = padded.reshape(H // factor, factor, W // factor, factor)
        return blocks.max(axis=(1, 3))

    def build_coord_gridmap(self):
        """array (H, W, 2) : coord_gridmap[i, j] = (x, y), coords du centre de la cellule (i, j).
        discrete_terrain_origin = coin SUD-OUEST de la grille (x minimal, y minimal).
        La ligne 0 reste en haut (nord), donc le reste du code n'est pas affecté."""
        H, W = self.occupancy_gridmap.shape
        x0, y0 = self.discrete_terrain_origin

        xs = x0 + (np.arange(W) + 0.5) * self.low_res
        ys = y0 + (H - np.arange(H) - 0.5) * self.low_res   # i = 0 -> haut, i = H-1 -> bas

        X, Y = np.meshgrid(xs, ys)
        return np.stack((X, Y), axis=-1)

    def build_cost_gridmap(self, inflated_map, affected_distance):

        ### Putting an exponential decrease cost

        occ = inflated_map.astype(bool)
        free = (~occ).astype(np.uint8)    # array: 0 is obstacle one is free

        dist = cv2.distanceTransform(free, cv2.DIST_L2, cv2.DIST_MASK_PRECISE) # computes nb of cell distance from 0 value cells
        dist = dist * self.low_res              # cell dist unit -> meter unit

        k = np.log(255) / affected_distance
        cost = 255 * np.exp(-k * dist)

        cost[occ] = 255

        return np.rint(np.clip(cost, 0, 255)).astype(np.uint8)
    
    def inflate(self, occupancy_gridmap, inflation_length):
        ### inflating the obstacles by dilating the image.
        r = int(np.ceil(inflation_length / self.low_res))

        yy, xx = np.ogrid[-r:r + 1, -r:r + 1] #
        kernel = (xx**2 + yy**2 <= r**2).astype(np.uint8)

        inflated_map = cv2.dilate(occupancy_gridmap, kernel)
        
        return inflated_map
    
    def get_ind_from_coord(self, x, y):
        i_max, j_max, _ = np.shape(self.coord_gridmap)
        x0, y0 = self.coord_gridmap[-1, 0]
        j = int(round((x - x0) / self.low_res))
        k = int(round((y - y0) / self.low_res))
        i = i_max - 1 - k # Y axis inverted wr to i (Y[::-1])
        if 0 <= i < i_max and 0 <= j < j_max:
            return i, j
        return None

    def plot_world_grid(self, path=None):
        gm = self.gridmap
        res = self.gridmap_precision
        costmap = self.costmap

        x_left,  y_top    = gm[0, 0]
        x_right, y_bottom = gm[-1, -1]
        extent = [x_left - res/2, x_right + res/2, y_bottom - res/2, y_top + res/2]

        fig, ax = plt.subplots(figsize=(7, 7))
        ax.imshow(costmap, extent=extent, cmap="gray_r", origin="upper", vmin=0, vmax=255)
        ax.set_title(f"World model (res = {res} m)")

        if path is not None and len(path) > 0:
            pts = np.asarray(path)          # (N, 2) en mètres
            ax.plot(pts[:, 0], pts[:, 1], "r-o", linewidth=2, markersize=3)
            ax.plot(*pts[0],  "go", markersize=9, label="départ")
            ax.plot(*pts[-1], "b*", markersize=14, label="but")

        ax.set_aspect("equal")
        ax.set_xlabel("x [m]")
        ax.set_ylabel("y [m]")
        plt.tight_layout()
        plt.show()