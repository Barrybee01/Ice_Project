import os
import numpy as np
import matplotlib.pyplot as plt
import gudh
from matplotlib.patches import Circle, Polygon
from matplotlib.gridspec import GridSpec
from adjustText import adjust_text


# Random point cloud
random_seed = None
n_points = 25

x_range = (0, 10) #BD range
y_range = (0, 6)

n_features = 4 #Filtration steps
n_filtration_steps = 6
min_persistence = 0.05

# circumsphere params
ball_color = "lightgrey"
ball_alpha = 0.40
ball_edge_color = "0.65"
ball_edge_width = 0.8

# points
atom_color = "black"
atom_size = 18

# alpha complex edges
edge_color = "0.45"
edge_width = 1.0

# alpha complex triangles
triangle_color = "0.85"
triangle_alpha = 0.45

# highlighted rings
ring_width = 2.8
cmap = plt.get_cmap("tab10")

show_balls = True #diagnostic
show_edges = True
show_triangles = True

persist_highlighted_rings = True #ring stays highlighted after it is killed
dead_ring_linestyle = "--"
dead_ring_opacity = 0.65

ncols = 3
figure_width = 9
filtration_row_height = 2.4
pd_height = 4.5

horizontal_spacing = 0.01
vertical_spacing = 0.20

filtration_padding = 1.05
filtration_label_padding = 8 #subfig controls

pd_point_size = 100 #PD 
pd_label_fontsize = 16
pd_label_spacing = 1.5
pd_axis_padding = 1.20

fontsize = 16
dpi = 400

save_figure = True
output_dir = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
output_name = "Alpha_filtration"

# output_dir = r"E:\PhD project\Alpha filtration"


def make_rng(seed):
    if seed is None:
        actual_seed = int(np.random.SeedSequence().entropy)
    else:
        actual_seed = int(seed)

    rng = np.random.default_rng(actual_seed)
    return rng, actual_seed

def generate_point_cloud(rng):
    x = rng.uniform(*x_range, n_points)
    y = rng.uniform(*y_range, n_points)
    points = np.column_stack((x, y))
    return points


def calculate_alpha_complex(points):
    alpha_complex = gudhi.AlphaComplex(points=points)
    simplex_tree = alpha_complex.create_simplex_tree()
    simplex_tree.persistence(homology_coeff_field=2, min_persistence=0)
    filtration = list(simplex_tree.get_filtration())
    return simplex_tree, filtration

def extract_ring_features(filtration): #PH back projection
    simplices = [tuple(sorted(simplex)) for simplex, value in filtration]
    values = np.array([value for simplex, value in filtration], dtype=float)
    simplex_indices = {simplex: i for i, simplex in enumerate(simplices)}

    reduced_columns = {}
    pivot_columns = {}
    features = []

    for j, simplex in enumerate(simplices):
        column = set()
        if len(simplex) > 1:
            for i in range(len(simplex)):
                face = simplex[:i] + simplex[i + 1:]
                column.add(simplex_indices[face])

        while column:
            pivot = max(column)
            if pivot not in pivot_columns: #diagnistic
                break

            previous = pivot_columns[pivot]
            column ^= reduced_columns[previous]

        reduced_columns[j] = column.copy()

        if not column:
            continue

        pivot = max(column)
        pivot_columns[pivot] = j
        birth_simplex = simplices[pivot]
        death_simplex = simplex

        # A 1D feature is born at an edge and dies at a triangle.

        if len(birth_simplex) != 2:
            continue

        if len(death_simplex) != 3:
            continue

        birth = values[pivot]
        death = values[j]
        persistence = death - birth

        if persistence <= min_persistence:
            continue

        cycle_edges = sorted([simplices[k] for k in reduced_columns[j] if len(simplices[k]) == 2])

        features.append({
            "birth": birth,
            "death": death,
            "persistence": persistence,
            "edges": cycle_edges})


    features.sort(key=lambda feature: feature["persistence"], reverse=True) #grab most persistent rings
    features = features[:n_features]
    features.sort(key=lambda feature: feature["birth"]) #sorts by persistence

    for i, feature in enumerate(features):
        feature["id"] = i + 1
        feature["color"] = cmap(i % cmap.N)

    return features


def select_filtration_scales(features):
    births = np.unique([feature["birth"] for feature in features]) #includes every selected ring
    deaths = np.unique([feature["death"] for feature in features])

    final_scale = deaths.max()
    essential_scales = np.unique(np.concatenate(([0.0], births, [final_scale])))

    if len(essential_scales) >= n_filtration_steps: #keeps all birth events
        scales = essential_scales

    else:
        additional_events = np.setdiff1d(deaths, essential_scales)
        remaining = n_filtration_steps - len(essential_scales)

        if len(additional_events) > remaining:
            indices = np.linspace(0, len(additional_events) - 1, remaining)
            indices = np.round(indices).astype(int)
            additional_events = additional_events[indices]

        scales = np.unique(np.concatenate((essential_scales, additional_events)))

    while len(scales) < n_filtration_steps:
        gaps = np.diff(scales)
        largest_gap = np.argmax(gaps)
        midpoint = (scales[largest_gap] + scales[largest_gap + 1]) / 2
        scales = np.sort(np.append(scales, midpoint))

    scales[1:] = np.nextafter(scales[1:], np.inf) #evaluates immediately after each event

    return scales


def draw_filtration(ax, points, filtration, features, alpha):
    radius = np.sqrt(max(alpha, 0.0))

    if show_balls and radius > 0: #circumsphere expansion
        for point in points:
            circle = Circle(point, radius, facecolor=ball_color, edgecolor=ball_edge_color,linewidth=ball_edge_width, alpha=ball_alpha, zorder=1)
            ax.add_patch(circle)

    # --------------------------------------------------------
    # Filled triangles
    # --------------------------------------------------------

    if show_triangles: #displayes the simplicial complex
        for simplex, value in filtration:
            if len(simplex) != 3 or value > alpha:
                continue

            triangle = Polygon(points[list(simplex)], closed=True, facecolor=triangle_color,
                               edgecolor="none", alpha=triangle_alpha, zorder=2)

            ax.add_patch(triangle)

    if show_edges: #edge features of complex
        for simplex, value in filtration:
            if len(simplex) != 2 or value > alpha:
                continue

            coords = points[list(simplex)]
            ax.plot(coords[:, 0], coords[:, 1], color=edge_color, linewidth=edge_width, zorder=3)

    for feature in features:
        birth = feature["birth"]
        death = feature["death"]

        if alpha < birth: #diagnostic, this should not be needed
            continue

        if alpha < death:
            linestyle = "-"
            opacity = 1.0
            ring_zorder = 5

        elif persist_highlighted_rings:
            linestyle = dead_ring_linestyle
            opacity = dead_ring_opacity
            ring_zorder = 4

        else:
            continue

        for edge in feature["edges"]:
            coords = points[list(edge)]
            ax.plot(coords[:, 0], coords[:, 1], color=feature["color"], linewidth=ring_width,linestyle=linestyle, alpha=opacity, zorder=ring_zorder)


    ax.scatter(points[:, 0], points[:, 1], color=atom_color, s=atom_size, zorder=6)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])

    for spine in ax.spines.values():
        spine.set_visible(False)


def draw_persistence_diagram(ax, features):
    maximum = max(feature["death"] for feature in features) * pd_axis_padding

    ax.plot([0, maximum], [0, maximum], color="black", linewidth=1.2, zorder=1) #BD line

    texts = []
    birth_values = []
    death_values = []

    for feature in features: #Only show needed rings
        birth = feature["birth"]
        death = feature["death"]
        color = feature["color"]
        birth_values.append(birth)
        death_values.append(death)

        ax.scatter(birth, death, color=color, edgecolor="black",linewidth=0.5, s=pd_point_size, zorder=4)
        ax.plot([birth, birth], [0, death], color=color, linestyle="--",linewidth=1.0, alpha=0.55, zorder=2)
        text = ax.text(birth + maximum * 0.035, death + maximum * 0.035,rf"$C_{feature['id']}$", color=color, fontsize=pd_label_fontsize, zorder=5)
        texts.append(text)

    ax.set_xlim(0, maximum)
    ax.set_ylim(0, maximum)
    ax.set_xlabel("Birth", fontsize=fontsize)
    ax.set_ylabel("Death", fontsize=fontsize)
    ax.tick_params(labelsize=fontsize - 1)
    ax.set_aspect("equal")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    return texts, birth_values, death_values


def adjust_pd_labels(ax, texts, birth_values, death_values): #This should???? make it so that the labels are moved to more visible regions instead of being hidden by a neighbouring point
    obstacle_x = []
    obstacle_y = []

    for birth, death in zip(birth_values, death_values):
        obstacle_x.extend(np.full(150, birth))
        obstacle_y.extend(np.linspace(0, death, 150))

    obstacle_x.extend(birth_values)
    obstacle_y.extend(death_values)
    maximum = ax.get_xlim()[1]
    obstacle_x.extend(np.linspace(0, maximum, 150))
    obstacle_y.extend(np.linspace(0, maximum, 150))

    adjust_text(texts, x=obstacle_x, y=obstacle_y, target_x=birth_values, target_y=death_values,ax=ax, expand=(pd_label_spacing, pd_label_spacing),
                force_text=(0.5, 0.8), force_static=(0.8, 1.0),force_pull=(0.01, 0.01), ensure_inside_axes=True,arrowprops=dict(arrowstyle="-", color="0.5", lw=0.6))


def make_figure(points, filtration, features, scales):
    plt.rcParams.update({
        "font.size": fontsize,
        "mathtext.fontset": "cm",
        "axes.linewidth": 1.0,
        "svg.fonttype": "none"})

    nrows = int(np.ceil(len(scales) / ncols))
    figure_height = filtration_row_height * nrows + pd_height
    fig = plt.figure(figsize=(figure_width, figure_height))
    height_ratios = [filtration_row_height] * nrows + [pd_height]
    gs = GridSpec(nrows + 1, ncols, figure=fig, height_ratios=height_ratios, hspace=vertical_spacing, wspace=horizontal_spacing)

    padding = np.sqrt(scales.max()) * filtration_padding

    xmin = points[:, 0].min() - padding
    xmax = points[:, 0].max() + padding
    ymin = points[:, 1].min() - padding
    ymax = points[:, 1].max() + padding

    for i, alpha in enumerate(scales):
        row, col = divmod(i, ncols)
        ax = fig.add_subplot(gs[row, col])
        draw_filtration(ax, points, filtration, features, alpha)

        ax.set_xlim(xmin, xmax)
        ax.set_ylim(ymin, ymax)
        ax.set_xlabel(rf"$\alpha_{i + 1} = {alpha:.3f}$",fontsize=fontsize, labelpad=filtration_label_padding)

    ax_pd = fig.add_subplot(gs[-1, :])
    texts, birth_values, death_values = draw_persistence_diagram(ax_pd, features)
    fig.subplots_adjust(left=0.06, right=0.96, bottom=0.07, top=0.97)
    fig.canvas.draw()
    adjust_pd_labels(ax_pd, texts, birth_values, death_values)

    if save_figure:
        os.makedirs(output_dir, exist_ok=True)

        png_path = os.path.abspath(os.path.join(output_dir, f"{output_name}.png"))
        svg_path = os.path.abspath(os.path.join(output_dir, f"{output_name}.svg"))
        fig.savefig(png_path, dpi=dpi, bbox_inches="tight", pad_inches=0.1)
        fig.savefig(svg_path, bbox_inches="tight", pad_inches=0.1)
        print("\nFigures saved successfully:")
        print(png_path)
        print(svg_path)

    plt.show()


def main():
    rng, used_seed = make_rng(random_seed)
    points = generate_point_cloud(rng)
    simplex_tree, filtration = calculate_alpha_complex(points)
    features = extract_ring_features(filtration)
    scales = select_filtration_scales(features)

    print("\nRandom seed used")
    print("-" * 60)
    print(used_seed)

    print("\nSelected ring features")
    print("-" * 60)

    for feature in features:
        print(f"C{feature['id']} | Birth = {feature['birth']:.5f} | Death = {feature['death']:.5f} | Persistence = {feature['persistence']:.5f}")

    print("\nSelected filtration scales")
    print("-" * 60)

    for i, alpha in enumerate(scales):
        print(f"Alpha {i + 1}: {alpha:.5f}")

    make_figure(points, filtration, features, scales)

if __name__ == "__main__":
    main()
