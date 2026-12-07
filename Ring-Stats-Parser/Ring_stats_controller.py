import os
import re
import io
import h5py
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import hdbscan
from sklearn.preprocessing import StandardScaler
from scipy.ndimage import gaussian_filter, gaussian_gradient_magnitude, binary_erosion, distance_transform_edt
from skimage.segmentation import watershed
from sklearn.metrics import silhouette_score
from matplotlib.colors import LogNorm
from matplotlib.path import Path
from matplotlib.patches import Polygon
from FSDP import analyze_fsdp_from_h5
import homcloud.interface as hc
from Existing_Ring_Molecule_Viewer import prepare_existing_ring_viewers
from Individual_Ring_Viewer import visualize_individual_rings

COLUMNS = ["atom_count", "ring_size", "flatness", "roundness", "pair_type", "birth_scale", "death_scale"]

AVERAGE_PARAM_LABELS = {
    "atom_count": r"$\langle m \rangle$",
    "ring_size": r"$\langle \delta \rangle$",
    "flatness": r"$\langle F \rangle$",
    "roundness": r"$\langle R \rangle$",
    "birth_scale": r"$\langle b_k \rangle$",
    "death_scale": r"$\langle d_k \rangle$"
}

PARAM_LABELS = {
    "atom_count": r" $m$",
    "ring_size": r"Ring Size ($\AA$)",
    "flatness": r"Degree of Ring Flatness",
    "roundness": r"Ring Roundness",
    "birth_scale": r"Birth Scale ($\AA ^2$)",
    "death_scale": r"Death Scale ($\AA ^2$)"
}

TARGET_FILE = "Persistent_island_ring_stats.txt"

POLYGON_VERTICES = np.array([[0.5, 1.2], [0.6, 1.25], [0.7, 1.35], [0.75, 1.6], [0.75, 2.9], [0.5, 3.6], [0.25, 3.3], [0.25, 1.2]])

def folder_to_hdf5(input_folder, output_file):
    input_folder = os.path.abspath(input_folder)
    output_file = os.path.abspath(output_file)

    chunk_size = 1024 * 1024  # 1 MB
    with h5py.File(output_file, "w") as h5:
        for root, dirs, files in os.walk(input_folder):
            relative_path = os.path.relpath(root, input_folder) #baseline folder from main folder

            if relative_path == ".":
                group = h5
            else:
                group = h5.require_group(relative_path.replace(os.sep, "/"))

            for filename in files:
                file_path = os.path.join(root, filename)

                if os.path.abspath(file_path) == output_file:
                    continue

                if not os.path.isfile(file_path):
                    continue

                file_size = os.path.getsize(file_path)

                print(f"Adding: {file_path}")

                dataset = group.create_dataset(filename,shape=(file_size,),dtype=np.uint8,chunks=True if file_size > 0 else None,
                    compression="gzip" if file_size > 0 else None)

                with open(file_path, "rb") as f:
                    offset = 0
                    while True:
                        data = f.read(chunk_size)

                        if not data:
                            break

                        data_array = np.frombuffer(data, dtype=np.uint8)
                        dataset[offset:offset + len(data_array)] = data_array
                        offset += len(data_array)

                dataset.attrs["original_path"] = os.path.relpath(file_path, input_folder)
                dataset.attrs["original_size"] = file_size

    print(f"\nHDF5 file created: {output_file}")

def get_pressure(folder_name):
    match = re.search(r"(-?\d+(?:[d.]\d+)?)\s*kbar", folder_name.lower())
    if match is None:
        return None
    return float(match.group(1).replace("d", "."))

def read_ring_stats(h5, dataset_path):
    raw_data = h5[dataset_path][:].tobytes()
    df = pd.read_csv(io.BytesIO(raw_data), sep=",", comment="#", header=None, names=COLUMNS)

    # First column contains the number of atoms per ring
    df["atom_count"] = pd.to_numeric(df.iloc[:, 0], errors="coerce")

    # Exclude all 3-membered rings (toggle on or off when needed)
    #df = df[df["atom_count"].notna() & (df["atom_count"] != 3)].copy()

    return df

def average_param_vs_P(h5_path, output_folder, param):
    if param not in AVERAGE_PARAM_LABELS:
        raise ValueError(f"Parameter must be one of: {list(AVERAGE_PARAM_LABELS)}")

    os.makedirs(output_folder, exist_ok=True)
    results = []

    with h5py.File(h5_path, "r") as h5:
        for folder_name in h5.keys():
            pressure = get_pressure(folder_name)
            if pressure is None or not isinstance(h5[folder_name], h5py.Group):
                continue

            group = h5[folder_name]

            if np.isclose(pressure, 22.5):
                subfolders = sorted(name for name in group.keys() if name.lower().startswith(("p1", "p2", "p3")) and isinstance(group[name], h5py.Group))
                dataset_paths = [f"{folder_name}/{sub}/{TARGET_FILE}" for sub in subfolders]
            else:
                dataset_paths = [f"{folder_name}/{TARGET_FILE}"]

            for dataset_path in dataset_paths:
                if dataset_path not in h5:
                    print(f"Missing: {dataset_path}")
                    continue

                df = read_ring_stats(h5, dataset_path)
                values = pd.to_numeric(df[param], errors="coerce").dropna()

                if values.empty:
                    print(f"No valid data: {dataset_path}")
                    continue

                results.append({
                    "Pressure (kbar)": pressure,
                    "Source": dataset_path,
                    "Mean": values.mean(),
                    "Std": values.std(),
                    "N_rings": len(values)
                })

                print(f"P = {pressure:g} kbar | {param} = {values.mean():.6f} | N = {len(values)}")

    results_df = pd.DataFrame(results).sort_values("Pressure (kbar)").reset_index(drop=True)

    txt_path = os.path.join(output_folder, f"average_{param}_vs_pressure.txt")
    fig_path = os.path.join(output_folder, f"average_{param}_vs_pressure.png")

    results_df.to_csv(txt_path, sep="\t", index=False, float_format="%.8f")

    sns.set_theme(style="ticks", context="talk")
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.scatterplot(data=results_df, x="Pressure (kbar)", y="Mean", s=110, ax=ax)
    ax.set_xlabel("Pressure (kbar)", fontsize=16)
    ax.set_ylabel(AVERAGE_PARAM_LABELS[param], fontsize=16)
    ax.tick_params(axis="both", labelsize=13)

    sns.despine()
    plt.tight_layout()
    plt.savefig(fig_path, dpi=300, bbox_inches="tight")
    plt.show()
    plt.close(fig)

    print(f"\nSaved results: {txt_path}")
    print(f"Saved figure: {fig_path}")

    return results_df

def automatic_clustering(df, min_cluster_size=100, min_samples=20, min_silhouette=0.15, min_contrast=1.25):

    births = df["birth_scale"].to_numpy()
    lifetimes = df["lifetime"].to_numpy()

    X = np.column_stack((births, lifetimes))
    X_scaled = StandardScaler().fit_transform(X)

    model = hdbscan.HDBSCAN(min_cluster_size=min_cluster_size, min_samples=min_samples)
    labels = model.fit_predict(X_scaled)

    clusters = sorted(set(labels) - {-1})
    silhouette = np.nan
    contrast = np.nan
    target_cluster = None

    if len(clusters) >= 2: #largest silhouette test
        rng = np.random.default_rng(42)
        assigned = np.where(labels >= 0)[0]
        sample = rng.choice(assigned, size=min(2500, len(assigned)), replace=False)

        if len(np.unique(labels[sample])) >= 2:
            silhouette = silhouette_score(X_scaled[sample], labels[sample])

        target_cluster = max(clusters,key=lambda c: np.median(lifetimes[labels == c]))

        target_lifetimes = lifetimes[labels == target_cluster]
        other_lifetimes = lifetimes[labels != target_cluster]

        if len(other_lifetimes) > 0:
            contrast = np.median(target_lifetimes) / max(np.median(other_lifetimes), 1e-12)

    # Require distinct populations, separation and persistence contrast
    accepted = (len(clusters) >= 2 and np.isfinite(silhouette) and silhouette >= min_silhouette and np.isfinite(contrast) and contrast >= min_contrast)

    diagnostics = {
        "method": "HDBSCAN",
        "accepted": accepted,
        "n_clusters": len(clusters),
        "silhouette": silhouette,
        "persistence_contrast": contrast,
        "target_cluster": target_cluster,
        "noise_fraction": np.mean(labels == -1)}

    return labels, diagnostics


def guided_watershed(df, vertices, bins=350, sigma=2.0, transition_width=0.25, erosion=2):

    vertices = np.asarray(vertices, dtype=float)

    births = df["birth_scale"].to_numpy()
    deaths = df["death_scale"].to_numpy()

    axis_min = min(0.0, births.min(), deaths.min(), vertices.min())
    axis_max = max(births.max(), deaths.max(), vertices.max()) * 1.02

    edges = np.linspace(axis_min, axis_max, bins + 1)
    centers = (edges[:-1] + edges[1:]) / 2
    step = edges[1] - edges[0]

    H, _, _ = np.histogram2d(births, deaths, bins=(edges, edges))
    density = gaussian_filter(np.log1p(H), sigma=sigma)
    gradient = gaussian_gradient_magnitude(density, sigma=1.0)

    B, D = np.meshgrid(centers, centers, indexing="ij")
    grid_points = np.column_stack((B.ravel(), D.ravel()))

    closed_vertices = np.vstack((vertices, vertices[0]))
    polygon = Path(closed_vertices, closed=True)
    polygon_mask = polygon.contains_points(grid_points).reshape(B.shape)

    high_seed = binary_erosion(polygon_mask, iterations=erosion)
    distance_outside = distance_transform_edt(~polygon_mask, sampling=(step, step))
    background_seed = distance_outside >= transition_width

    if not high_seed.any() or not background_seed.any():
        raise ValueError("Invalid watershed seeds. Adjust bins, erosion or transition_width.")

    markers = np.zeros_like(H, dtype=np.int32)
    markers[high_seed] = 1
    markers[background_seed] = 2

    regions = watershed(gradient, markers=markers)

    ix = np.clip(np.searchsorted(edges, births, side="right") - 1, 0, bins - 1)
    iy = np.clip(np.searchsorted(edges, deaths, side="right") - 1, 0, bins - 1)

    # Convert watershed labels to conventional zero-based cluster labels
    labels = regions[ix, iy] - 1

    diagnostics = {
        "method": "Polygon-guided watershed",
        "accepted": False,
        "n_clusters": len(set(labels) - {-1}),
        "silhouette": np.nan,
        "persistence_contrast": np.nan,
        "target_cluster": 0,
        "noise_fraction": np.mean(labels == -1)}

    return labels, diagnostics


def hybrid_cluster_PD(h5_path, folder, output_folder, mode="auto", vertices=None,
                      min_cluster_size=100, min_samples=20, min_silhouette=0.15,
                      min_contrast=1.25, bins=350, sigma=2.0,
                      transition_width=0.25, erosion=2):

    if mode not in ("auto", "hdbscan", "polygon"):
        raise ValueError("mode must be 'auto', 'hdbscan', or 'polygon'.")

    os.makedirs(output_folder, exist_ok=True)

    dataset_path = f"{folder.strip('/')}/{TARGET_FILE}"
    file_label = folder.strip("/").replace("/", "_").replace(" ", "_")

    with h5py.File(h5_path, "r") as h5:
        df = read_ring_stats(h5, dataset_path)


    df["lifetime"] = df["death_scale"] - df["birth_scale"]

    automatic_diagnostics = None

    if mode in ("auto", "hdbscan"):
        labels, diagnostics = automatic_clustering(df, min_cluster_size=min_cluster_size, min_samples=min_samples,
            min_silhouette=min_silhouette, min_contrast=min_contrast)
        automatic_diagnostics = diagnostics.copy()

        if mode == "auto" and not diagnostics["accepted"] and vertices is not None:
            print("Automatic separation inadequate. Applying polygon-guided watershed.")
            labels, diagnostics = guided_watershed(df, vertices, bins=bins, sigma=sigma,transition_width=transition_width, erosion=erosion)
        elif mode == "auto" and not diagnostics["accepted"]:
            print("Automatic separation inconclusive. No polygon supplied; retaining HDBSCAN labels.")

    else:
        labels, diagnostics = guided_watershed(df, vertices, bins=bins, sigma=sigma,transition_width=transition_width, erosion=erosion)

    df["cluster"] = labels
    method = diagnostics["method"]

    births = df["birth_scale"].to_numpy()
    deaths = df["death_scale"].to_numpy()
    lower = min(0.0, births.min(), deaths.min())
    upper = max(births.max(), deaths.max()) * 1.02

    sns.set_theme(style="ticks", context="talk")

    fig, ax = plt.subplots(figsize=(9, 8))

    H, xedges, yedges = np.histogram2d(births, deaths, bins=bins, range=[[lower, upper], [lower, upper]])

    masked_counts = np.ma.masked_less_equal(H.T, 0)
    mesh = ax.pcolormesh(xedges, yedges, masked_counts, cmap="plasma",norm=LogNorm(vmin=1, vmax=max(1, H.max())), shading="auto")

    ax.plot([lower, upper], [lower, upper], "k-", lw=1)
    ax.set(xlim=(lower, upper), ylim=(lower, upper), xlabel="Birth", ylabel="Death")
    ax.set_aspect("equal", adjustable="box")
    ax.set_title(f"Persistence Diagram: {folder}")
    fig.colorbar(mesh, ax=ax, label="Multiplicity")

    plt.tight_layout()
    original_path = os.path.join(output_folder, f"{file_label}_original_PD.png")
    fig.savefig(original_path, dpi=300, bbox_inches="tight")
    plt.show()
    plt.close(fig)

    # Clustered diagram
    fig, ax = plt.subplots(figsize=(9, 8))
    cluster_ids = sorted(set(labels) - {-1})
    colors = sns.color_palette("tab10", n_colors=max(len(cluster_ids), 1))

    noise = df[df["cluster"] == -1]
    if not noise.empty:
        ax.scatter(noise["birth_scale"], noise["death_scale"],s=3, c="lightgrey", alpha=0.3, linewidths=0,
                   rasterized=True, label="Unassigned")

    for i, cluster_id in enumerate(cluster_ids):
        subset = df[df["cluster"] == cluster_id]
        cluster_label = f"Cluster {cluster_id}"

        if cluster_id == diagnostics["target_cluster"]:
            cluster_label += " (target)"

        ax.scatter(subset["birth_scale"], subset["death_scale"],s=4, color=colors[i], alpha=0.55, linewidths=0,
                   rasterized=True, label=cluster_label)

    if method == "Polygon-guided watershed":
        ax.add_patch(Polygon(vertices, closed=True, fill=False, edgecolor="black",linestyle="--", linewidth=1.3, label="Reference polygon"))

    ax.plot([lower, upper], [lower, upper], "k-", lw=1)
    ax.set(xlim=(lower, upper), ylim=(lower, upper), xlabel="Birth", ylabel="Death")
    ax.set_aspect("equal", adjustable="box")
    ax.set_title(f"{method}: {folder}")
    ax.legend(fontsize=9, markerscale=2)

    plt.tight_layout()
    cluster_path = os.path.join(output_folder, f"{file_label}_clustered_PD.png")
    fig.savefig(cluster_path, dpi=300, bbox_inches="tight")
    plt.show()
    plt.close(fig)

    # Save assignments and statistics
    assignment_path = os.path.join(output_folder, f"{file_label}_cluster_assignments.csv")
    summary_path = os.path.join(output_folder, f"{file_label}_cluster_summary.txt")
    diagnostics_path = os.path.join(output_folder, f"{file_label}_clustering_diagnostics.txt")

    df.to_csv(assignment_path, index=False)

    summary = df.groupby("cluster").agg(
        N_rings=("atom_count", "size"),
        mean_birth=("birth_scale", "mean"),
        mean_death=("death_scale", "mean"),
        mean_lifetime=("lifetime", "mean"),
        median_lifetime=("lifetime", "median"),
        mean_atom_count=("atom_count", "mean")
    ).reset_index()

    summary["fraction"] = summary["N_rings"] / len(df)
    summary.to_csv(summary_path, sep="\t", index=False, float_format="%.8f")

    with open(diagnostics_path, "w") as f:
        f.write(f"Dataset: {dataset_path}\n")
        f.write(f"Selected method: {method}\n")
        f.write(f"Total rings: {len(df)}\n")

        if automatic_diagnostics is not None:
            f.write("\nAutomatic clustering diagnostics:\n")
            for key, value in automatic_diagnostics.items():
                f.write(f"{key}: {value}\n")

        f.write("\nFinal clustering diagnostics:\n")
        for key, value in diagnostics.items():
            f.write(f"{key}: {value}\n")

    print(f"\nSelected method: {method}")
    print(f"Total rings: {len(df)}")
    print(summary.to_string(index=False))
    print(f"\nSaved original PD: {original_path}")
    print(f"Saved clustered PD: {cluster_path}")
    print(f"Saved assignments: {assignment_path}")
    print(f"Saved summary: {summary_path}")
    print(f"Saved diagnostics: {diagnostics_path}")

    return df, summary, diagnostics


def analyze_isolated_cluster(df, diagnostics, folder, output_folder):
    # Identify the isolated cluster
    method = diagnostics["method"]

    target_cluster = diagnostics["target_cluster"]
    isolated = df[df["cluster"] == target_cluster].copy()

    # Create output folder
    folder_name = folder.strip("/").replace("/", "_").replace(" ", "_")
    results_folder = os.path.join(output_folder, folder_name, "Isolated_Cluster")
    os.makedirs(results_folder, exist_ok=True)

    # Convert required columns to numeric
    params = ["atom_count", "ring_size", "flatness", "roundness"]

    for param in params:
        isolated[param] = pd.to_numeric(isolated[param], errors="coerce")
        isolated.loc[~np.isfinite(isolated[param]), param] = np.nan

    isolated = isolated.dropna(subset=["atom_count"])
    isolated = isolated[np.isclose(isolated["atom_count"], np.round(isolated["atom_count"]))].copy()
    isolated["atom_count"] = isolated["atom_count"].astype(int)

    sns.set_theme(style="ticks", context="talk")

    for param in params:
        values = isolated[param].dropna().to_numpy()

        if len(values) == 0:
            print(f"No valid data for {param}. Skipping histogram.")
            continue

        if param == "atom_count":
            bin_edges = np.arange(2, 32, 1)
        else:
            bin_edges = np.histogram_bin_edges(values, bins="auto")

            if len(bin_edges) < 2 or bin_edges[0] == bin_edges[-1]:
                center = values[0]
                width = max(abs(center) * 0.01, 0.01)
                bin_edges = np.array([center - width, center + width])

        counts, edges = np.histogram(values, bins=bin_edges)

        histogram_df = pd.DataFrame({
            "Bin_left": edges[:-1],
            "Bin_right": edges[1:],
            "Number_of_rings": counts})

        txt_path = os.path.join(results_folder, f"{param}_histogram.txt")
        histogram_df.to_csv(txt_path, sep="\t", index=False, float_format="%.8f")

        fig, ax = plt.subplots(figsize=(10, 6))
        sns.histplot(x=values, bins=bin_edges, color="steelblue", edgecolor="black", ax=ax)

        if param == "atom_count":
            ax.set_xlim(2, 31)
            ax.set_xticks(np.arange(2, 31, 2))

        ax.set_xlabel(PARAM_LABELS[param], fontsize=16)
        ax.set_ylabel("Counts", fontsize=16)
        ax.tick_params(axis="both", labelsize=13)

        sns.despine()
        plt.tight_layout()

        fig_path = os.path.join(results_folder, f"{param}_histogram.png")
        fig.savefig(fig_path, dpi=300, bbox_inches="tight")
        plt.show()
        plt.close(fig)


    properties = ["ring_size", "flatness", "roundness"]
    grouped = isolated.groupby("atom_count")
    atom_counts = sorted(isolated["atom_count"].unique())
    averages_df = pd.DataFrame({"atom_count": atom_counts})
    averages_df["N_rings"] = averages_df["atom_count"].map(grouped.size())

    for param in properties:
        stats = grouped[param].agg(["mean", "std", "count"])

        stats["sem"] = stats["std"] / np.sqrt(stats["count"])

        averages_df[f"{param}_mean"] = averages_df["atom_count"].map(stats["mean"])
        averages_df[f"{param}_sem"] = averages_df["atom_count"].map(stats["sem"])
        averages_df[f"{param}_N"] = averages_df["atom_count"].map(stats["count"])

        fig, ax = plt.subplots(figsize=(10, 6))

        x = averages_df["atom_count"].to_numpy()
        y = averages_df[f"{param}_mean"].to_numpy(dtype=float)
        yerr = averages_df[f"{param}_sem"].to_numpy(dtype=float)

        sns.lineplot(x=x, y=y, color="steelblue", linewidth=1.5, estimator=None, sort=True, ax=ax)

        ax.errorbar(x, y, yerr=yerr, fmt="o", markersize=6, capsize=3,elinewidth=1.2, color="steelblue", ecolor="black", zorder=3)

        ax.set_xlabel(PARAM_LABELS["atom_count"], fontsize=16)
        ax.set_ylabel(AVERAGE_PARAM_LABELS[param], fontsize=16)
        ax.tick_params(axis="both", labelsize=13)

        if x.min() >= 2 and x.max() <= 30:
            ax.set_xlim(2, 31)
            ax.set_xticks(np.arange(2, 31, 2))

        sns.despine()
        plt.tight_layout()

        fig_path = os.path.join(results_folder, f"average_{param}_vs_atom_count.png")
        fig.savefig(fig_path, dpi=300, bbox_inches="tight")
        plt.show()
        plt.close(fig)

    avg_path = os.path.join(results_folder, "average_params_vs_atom_count.txt")
    averages_df.to_csv(avg_path, sep="\t", index=False, float_format="%.8f", na_rep="NaN")

    summary_rows = []

    for param in params:
        values = isolated[param].dropna()

        summary_rows.append({
            "Parameter": param,
            "Mean": values.mean(),
            "Median": values.median(),
            "Std": values.std(ddof=1),
            "SEM": values.sem(),
            "N": len(values)})

    summary_df = pd.DataFrame(summary_rows)

    summary_path = os.path.join(results_folder, "isolated_cluster_summary.txt")
    summary_df.to_csv(summary_path, sep="\t", index=False, float_format="%.8f", na_rep="NaN")

    print(f"\nFolder: {folder}")
    print(f"Clustering method: {method}")
    print(f"Isolated cluster: {target_cluster}")
    print(f"Total rings: {len(isolated)}")
    print("\nOverall cluster statistics:")
    print(summary_df.to_string(index=False))
    print(f"\nAll results saved to: {results_folder}")

    return isolated, averages_df, summary_df

if __name__ == "__main__":

    #input_folder = r"E:\PhD project\Amorphous ice calculations\1h to HDA to VHDA final ring stats\VHDA ice ring stats\ring stats for 0kbar to 35kbar compression"
    h5_file = r"E:\PhD project\Amorphous ice calculations\1h to HDA to VHDA final ring stats\VHDA ice ring stats\0-35kbar_compression_ring_stats.h5"
    output_folder = r"E:\PhD project\Amorphous ice calculations\1h to HDA to VHDA final ring stats\VHDA ice ring stats"
    #folder_to_hdf5(input_folder, output_file)

    ####### AVERAGE PARAM VS PRESSURE
    param = "roundness"
    results = average_param_vs_P(h5_file, output_folder, param)

    ###### Persistence diagram clustering
    folder = r"22d5kbar/p3_4895000fs"
    cluster_results, cluster_summary, diagnostics = hybrid_cluster_PD(
        h5_file, folder, output_folder,
        mode="polygon",
        vertices=POLYGON_VERTICES,
        min_cluster_size=500,
        min_samples=10,
        min_silhouette=0.15,
        min_contrast=1.25,
        bins=350,
        sigma=2.0,
        transition_width=0.025
    )

    ###### Analyze characteristic region
    #isolated_cluster, averages, statistics = analyze_isolated_cluster(cluster_results, diagnostics, folder, output_folder)

    fsdp_curves, fsdp_peaks, fsdp_report = analyze_fsdp_from_h5(
        h5_path=h5_file,
        folder=folder,
        output_folder=output_folder,
        sigma=0.05,
        n_q=500,
        include_three_membered=False,
        shape_binning="equal_width",
        export_xyz_from_h5=True,  # toggle on to do calculation
        show=True
    )
    
    ring_results = prepare_existing_ring_viewers(
    h5_path=h5_file,
    folder=folder,
    output_folder=output_folder,
    selected_ring_files=["ring_0026797.xyz"], #make list of any rings you want to visualize
    oh_cutoff=1.15,
    match_tolerance=1e-3,
    generate_html=True,
    open_browser=True,
    ring_color="green",
    ring_radius=0.2,
    atom_opacity=0.35,
    atom_scale=0.3,
    show_axes=True,
    axis_length=5.0,
    axis_radius=0.12,
    viewer_width=1000,
    viewer_height=750
)



