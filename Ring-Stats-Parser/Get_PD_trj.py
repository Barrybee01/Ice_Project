#This is a script that looks at tracking the temporal change of a series of PDs
#many methods are provided, there are controls to turn on/off what you want

import os
import re
import io
import numpy as np
import pandas as pd
import h5py
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, TwoSlopeNorm, ListedColormap, BoundaryNorm, LogNorm
from matplotlib.cm import ScalarMappable
from matplotlib.collections import LineCollection
from matplotlib.path import Path as MplPath
from matplotlib.patches import Polygon as MplPolygon
from scipy.ndimage import gaussian_filter, convolve
from scipy.stats import norm
from matplotlib.patches import Ellipse

FILE_NAME = "Persistent_island_ring_stats.txt"
COLUMNS = ["atom_count", "ring_size", "flatness", "roundness", "pair_type", "birth_scale", "death_scale"]

# HDF5 internal paths, ordered by physical time, this is entirely dependent on your trajectories and sampled time steps
FOLDERS = [
    "22d5kbar/2270900fs",
    "22d5kbar/2537400fs",
    "22d5kbar/2860000fs",
    "22d5kbar/p1_2895000fs",
    "22d5kbar/3194900fs",
    "22d5kbar/3594900fs",
    "22d5kbar/p2_3895000fs",
    "22d5kbar/4194800fs",
    "22d5kbar/4394800fs",
    "22d5kbar/4594800fs",
    "22d5kbar/p3_4895000fs",]

H5_PATH = r"E:\PhD project\Amorphous ice calculations\1h to HDA to VHDA final ring stats\VHDA ice ring stats\0-35kbar_compression_ring_stats.h5"
OUTPUT_FOLDER = r"E:\PhD project\Amorphous ice calculations\1h to HDA to VHDA final ring stats\VHDA ice ring stats\0-35kbar_compression_ring_stats"
ABSOLUTE_START_FS = 1895000
TIMES_NS = np.array([
    (float(re.search(r"(\d+(?:\.\d+)?)fs$", folder).group(1)) - ABSOLUTE_START_FS) / 1e6
    for folder in FOLDERS
])
N_ATOMS = 18432             # Total structure atoms
BIRTH_RANGE = None          
DEATH_RANGE = None          
N_BINS = 240
SMOOTH_SIGMA_BINS = 0.8
FDR_Q = 0.05
MIN_TOTAL_COUNTS = 5
OPACITY_PERCENTILE = 99
CMAP_NAME = "cmasher:redshift"  # e.g. "cmasher:ember", "viridis", "crameri:lapaz"
SHOW_FIGURES = True

CENTROID_POLYGON = None

CENTROID_CMAP_NAME = "crameri:batlow"
CENTROID_SHOW_ELLIPSES = True
CENTROID_BACKGROUND = True

RUN_TEMPORAL = True
RUN_PAIRWISE = True
RUN_CENTROID = True
RUN_RIDGE = True
RUN_REFERENCE_PDS = True   # Save first and last PDs
REFERENCE_PD_RANGE = (0.0, 5.0)
REFERENCE_PD_BINS = 250
REFERENCE_PD_CMAP = "plasma"


RIDGE_POLYGON = [
    (0.25, 3.90), (0.75, 3.90), (0.72, 2.40),
    (0.92, 1.90), (1.35, 1.65), (1.65, 1.75),
    (1.40, 1.20), (0.85, 0.92), (0.30, 1.35)]

RIDGE_CMAP_NAME = "crameri:batlow"
RIDGE_DEATH_SLICES = 55
RIDGE_MIN_SLICE_FRACTION = 0.012  # fraction of max slice mass within each state
RIDGE_MAX_JUMP = 0.28             # max birth change across adjacent valid slices 
RIDGE_REFERENCE = "mean"          # "mean", "first" or "last"
RIDGE_CORRIDOR_HALF_WIDTH = 0.10  # birth-scale width about fixed reference ridge 
RIDGE_SHOW_BACKGROUND = True
RIDGE_DEATH_RANGE = (1.65, 3.85)  # Exclude near-diagonal population from ridge fitting
RIDGE_TEMPORAL_TRACKS = 8       # Number of fixed-death slices to track across time

# Discrete structural-state convention. 
# T1 is the first supplied PD; T11 is the last for the default folder list. This changes depending on sampled steps
STATE_CMAP_START = 0.08
STATE_CMAP_END = 0.92
RUN_SINGLE_RIDGE_TRAJECTORY = True
SINGLE_RIDGE_USE_QUIVER = True
SINGLE_RIDGE_BIRTH_RANGE = (0.0, 1.5)
SINGLE_RIDGE_DEATH_RANGE = (0.0, 4.5)
SINGLE_RIDGE_ARROW_SEGMENT = "largest"  # "largest": clearest actual segment; "last": final motion
SINGLE_RIDGE_BACKGROUND_ALPHA = 0.38


def parse_time_ns(folder):
    match = re.search(r"(\d+(?:\.\d+)?)fs$", folder.rstrip("/\\").replace("\\", "/").split("/")[-1], re.I)
    if not match:
        raise ValueError(f"Folder has no terminal time in fs: {folder!r}. Supply TIMES_NS.")
    return float(match.group(1)) / 1e6

def read_pd(h5, folder, include_three_membered=False):
    path = f"{folder.strip('/').replace(chr(92), '/')}/{FILE_NAME}"
    if path not in h5 or not isinstance(h5[path], h5py.Dataset):
        raise KeyError(f"Missing HDF5 dataset: {path}")
    df = pd.read_csv(io.BytesIO(h5[path][:].tobytes()), sep=",", header=None, names=COLUMNS, comment="#")
    for col in ("atom_count", "birth_scale", "death_scale"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=["atom_count", "birth_scale", "death_scale"])
    df = df[df["death_scale"] > df["birth_scale"]]
    if not include_three_membered:
        df = df[df["atom_count"] != 3]
    if df.empty:
        raise ValueError(f"No valid persistence pairs after filtering: {path}")
    return df[["birth_scale", "death_scale"]].to_numpy(float)

def gaussian_kernel_2d(sigma, truncate=4.0):
    if sigma <= 0:
        return np.ones((1, 1), float)
    radius = int(truncate * sigma + 0.5)
    impulse = np.zeros((2 * radius + 1, 2 * radius + 1), float)
    impulse[radius, radius] = 1
    return gaussian_filter(impulse, sigma=sigma, mode="constant", truncate=truncate)

def bh_fdr(pvalues, q=0.05):
    flat = np.asarray(pvalues).ravel()
    ranked_indices = np.argsort(flat)
    thresholds = q * np.arange(1, flat.size + 1) / flat.size
    passes = np.flatnonzero(flat[ranked_indices] <= thresholds)
    out = np.zeros(flat.size, dtype=bool)
    if passes.size:
        out[ranked_indices[:passes[-1] + 1]] = True
    return out.reshape(pvalues.shape)

def get_colormap(name):
    """Accept 'crameri:batlow', 'cmasher:ember', or Matplotlib's 'viridis'.""" #I found this site with a lot of cool cmaps https://cmap-docs.readthedocs.io/en/latest/catalog/#all-colormaps
    if ":" in name:
        from cmap import Colormap
        return Colormap(name).to_mpl()
    return plt.get_cmap(name)


def save_state_time_mapping(folders, times_ns, output_folder):
    os.makedirs(output_folder, exist_ok=True)
    table = pd.DataFrame({
        "state": np.arange(1, len(folders) + 1),
        "folder": folders,
        "relative_time_ns": times_ns,
        "absolute_time_fs": np.asarray(times_ns) * 1e6 + ABSOLUTE_START_FS})
    filename = os.path.join(output_folder, "PD_state_time_mapping.txt")
    table.to_csv(filename, sep="\t", index=False, float_format="%.10g")
    return table


def state_label(index):
    return rf"$\mathcal{{T}}_{{{int(index)}}}$"

def transition_label(index):
    i = int(index)
    return rf"$\mathcal{{T}}_{{{i}}}\rightarrow\mathcal{{T}}_{{{i+1}}}$"


def discrete_palette(cmap_name, n, start=STATE_CMAP_START, stop=STATE_CMAP_END):
    base = get_colormap(cmap_name)
    locations = np.linspace(start, stop, n) if n > 1 else np.array([0.5])
    colors = np.asarray(base(locations))
    cmap = ListedColormap(colors)
    color_norm = BoundaryNorm(np.arange(0.5, n + 1.5, 1), n)
    return cmap, color_norm, colors


def add_discrete_colorbar(fig, ax, cmap, color_norm, n, transitions=False,fraction=0.046, pad=0.04):
    bar = fig.colorbar(ScalarMappable(norm=color_norm, cmap=cmap), ax=ax,ticks=np.arange(1, n + 1), fraction=fraction, pad=pad)
    labels = [transition_label(i) if transitions else state_label(i) for i in range(1, n + 1)]
    bar.ax.set_yticklabels(labels)
    bar.set_label("Transition" if transitions else "Structural state")
    return bar

def characteristic_map(rate, significant, midpoint_times):
    eligible = np.where(significant, np.abs(rate), 0.0)
    peak_index = np.argmax(eligible, axis=0)
    strength = np.take_along_axis(eligible, peak_index[None, :, :], axis=0)[0]
    signed_rate = np.take_along_axis(rate, peak_index[None, :, :], axis=0)[0]
    characteristic_time = midpoint_times[peak_index].astype(float)
    characteristic_time[strength == 0] = np.nan
    signed_rate = np.where(strength > 0, signed_rate, 0.0)
    return characteristic_time, strength, signed_rate

def weighted_time_map(rate, mask, midpoint_times):
    weights = np.where(mask, np.abs(rate), 0.0)
    weight_sum = weights.sum(axis=0)
    out = np.full(weight_sum.shape, np.nan)
    np.divide(np.sum(weights * midpoint_times[:, None, None], axis=0), weight_sum,out=out, where=weight_sum > 0)
    return out

def safe_label(text):
    return text.strip("/").replace("\\", "_").replace("/", "_").replace(" ", "_")

def plot_single_temporal_map(time_map, strength, signed_rate, midpoint, edges, cmap_name,
                             opacity_percentile, output_path, show=True):
    # Difference histograms correspond to intervals T_i -> T_(i+1), not frames.
    n_transitions = len(midpoint)
    cmap, color_norm, _ = discrete_palette(cmap_name, n_transitions)
    scale = float(np.percentile(strength[strength > 0], opacity_percentile)) if np.any(strength > 0) else 1.0
    scale = max(scale, np.finfo(float).tiny)
    # Exact midpoint lookup.
    interval_index = np.searchsorted(np.asarray(midpoint, dtype=float),np.nan_to_num(time_map, nan=midpoint[0]))
    interval_index = np.clip(interval_index, 0, n_transitions - 1)
                               
    rgba = cmap(color_norm(interval_index + 1))
    rgba[..., 3] = np.where(strength > 0, np.clip(strength / scale, 0, 1), 0)
    # Histograms use (birth, death); imshow requires (vertical death, horizontal birth).
    fig, ax = plt.subplots(figsize=(9, 7.5))
    extent = (edges[0][0], edges[0][-1], edges[1][0], edges[1][-1])
    ax.imshow(np.transpose(rgba, (1, 0, 2)), origin="lower", extent=extent,
              interpolation="nearest", aspect="auto")
    diag_start = max(extent[0], extent[2])
    diag_end = min(extent[1], extent[3])
    if diag_end > diag_start:
        ax.plot([diag_start, diag_end], [diag_start, diag_end], linestyle="--", color="0.5", lw=1)
    ax.set_xlim(extent[0], extent[1])
    ax.set_ylim(extent[2], extent[3])
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel(r"Birth scale ($\AA^2$)", fontsize=15)
    ax.set_ylabel(r"Death scale ($\AA^2$)", fontsize=15)
    ax.tick_params(labelsize=12)
    add_discrete_colorbar(fig, ax, cmap, color_norm, n_transitions, transitions=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)
    return scale

def analyze_temporal_pd(h5_path, folders, output_folder, n_atoms, times_ns=None,birth_range=None, death_range=None, bins=240, sigma_bins=0.8,
                        fdr_q=0.05, min_total_counts=5, opacity_percentile=99,cmap_name="crameri:batlow", show=True):

    times = np.asarray(times_ns if times_ns is not None else [parse_time_ns(f) for f in folders], float)
    atoms = np.asarray([n_atoms] * len(folders) if np.isscalar(n_atoms) else n_atoms, float)

    with h5py.File(h5_path, "r") as h5:
        pairs = [read_pd(h5, folder) for folder in folders]
    b_lo = min(p[:, 0].min() for p in pairs) if birth_range is None else float(birth_range[0])
    b_hi = max(p[:, 0].max() for p in pairs) if birth_range is None else float(birth_range[1])
    d_lo = min(p[:, 1].min() for p in pairs) if death_range is None else float(death_range[0])
    d_hi = max(p[:, 1].max() for p in pairs) if death_range is None else float(death_range[1])
    if b_hi <= b_lo or d_hi <= d_lo:
        raise ValueError("Invalid birth/death limits.")
    if birth_range is None:
        b_hi = np.nextafter(b_hi, np.inf)
    if death_range is None:
        d_hi = np.nextafter(d_hi, np.inf)
    b_edges = np.linspace(b_lo, b_hi, bins + 1)
    d_edges = np.linspace(d_lo, d_hi, bins + 1)

    raw = np.array([np.histogram2d(p[:, 0], p[:, 1], bins=(b_edges, d_edges))[0] for p in pairs])
    missing = [int(len(p) - raw[i].sum()) for i, p in enumerate(pairs)]
    if any(missing):
        print("WARNING: Some pairs fall outside the specified grid:", missing)
    kernel = gaussian_kernel_2d(sigma_bins)
    smoothed = np.array([convolve(h, kernel, mode="constant") for h in raw])
    variances = np.array([convolve(h, kernel ** 2, mode="constant") for h in raw])
    population = smoothed / atoms[:, None, None]
    variance_population = variances / atoms[:, None, None] ** 2
    delta_t = np.diff(times)
    midpoint = (times[:-1] + times[1:]) / 2
    change = population[1:] - population[:-1]
    rate = change / delta_t[:, None, None]

    variance_change = variance_population[1:] + variance_population[:-1]
    z = np.divide(np.abs(change), np.sqrt(variance_change), out=np.zeros_like(change), where=variance_change > 0)
    pvals = 2 * norm.sf(z)
    significant = bh_fdr(pvals, q=fdr_q)
    significant &= (raw[1:] + raw[:-1]) >= min_total_counts

    time_map, strength, signed_rate = characteristic_map(rate, significant, midpoint)
    gain_time = weighted_time_map(rate, significant & (rate > 0), midpoint)
    loss_time = weighted_time_map(rate, significant & (rate < 0), midpoint)
    os.makedirs(output_folder, exist_ok=True)
    figure_path = os.path.join(output_folder, "temporal_PD_single_map.png")
    opacity_scale = plot_single_temporal_map(time_map, strength, signed_rate, midpoint,
        (b_edges, d_edges), cmap_name, opacity_percentile, figure_path, show=show)

    transition_df = pd.DataFrame({
        "start_folder": folders[:-1], "end_folder": folders[1:],
        "state_start": np.arange(1, len(times)), "state_end": np.arange(2, len(times) + 1),
        "time_start_ns": times[:-1],
        "time_end_ns": times[1:], "midpoint_ns": midpoint, "dt_ns": delta_t,
        "N_significant_bins": significant.sum(axis=(1, 2)),
        "sum_abs_rate_per_atom_ns": np.abs(rate).sum(axis=(1, 2)),
        "sum_significant_abs_rate_per_atom_ns": (np.abs(rate) * significant).sum(axis=(1, 2)),
        "net_rate_per_atom_ns": rate.sum(axis=(1, 2))})
    transition_df.to_csv(os.path.join(output_folder, "transition_summary.txt"), sep="\t", index=False, float_format="%.10g")

    fig, ax = plt.subplots(figsize=(9, 5.5))
    transition_indices = np.arange(1, len(midpoint) + 1)
    ax.plot(transition_indices, transition_df["sum_abs_rate_per_atom_ns"], "o-", label="All bins")
    ax.plot(transition_indices, transition_df["sum_significant_abs_rate_per_atom_ns"], "s-", label="Significant bins")
    ax.set_xticks(transition_indices)
    ax.set_xticklabels([transition_label(i) for i in transition_indices], rotation=45, ha="right")
    ax.set_xlabel("Structural transition")
    ax.set_ylabel(r"$\sum |\Delta P/\Delta t|$ (atom$^{-1}$ ns$^{-1}$)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(output_folder, "temporal_change_rate.png"), dpi=300, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)

    centers_b = (b_edges[:-1] + b_edges[1:]) / 2
    centers_d = (d_edges[:-1] + d_edges[1:]) / 2
    B, D = np.meshgrid(centers_b, centers_d, indexing="ij")
    bin_df = pd.DataFrame({
        "birth": B.ravel(), "death": D.ravel(), "characteristic_time_ns": time_map.ravel(),
        "strongest_transition": np.where(np.isfinite(time_map),
            np.searchsorted(midpoint, np.nan_to_num(time_map, nan=midpoint[0])) + 1, 0).ravel(),
        "peak_abs_rate": strength.ravel(), "signed_rate_at_peak": signed_rate.ravel(),
        "direction_at_peak": np.sign(signed_rate).astype(int).ravel(),
        "opacity": np.clip(strength.ravel() / opacity_scale, 0, 1),
        "gain_weighted_time_ns": gain_time.ravel(), "loss_weighted_time_ns": loss_time.ravel()
    })
    bin_df.to_csv(os.path.join(output_folder, "temporal_PD_bins.txt"), sep="\t", index=False,
                  float_format="%.10g", na_rep="NaN")
    np.savez_compressed(os.path.join(output_folder, "temporal_PD_arrays.npz"),
        folders=np.array(folders), state_numbers=np.arange(1, len(times) + 1),
        times_ns=times, atom_counts=atoms,
        birth_edges=b_edges, death_edges=d_edges, raw_counts=raw,
        smoothed_per_atom=population, differences_per_atom=change,
        rates_per_ns=rate, p_values=pvals, significant=significant,
        characteristic_time_ns=time_map, peak_abs_rate=strength,
        signed_rate_at_peak=signed_rate, gain_weighted_time_ns=gain_time,
        loss_weighted_time_ns=loss_time)

    print(f"Saved single temporal PD: {figure_path}")
    print(f"Colormap: {cmap_name}")
    print(f"Significant birth/death bins: {int(np.count_nonzero(strength))}/{bins*bins}")
    print("Significance screening is approximate (Poisson + BH-FDR); overlapping rings")
    print("and temporally correlated frames violate its independence assumptions.")
    return transition_df, bin_df

def analyze_pairwise_pd_difference(h5_path, folder_1, folder_2, output_folder, n_atoms, time_1_ns=None, time_2_ns=None,birth_range=None, death_range=None,bins=240, sigma_bins=0.8,
                                   fdr_q=0.05, min_total_counts=5,opacity_percentile=99,cmap_name="crameri:vik",use_significance=True,show=True):

    if np.isscalar(n_atoms):
        atom_1 = float(n_atoms)
        atom_2 = float(n_atoms)
    else:
        atom_1 = float(n_atoms[0])
        atom_2 = float(n_atoms[1])


    if time_1_ns is None:
        try:
            time_1_ns = parse_time_ns(folder_1) - ABSOLUTE_START_FS / 1e6
        except Exception:
            time_1_ns = np.nan

    if time_2_ns is None:
        try:
            time_2_ns = parse_time_ns(folder_2) - ABSOLUTE_START_FS / 1e6
        except Exception:
            time_2_ns = np.nan

    with h5py.File(h5_path, "r") as h5:
        pairs_1 = read_pd(h5, folder_1)
        pairs_2 = read_pd(h5, folder_2)

    b_lo = min(pairs_1[:, 0].min(), pairs_2[:, 0].min()) if birth_range is None else float(birth_range[0])
    b_hi = max(pairs_1[:, 0].max(), pairs_2[:, 0].max()) if birth_range is None else float(birth_range[1])
    d_lo = min(pairs_1[:, 1].min(), pairs_2[:, 1].min()) if death_range is None else float(death_range[0])
    d_hi = max(pairs_1[:, 1].max(), pairs_2[:, 1].max()) if death_range is None else float(death_range[1])

    if birth_range is None:
        b_hi = np.nextafter(b_hi, np.inf)
    if death_range is None:
        d_hi = np.nextafter(d_hi, np.inf)

    b_edges = np.linspace(b_lo, b_hi, bins + 1)
    d_edges = np.linspace(d_lo, d_hi, bins + 1)

    raw_1 = np.histogram2d(pairs_1[:, 0], pairs_1[:, 1], bins=(b_edges, d_edges))[0]
    raw_2 = np.histogram2d(pairs_2[:, 0], pairs_2[:, 1], bins=(b_edges, d_edges))[0]

    kernel = gaussian_kernel_2d(sigma_bins)

    smooth_1 = convolve(raw_1, kernel, mode="constant")
    smooth_2 = convolve(raw_2, kernel, mode="constant")

    var_1 = convolve(raw_1, kernel ** 2, mode="constant")
    var_2 = convolve(raw_2, kernel ** 2, mode="constant")

    pop_1 = smooth_1 / atom_1
    pop_2 = smooth_2 / atom_2

    var_pop_1 = var_1 / (atom_1 ** 2)
    var_pop_2 = var_2 / (atom_2 ** 2)

    difference = pop_2 - pop_1
    variance_difference = var_pop_1 + var_pop_2

    z = np.divide(np.abs(difference), np.sqrt(variance_difference),
                  out=np.zeros_like(difference), where=variance_difference > 0)
    pvals = 2 * norm.sf(z)

    significant = bh_fdr(pvals, q=fdr_q)
    significant &= (raw_1 + raw_2) >= min_total_counts

    if use_significance:
        diff_to_plot = np.where(significant, difference, 0.0)
    else:
        diff_to_plot = difference

    if np.isfinite(time_1_ns) and np.isfinite(time_2_ns) and time_2_ns != time_1_ns:
        dt_ns = time_2_ns - time_1_ns
        rate = difference / dt_ns
        rate_to_save = rate
    else:
        dt_ns = np.nan
        rate_to_save = np.full_like(difference, np.nan)

    magnitude = np.abs(diff_to_plot)
    nonzero = magnitude[magnitude > 0]
    scale = float(np.percentile(nonzero, opacity_percentile)) if len(nonzero) else 1.0
    scale = max(scale, np.finfo(float).tiny)

    cmap = get_colormap(cmap_name)
    color_norm = TwoSlopeNorm(vmin=-scale, vcenter=0.0, vmax=scale)

    rgba = cmap(color_norm(diff_to_plot))
    rgba[..., 3] = np.clip(magnitude / scale, 0.0, 1.0)

    extent = [b_edges[0], b_edges[-1], d_edges[0], d_edges[-1]]

    os.makedirs(output_folder, exist_ok=True)
    label_1 = safe_label(folder_1)
    label_2 = safe_label(folder_2)
    prefix = f"PD_difference_{label_1}_vs_{label_2}"

    fig, ax = plt.subplots(figsize=(7, 6), constrained_layout=True)
    ax.imshow(np.transpose(rgba, (1, 0, 2)), origin="lower", extent=extent, interpolation="nearest", aspect="equal")

    low = min(extent[0], extent[2])
    high = max(extent[1], extent[3])
    ax.plot([low, high], [low, high], color="0.55", lw=0.9, ls="--")
    ax.set_xlim(extent[0], extent[1])
    ax.set_ylim(extent[2], extent[3])
    ax.set_xlabel("Birth scale")
    ax.set_ylabel("Death scale")

    known_folders = [f.strip("/\\").replace("\\", "/") for f in FOLDERS]
    canonical_1 = folder_1.strip("/\\").replace("\\", "/")
    canonical_2 = folder_2.strip("/\\").replace("\\", "/")
    name_1 = state_label(known_folders.index(canonical_1) + 1) if canonical_1 in known_folders else folder_1
    name_2 = state_label(known_folders.index(canonical_2) + 1) if canonical_2 in known_folders else folder_2
    ax.set_title(f"PD difference: {name_2} - {name_1}")

    sm = ScalarMappable(norm=color_norm, cmap=cmap)
    cbar = fig.colorbar(sm, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label(r"Normalized population difference, $\Delta H$ per atom")

    fig_path = os.path.join(output_folder, f"{prefix}.png")
    fig.savefig(fig_path, dpi=300, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)

    birth_centers = (b_edges[1:] + b_edges[:-1]) / 2
    death_centers = (d_edges[1:] + d_edges[:-1]) / 2
    B, D = np.meshgrid(birth_centers, death_centers, indexing="ij")

    bin_df = pd.DataFrame({
        "birth": B.ravel(),
        "death": D.ravel(),
        "raw_count_1": raw_1.ravel(),
        "raw_count_2": raw_2.ravel(),
        "population_1": pop_1.ravel(),
        "population_2": pop_2.ravel(),
        "difference_per_atom": difference.ravel(),
        "difference_rate_per_ns": rate_to_save.ravel(),
        "z_score": z.ravel(),
        "p_value": pvals.ravel(),
        "significant": significant.ravel(),
        "alpha": np.clip(magnitude.ravel() / scale, 0.0, 1.0)})

    txt_path = os.path.join(output_folder, f"{prefix}.txt")
    bin_df.to_csv(txt_path, sep="\t", index=False, float_format="%.10g", na_rep="NaN")

    npz_path = os.path.join(output_folder, f"{prefix}.npz")
    np.savez_compressed(
        npz_path,
        folder_1=folder_1,
        folder_2=folder_2,
        time_1_ns=time_1_ns,
        time_2_ns=time_2_ns,
        dt_ns=dt_ns,
        atom_1=atom_1,
        atom_2=atom_2,
        birth_edges=b_edges,
        death_edges=d_edges,
        raw_1=raw_1,
        raw_2=raw_2,
        smooth_1=smooth_1,
        smooth_2=smooth_2,
        population_1=pop_1,
        population_2=pop_2,
        difference=difference,
        rate_per_ns=rate_to_save,
        z_score=z,
        p_value=pvals,
        significant=significant)

    summary_lines = [
        f"Folder 1: {folder_1}",
        f"Folder 2: {folder_2}",
        f"Time 1 (ns): {time_1_ns}",
        f"Time 2 (ns): {time_2_ns}",
        f"Delta t (ns): {dt_ns}",
        f"Atom count 1: {atom_1}",
        f"Atom count 2: {atom_2}",
        f"Bins x bins: {bins} x {bins}",
        f"Gaussian sigma (bins): {sigma_bins}",
        f"Use significance mask: {use_significance}",
        f"FDR q: {fdr_q}",
        f"Min total counts: {min_total_counts}",
        f"Number of significant bins: {int(significant.sum())}",
        f"Maximum absolute difference per atom: {np.max(np.abs(difference)):.10g}"]

    summary_path = os.path.join(output_folder, f"{prefix}_summary.txt")
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("\n".join(summary_lines) + "\n")

    print("\nPairwise PD difference analysis")
    print("\n".join(summary_lines))
    print(f"\nSaved figure: {fig_path}")
    print(f"Saved bin data: {txt_path}")
    print(f"Saved arrays: {npz_path}")
    print(f"Saved summary: {summary_path}")
    return bin_df


def analyze_pd_centroid_trajectory(h5_path, folders, output_folder, n_atoms, times_ns=None, birth_range=None, death_range=None, bins=240, sigma_bins=0.8, region_vertices=None,
                                   cmap_name="crameri:batlow", show_ellipses=True,background=True, show=True, death_range_roi=None, temporal_tracks=8):

    times = np.asarray(times_ns if times_ns is not None else
                       [parse_time_ns(f) for f in folders], dtype=float)
    atoms = np.asarray([n_atoms] * len(folders) if np.isscalar(n_atoms)
                       else n_atoms, dtype=float)

    with h5py.File(h5_path, "r") as h5:
        pairs = [read_pd(h5, folder) for folder in folders]

    b_lo = min(p[:, 0].min() for p in pairs) if birth_range is None else float(birth_range[0])
    b_hi = max(p[:, 0].max() for p in pairs) if birth_range is None else float(birth_range[1])
    d_lo = min(p[:, 1].min() for p in pairs) if death_range is None else float(death_range[0])
    d_hi = max(p[:, 1].max() for p in pairs) if death_range is None else float(death_range[1])
    if birth_range is None:
        b_hi = np.nextafter(b_hi, np.inf)
    if death_range is None:
        d_hi = np.nextafter(d_hi, np.inf)

    b_edges = np.linspace(b_lo, b_hi, bins + 1)
    d_edges = np.linspace(d_lo, d_hi, bins + 1)
    b_center = (b_edges[:-1] + b_edges[1:]) / 2
    d_center = (d_edges[:-1] + d_edges[1:]) / 2
    B, D = np.meshgrid(b_center, d_center, indexing="ij")

    raw = np.array([np.histogram2d(p[:, 0], p[:, 1], bins=(b_edges, d_edges))[0] for p in pairs])
    outside = [int(len(p) - raw[i].sum()) for i, p in enumerate(pairs)]
    if any(outside):
        print("WARNING: pairs outside centroid grid:", outside)

    kernel = gaussian_kernel_2d(sigma_bins)
    smoothed = np.array([convolve(h, kernel, mode="constant") for h in raw])
    density = smoothed / atoms[:, None, None]

    polygon = None
    if region_vertices is None:
        mask = np.ones((bins, bins), dtype=bool)
    else:
        vertices = np.asarray(region_vertices, dtype=float)
        if vertices.ndim != 2 or vertices.shape[1] != 2 or len(vertices) < 3:
            raise ValueError("region_vertices must have shape (N, 2), with N >= 3.")
        polygon = MplPath(np.vstack((vertices, vertices[0])), closed=True)
        mask = polygon.contains_points(np.column_stack((B.ravel(), D.ravel())),radius=1e-10).reshape(B.shape)

    centroid_b, centroid_d = [], []
    var_b, var_d, cov_bd, total_mass = [], [], [], []
    for hist in density:
        w = np.where(mask, hist, 0.0)
        mass = w.sum()
        total_mass.append(mass)
        if mass <= 0:
            centroid_b.append(np.nan)
            centroid_d.append(np.nan)
            var_b.append(np.nan)
            var_d.append(np.nan)
            cov_bd.append(np.nan)
            continue
        mean_b = np.sum(w * B) / mass
        mean_d = np.sum(w * D) / mass
        db, dd = B - mean_b, D - mean_d
        centroid_b.append(mean_b)
        centroid_d.append(mean_d)
        var_b.append(np.sum(w * db ** 2) / mass)
        var_d.append(np.sum(w * dd ** 2) / mass)
        cov_bd.append(np.sum(w * db * dd) / mass)

    centroid_b = np.asarray(centroid_b)
    centroid_d = np.asarray(centroid_d)
    var_b = np.asarray(var_b)
    var_d = np.asarray(var_d)
    cov_bd = np.asarray(cov_bd)
    total_mass = np.asarray(total_mass)
    std_b, std_d = np.sqrt(var_b), np.sqrt(var_d)
    total_mass_all = density.sum(axis=(1, 2))
    fraction_in_region = np.divide(total_mass, total_mass_all,out=np.zeros_like(total_mass), where=total_mass_all > 0)

    results = pd.DataFrame({
        "folder": folders, "state": np.arange(1, len(times) + 1),
        "time_ns": times, "N_atoms": atoms,
        "pairs_on_grid": raw.sum(axis=(1, 2)).astype(int),
        "centroid_birth": centroid_b, "centroid_death": centroid_d,
        "centroid_lifetime": centroid_d - centroid_b,
        "std_birth": std_b, "std_death": std_d,
        "cov_birth_death": cov_bd, "regional_pairs_per_atom": total_mass,
        "fraction_PD_mass_in_region": fraction_in_region})
    
    os.makedirs(output_folder, exist_ok=True)
    tsv_path = os.path.join(output_folder, "PD_centroid_trajectory.txt")
    fig_path = os.path.join(output_folder, "PD_centroid_trajectory.png")
    npz_path = os.path.join(output_folder, "PD_centroid_trajectory.npz")
    results.to_csv(tsv_path, sep="\t", index=False, float_format="%.10g", na_rep="NaN")

    np.savez_compressed(npz_path, folders=np.array(folders), times_ns=times,
                        atom_counts=atoms, birth_edges=b_edges, death_edges=d_edges,
                        raw_counts=raw, normalized_smoothed=density, region_mask=mask,
                        centroid_birth=centroid_b, centroid_death=centroid_d,
                        var_birth=var_b, var_death=var_d, cov_birth_death=cov_bd,
                        regional_mass_per_atom=total_mass)

    cmap, time_norm, colors = discrete_palette(cmap_name, len(times))
    states = np.arange(1, len(times) + 1)
    fig, ax = plt.subplots(figsize=(9, 7.5))

    if background:
        avg_density = density.mean(axis=0)
        # Contrast-enhanced grayscale density
        image = np.log1p(avg_density / max(np.max(avg_density), np.finfo(float).tiny) * 100)
        ax.imshow(image.T, origin="lower", interpolation="nearest",
                  extent=[b_edges[0], b_edges[-1], d_edges[0], d_edges[-1]],
                  cmap="Greys", alpha=0.30, aspect="auto", zorder=0)

    if polygon is not None:
        ax.add_patch(MplPolygon(vertices, closed=True, fill=False,
                                edgecolor="0.35", linestyle="--", linewidth=1.4, zorder=2))

    points = np.column_stack((centroid_b, centroid_d))
    segments = np.stack((points[:-1], points[1:]), axis=1)
    valid_segments = np.isfinite(segments).all(axis=(1, 2))
    if np.any(valid_segments):
        line = LineCollection(segments[valid_segments], cmap=cmap, norm=time_norm,
                              linewidths=2.6, zorder=4)
        line.set_array(states[1:][valid_segments])
        ax.add_collection(line)
        for i in np.where(valid_segments)[0]:
            dx = points[i + 1, 0] - points[i, 0]
            dy = points[i + 1, 1] - points[i, 1]
            if dx * dx + dy * dy > 0:
                ax.annotate("", xy=points[i + 1], xytext=points[i],arrowprops={"arrowstyle": "->", "lw": 0.0,"color": colors[i + 1],"mutation_scale": 12}, zorder=5)

    valid_points = np.isfinite(points).all(axis=1)
    ax.scatter(centroid_b[valid_points], centroid_d[valid_points],c=states[valid_points], cmap=cmap, norm=time_norm,s=55, edgecolors="black", linewidths=0.5, zorder=6)

    if show_ellipses:
        for i in np.where(valid_points)[0]:
            cov = np.array([[var_b[i], cov_bd[i]], [cov_bd[i], var_d[i]]])
            eigenvals, eigenvecs = np.linalg.eigh(cov)
            eigenvals = np.maximum(eigenvals, 0.0)
            angle = np.degrees(np.arctan2(eigenvecs[1, 1], eigenvecs[0, 1]))
            ellipse = Ellipse((centroid_b[i], centroid_d[i]),width=2 * np.sqrt(eigenvals[1]),height=2 * np.sqrt(eigenvals[0]), angle=angle,
                              facecolor="none", edgecolor=colors[i],alpha=0.35, linewidth=0.8, zorder=3)
            ax.add_patch(ellipse)

    if np.any(valid_points):
        first, last = np.flatnonzero(valid_points)[[0, -1]]
        ax.scatter([centroid_b[first]], [centroid_d[first]], marker="s", s=100,facecolors="none", edgecolors="black", linewidths=1.6, zorder=8)
        ax.scatter([centroid_b[last]], [centroid_d[last]], marker="*", s=180,facecolors="none", edgecolors="black", linewidths=1.5, zorder=8)

    diag_start, diag_end = max(b_lo, d_lo), min(b_hi, d_hi)
    if diag_end > diag_start:
        ax.plot([diag_start, diag_end], [diag_start, diag_end], "--", color="0.6", lw=1)
    ax.set_xlim(b_edges[0], b_edges[-1])
    ax.set_ylim(d_edges[0], d_edges[-1])
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel(r"Birth scale ($\AA^2$)", fontsize=15)
    ax.set_ylabel(r"Death scale ($\AA^2$)", fontsize=15)
    ax.tick_params(labelsize=12)
    add_discrete_colorbar(fig, ax, cmap, time_norm, len(times))
    fig.tight_layout()
    fig.savefig(fig_path, dpi=300, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)

    print("\nCentroid trajectory saved:")
    print(f"  Figure: {fig_path}")
    print(f"  Values: {tsv_path}")
    print(f"  Arrays: {npz_path}")
    if not np.all(valid_points):
        print("WARNING: Some selected states contain no mass inside the ROI; centroid is NaN.")
    return results


def analyze_pd_density_ridge(h5_path, folders, output_folder, n_atoms,times_ns=None, birth_range=None, death_range=None,bins=240, sigma_bins=0.8, region_vertices=None,
                             death_slices=55, min_slice_fraction=0.012,max_jump=0.28, corridor_half_width=0.10,reference="mean", cmap_name="crameri:batlow",
                             background=True, show=True, death_range_roi=None, temporal_tracks=8):

    times = np.asarray(times_ns if times_ns is not None else
                       [parse_time_ns(f) for f in folders], dtype=float)
    atoms = np.asarray([n_atoms] * len(folders) if np.isscalar(n_atoms)
                       else n_atoms, dtype=float)

    with h5py.File(h5_path, "r") as h5:
        pairs = [read_pd(h5, f) for f in folders]  # 3-membered rings excluded

    b_lo = min(p[:, 0].min() for p in pairs) if birth_range is None else float(birth_range[0])
    b_hi = max(p[:, 0].max() for p in pairs) if birth_range is None else float(birth_range[1])
    d_lo = min(p[:, 1].min() for p in pairs) if death_range is None else float(death_range[0])
    d_hi = max(p[:, 1].max() for p in pairs) if death_range is None else float(death_range[1])

    if birth_range is None:
        b_hi = np.nextafter(b_hi, np.inf)
    if death_range is None:
        d_hi = np.nextafter(d_hi, np.inf)

    b_edges = np.linspace(b_lo, b_hi, bins + 1)
    d_edges = np.linspace(d_lo, d_hi, bins + 1)
    bc = (b_edges[1:] + b_edges[:-1]) / 2
    dc = (d_edges[1:] + d_edges[:-1]) / 2
    B, D = np.meshgrid(bc, dc, indexing="ij")
    raw = np.stack([np.histogram2d(p[:, 0], p[:, 1], bins=(b_edges, d_edges))[0]
                    for p in pairs])
    kernel = gaussian_kernel_2d(sigma_bins)
    density = np.stack([convolve(h, kernel, mode="constant") for h in raw]) / atoms[:, None, None]

    if region_vertices is None:
        roi = np.ones_like(B, dtype=bool)
        vertices = None
        print("WARNING: ridge ROI not specified; near-diagonal mass can bias the ridge.")
    else:
        vertices = np.asarray(region_vertices, dtype=float)
        if vertices.ndim != 2 or vertices.shape[1] != 2 or len(vertices) < 3:
            raise ValueError("region_vertices must be an (N,2) polygon with N>=3.")
        polygon = MplPath(np.vstack((vertices, vertices[0])), closed=True)
        roi = polygon.contains_points(np.column_stack((B.ravel(), D.ravel())),
                                      radius=1e-10).reshape(B.shape)

    if death_range_roi is not None:
        lower_death, upper_death = map(float, death_range_roi)
        roi &= (D >= lower_death) & (D <= upper_death)

    d_min = float(np.min(D[roi]))
    d_max = float(np.max(D[roi]))
    slice_edges = np.linspace(d_min, d_max + np.finfo(float).eps * max(1, abs(d_max)), death_slices + 1)
    slice_centers = (slice_edges[:-1] + slice_edges[1:]) / 2
    slice_indices = np.clip(np.searchsorted(slice_edges, dc, side="right") - 1, 0, death_slices - 1)
    slice_masks = np.stack([roi & (slice_indices[None, :] == i) for i in range(death_slices)])
    slice_mass = np.einsum("tbd,sbd->ts", density, slice_masks, optimize=True)
    ridge_birth = np.full((len(folders), death_slices), np.nan)
    ridge_width = np.full_like(ridge_birth, np.nan)
    ridge_death = np.full_like(ridge_birth, np.nan)

    for t, hist in enumerate(density):
        cutoff = min_slice_fraction * np.max(slice_mass[t])
        last_b = None
        for sidx in range(death_slices - 1, -1, -1):
            w = np.where(slice_masks[sidx], hist, 0.0)
            mass = float(w.sum())
            if mass <= 0 or mass < cutoff:
                continue
            b_value = float((w * B).sum() / mass)
            if last_b is not None and abs(b_value - last_b) > max_jump:
                continue
              
            ridge_birth[t, sidx] = b_value
            ridge_death[t, sidx] = float((w * D).sum() / mass)
            ridge_width[t, sidx] = np.sqrt(max(0.0, float((w * (B - b_value)**2).sum() / mass)))
            last_b = b_value

    reference_density = {"mean": density.mean(axis=0),"first": density[0], "last": density[-1]}[reference]
    reference_birth = np.full(death_slices, np.nan)
    ref_mass = np.einsum("bd,sbd->s", reference_density, slice_masks, optimize=True)
    last_b = None
    for sidx in range(death_slices - 1, -1, -1):
        w = np.where(slice_masks[sidx], reference_density, 0.0)
        mass = float(w.sum())
        if mass <= 0 or mass < min_slice_fraction * np.max(ref_mass):
            continue
        b_value = float((w * B).sum() / mass)
        if last_b is not None and abs(b_value - last_b) > max_jump:
            continue
        reference_birth[sidx] = b_value
        last_b = b_value

    corridor = np.zeros_like(slice_masks)
    for sidx in range(death_slices):
        if np.isfinite(reference_birth[sidx]):
            corridor[sidx] = slice_masks[sidx] & (np.abs(B - reference_birth[sidx]) <= corridor_half_width)
    corridor_mass = np.einsum("tbd,sbd->ts", density, corridor, optimize=True)
    corridor_total = corridor_mass.sum(axis=1)
    dt = np.diff(times)
    corridor_rate = np.diff(corridor_mass, axis=0) / dt[:, None]

    rows = []
    for tidx, (folder, t) in enumerate(zip(folders, times)):
        for sidx, death in enumerate(slice_centers):
            rows.append({"folder": folder, "state": tidx + 1,
                         "time_ns": t, "death_slice": sidx + 1,
                         "death_slice_center": death,
                         "ridge_birth": ridge_birth[tidx, sidx],
                         "ridge_death": ridge_death[tidx, sidx],
                         "ridge_birth_std": ridge_width[tidx, sidx],
                         "roi_pairs_per_atom_in_slice": slice_mass[tidx, sidx],
                         "fixed_corridor_pairs_per_atom": corridor_mass[tidx, sidx],
                         "reference_birth": reference_birth[sidx]})
          
    ridge_df = pd.DataFrame(rows)
    summary_df = pd.DataFrame({
        "folder": folders, "state": np.arange(1, len(times) + 1),
        "time_ns": times, "total_roi_pairs_per_atom": np.sum(slice_mass, axis=1),
        "total_fixed_corridor_pairs_per_atom": corridor_total,
        "valid_ridge_slices": np.isfinite(ridge_birth).sum(axis=1)})

    os.makedirs(output_folder, exist_ok=True)
    ridge_df.to_csv(os.path.join(output_folder, "PD_density_ridge_coordinates.txt"),
                    sep="\t", index=False, float_format="%.10g", na_rep="NaN")
    summary_df.to_csv(os.path.join(output_folder, "PD_density_ridge_summary.txt"),
                      sep="\t", index=False, float_format="%.10g")
    pd.DataFrame({"transition": np.arange(1, len(times)),
                  "start_state": np.arange(1, len(times)),
                  "end_state": np.arange(2, len(times) + 1),
                  "time_start_ns": times[:-1], "time_end_ns": times[1:],
                  "time_midpoint_ns": (times[:-1] + times[1:]) / 2,
                  **{f"slice_{i+1}_rate_per_ns": corridor_rate[:, i]
                     for i in range(death_slices)}}).to_csv(os.path.join(output_folder, "PD_density_ridge_corridor_rates.txt"),sep="\t", index=False, float_format="%.10g")
                               
    np.savez_compressed(os.path.join(output_folder, "PD_density_ridge_arrays.npz"),
                        folders=np.asarray(folders), state_numbers=np.arange(1, len(times) + 1),
                        times_ns=times, atom_counts=atoms,
                        birth_edges=b_edges, death_edges=d_edges, raw_counts=raw,
                        density=density, roi_mask=roi, ridge_birth=ridge_birth,
                        ridge_death=ridge_death, ridge_birth_std=ridge_width,
                        death_slice_edges=slice_edges, death_slice_centers=slice_centers,
                        slice_mass_per_atom=slice_mass, reference_birth=reference_birth,
                        fixed_corridor_mask=corridor, fixed_corridor_mass=corridor_mass,
                        fixed_corridor_rates_per_ns=corridor_rate)

    cmap, tnorm, colors = discrete_palette(cmap_name, len(times))
    states = np.arange(1, len(times) + 1)
    fig, ax = plt.subplots(figsize=(9, 7.5))
    if background:
        avg = density.mean(axis=0)
        bg = np.log1p(avg / max(avg.max(), np.finfo(float).tiny) * 100)
        ax.imshow(bg.T, origin="lower", extent=[b_lo, b_hi, d_lo, d_hi],cmap="Greys", alpha=0.27, aspect="auto", interpolation="nearest")
    if vertices is not None:
        ax.add_patch(MplPolygon(vertices, closed=True, fill=False, edgecolor="0.5",lw=1, linestyle="--"))
    for i, time in enumerate(times):
        good = np.isfinite(ridge_birth[i])
        # Plot contiguous valid stretches independently
        sequences = np.split(np.flatnonzero(good), np.where(np.diff(np.flatnonzero(good)) > 1)[0] + 1)
        for seq in sequences:
            if len(seq) > 1:
                ax.plot(ridge_birth[i, seq], ridge_death[i, seq],color=colors[i], lw=2.0, alpha=0.95, zorder=4+i*0.01)
        if np.any(good):
            ax.scatter(ridge_birth[i, good], ridge_death[i, good], color=colors[i], s=6, alpha=0.85, linewidths=0, zorder=5+i*0.01)
    ref_good = np.isfinite(reference_birth)
    if np.any(ref_good):
        ref_idx = np.flatnonzero(ref_good)
        ref_chunks = np.split(ref_idx, np.where(np.diff(ref_idx) > 1)[0] + 1)
        for j, chunk in enumerate(ref_chunks):
            if len(chunk) > 1:
                ax.plot(reference_birth[chunk], slice_centers[chunk], "k--",lw=1.7, alpha=0.85,label=f"{reference.capitalize()} reference ridge" if j == 0 else None)
    diagonal_low, diagonal_high = max(b_lo, d_lo), min(b_hi, d_hi)
    if diagonal_high > diagonal_low:
        ax.plot([diagonal_low, diagonal_high], [diagonal_low, diagonal_high],ls=":", color="0.5", lw=1)
    ax.set_xlim(b_lo, b_hi)
    ax.set_ylim(d_lo, d_hi)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel(r"Birth scale ($\AA^2$)", fontsize=15)
    ax.set_ylabel(r"Death scale ($\AA^2$)", fontsize=15)
    ax.tick_params(labelsize=12)
    if ax.get_legend_handles_labels()[0]:
        ax.legend(fontsize=10, loc="best")
    add_discrete_colorbar(fig, ax, cmap, tnorm, len(times))
    fig.tight_layout()
    fig.savefig(os.path.join(output_folder, "PD_density_ridge_trajectories.png"),
                dpi=300, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)

    # Temporal paths for fixed death slices
    fig, ax = plt.subplots(figsize=(9, 7.5))
    if background:
        avg = density.mean(axis=0)
        bg = np.log1p(avg / max(avg.max(), np.finfo(float).tiny) * 100)
        ax.imshow(bg.T, origin="lower", extent=[b_lo, b_hi, d_lo, d_hi],cmap="Greys", alpha=0.22, aspect="auto", interpolation="nearest")
    if vertices is not None:
        ax.add_patch(MplPolygon(vertices, closed=True, fill=False, edgecolor="0.6",lw=0.8, linestyle="--"))
      
    available = np.flatnonzero(np.isfinite(ridge_birth).sum(axis=0) >= 2)
    if available.size:
        chosen = np.unique(available[np.round(np.linspace(0, available.size - 1, min(temporal_tracks, available.size))).astype(int)])
        for sidx in chosen:
            for t in range(len(times) - 1):
                x0, x1 = ridge_birth[t, sidx], ridge_birth[t + 1, sidx]
                y0, y1 = ridge_death[t, sidx], ridge_death[t + 1, sidx]
                if not np.all(np.isfinite([x0, x1, y0, y1])):
                    continue
                color = colors[t + 1]
                ax.plot([x0, x1], [y0, y1], color=color, lw=2.6,
                        solid_capstyle="round", zorder=4)
            good = np.isfinite(ridge_birth[:, sidx]) & np.isfinite(ridge_death[:, sidx])
            ax.scatter(ridge_birth[good, sidx], ridge_death[good, sidx],c=states[good], cmap=cmap, norm=tnorm,s=16, edgecolors="white", linewidths=0.2, zorder=5)
    ax.plot([max(b_lo, d_lo), min(b_hi, d_hi)],[max(b_lo, d_lo), min(b_hi, d_hi)], ls=":", color="0.5", lw=1)
    ax.set_xlim(b_lo, b_hi)
    ax.set_ylim(d_lo, d_hi)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel(r"Birth scale ($\AA^2$)", fontsize=15)
    ax.set_ylabel(r"Death scale ($\AA^2$)", fontsize=15)
    add_discrete_colorbar(fig, ax, cmap, tnorm, len(times))
    fig.tight_layout()
    fig.savefig(os.path.join(output_folder, "PD_ridge_temporal_paths.png"),dpi=300, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)

    # Population profile along the same corridor for each state.
    fig, ax = plt.subplots(figsize=(9, 6))
    plot_mask = np.broadcast_to(~np.isfinite(reference_birth)[None, :], corridor_mass.shape)
    plot_data = np.ma.array(corridor_mass, mask=plot_mask)
    im = ax.pcolormesh(slice_edges, np.arange(0.5, len(times) + 1.5),plot_data, shading="auto", cmap=get_colormap(cmap_name))
    fig.colorbar(im, ax=ax, label="Persistence pairs per atom / death slice")
    ax.set_ylim(0.5, len(times) + 0.5)
    ax.set_yticks(states)
    ax.set_yticklabels([state_label(i) for i in states])
    ax.set_xlabel(r"Death scale along reference ridge ($\AA^2$)", fontsize=14)
    ax.set_ylabel("Structural state", fontsize=14)
    ax.tick_params(labelsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(output_folder, "PD_density_ridge_population.png"),dpi=300, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)

    if RUN_SINGLE_RIDGE_TRAJECTORY:
        plot_single_ridge_trajectory(
            ridge_df, output_folder, cmap_name=cmap_name,
            birth_range=SINGLE_RIDGE_BIRTH_RANGE,
            death_range=SINGLE_RIDGE_DEATH_RANGE,
            use_quiver=SINGLE_RIDGE_USE_QUIVER,
            arrow_segment=SINGLE_RIDGE_ARROW_SEGMENT,
            background_hist=density.mean(axis=0) if RIDGE_SHOW_BACKGROUND else None,
            background_extent=(b_lo, b_hi, d_lo, d_hi),
            background_alpha=SINGLE_RIDGE_BACKGROUND_ALPHA,
            show=show)

    print(f"Density-ridge analysis: {np.count_nonzero(ref_good)}/{death_slices} reference slices available")
    print(f"Saved ridge trajectories and fixed-corridor populations to: {output_folder}")
    return ridge_df, summary_df

def plot_single_ridge_trajectory(ridge_df, output_folder, cmap_name="crameri:batlow",birth_range=(0.0, 1.5), death_range=(0.0, 4.5),use_quiver=True, arrow_segment="largest",
                                 background_hist=None, background_extent=None,background_alpha=0.38, show=True):

    required = {"state", "time_ns", "ridge_birth", "ridge_death", "roi_pairs_per_atom_in_slice"}
    missing = required - set(ridge_df.columns)
    if missing:
        raise ValueError(f"Missing ridge columns: {missing}")
    if arrow_segment not in ("largest", "last"):
        raise ValueError("arrow_segment must be 'largest' or 'last'")

    local = ridge_df.copy()
    local = local[
        local["ridge_birth"].between(*birth_range) &
        local["ridge_death"].between(*death_range) &
        np.isfinite(local["roi_pairs_per_atom_in_slice"]) &
        (local["roi_pairs_per_atom_in_slice"] > 0)]
                                   
    rows = []
    for state, group in local.groupby("state", sort=True):
        weights = group["roi_pairs_per_atom_in_slice"].to_numpy(float)
        rows.append({
            "state": int(state), "time_ns": float(group["time_ns"].iloc[0]),
            "birth": float(np.average(group["ridge_birth"], weights=weights)),
            "death": float(np.average(group["ridge_death"], weights=weights)),
            "regional_mass_per_atom": float(weights.sum()),
            "N_valid_slices": int(len(group))})
      
    result = pd.DataFrame(rows).sort_values("state").reset_index(drop=True)
    os.makedirs(output_folder, exist_ok=True)
    if len(result) < 2:
        result.to_csv(os.path.join(output_folder, "PD_single_ridge_trajectory.txt"),sep="\t", index=False)
        print("WARNING: Fewer than two valid ridge states in ROI; no trajectory drawn")
        return result

    cmap, state_norm, colors = discrete_palette(cmap_name, int(ridge_df["state"].max()))
    x = result["birth"].to_numpy(float)
    y = result["death"].to_numpy(float)
    states = result["state"].to_numpy(int)
    t = result["time_ns"].to_numpy(float)
    dx = np.diff(x)
    dy = np.diff(y)
    dt = np.diff(t)
    adjacent = np.diff(states) == 1
    displacement = np.hypot(dx, dy)

    # Store measured displacements, not the scaled arrows in the plot.
    result["delta_birth_from_previous"] = np.r_[np.nan, dx]
    result["delta_death_from_previous"] = np.r_[np.nan, dy]
    result["displacement_from_previous"] = np.r_[np.nan, displacement]
    result["delta_time_ns_from_previous"] = np.r_[np.nan, dt]
    result.to_csv(os.path.join(output_folder, "PD_single_ridge_trajectory.txt"),sep="\t", index=False, float_format="%.10g")

    fig, ax = plt.subplots(figsize=(8, 7.5))
    if background_hist is not None:
        if background_extent is None:
            raise ValueError("background_extent must accompany background_hist")
        image = np.asarray(background_hist, float)
        image = np.log1p(image / max(np.nanmax(image), np.finfo(float).tiny) * 100)
        ax.imshow(image.T, origin="lower", extent=background_extent,interpolation="nearest", cmap="Greys", alpha=background_alpha,aspect="equal", zorder=0)

    diag_low = max(birth_range[0], death_range[0])
    diag_high = min(birth_range[1], death_range[1])
    if diag_high > diag_low:
        ax.plot([diag_low, diag_high], [diag_low, diag_high], ":", color="0.55", lw=1, zorder=1)

    for i in range(len(result) - 1):
        if not adjacent[i]:
            continue
        ax.plot(x[i:i+2], y[i:i+2], color=colors[states[i+1]-1],
                lw=2.8, solid_capstyle="round", zorder=3)

    if use_quiver:
        valid = np.flatnonzero(adjacent & np.isfinite(displacement) & (displacement > 1e-12))
        if valid.size:
            i = valid[np.argmax(displacement[valid])] if arrow_segment == "largest" else valid[-1]
            # Keep the arrow within the actual segment and away from marker centers.
            tail = (x[i] + 0.16 * dx[i], y[i] + 0.16 * dy[i])
            head = (x[i] + 0.84 * dx[i], y[i] + 0.84 * dy[i])
            ax.annotate("", xy=head, xytext=tail,arrowprops=dict(arrowstyle="-|>", color="black",linewidth=2.1, mutation_scale=19,shrinkA=0, shrinkB=0),zorder=9)
            print(f"Direction arrow: {state_label(states[i])} -> {state_label(states[i+1])}; "
                  f"delta_birth={dx[i]:.6g}, delta_death={dy[i]:.6g}")
        else:
            print("WARNING: No nonzero consecutive displacement for trajectory arrow")

    ax.scatter(x, y, c=states, cmap=cmap, norm=state_norm,edgecolor="black", linewidth=0.45, s=38, zorder=5)
    ax.scatter(x[0], y[0], marker="s", s=90, facecolors="none",edgecolors="black", linewidth=1.5, zorder=6)
    ax.scatter(x[-1], y[-1], marker="*", s=160, facecolors="none",edgecolors="black", linewidth=1.5, zorder=6)
    ax.set_xlim(*birth_range)
    ax.set_ylim(*death_range)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel(r"Birth scale ($\AA^2$)", fontsize=14)
    ax.set_ylabel(r"Death scale ($\AA^2$)", fontsize=14)
    add_discrete_colorbar(fig, ax, cmap, state_norm, int(ridge_df["state"].max()))
    fig.tight_layout()
    fig.savefig(os.path.join(output_folder, "PD_single_ridge_trajectory.png"),dpi=300, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)
    print("Saved PD_single_ridge_trajectory.png with an arrow following the actual path")
    return result


def save_first_last_persistence_diagrams(h5_path, folders, output_folder,axis_range=(0.0, 5.0), bins=250,cmap_name="plasma", fontsize=16, show=True):
    with h5py.File(h5_path, "r") as h5:
        first_pairs = read_pd(h5, folders[0], include_three_membered=True)
        last_pairs = read_pd(h5, folders[-1], include_three_membered=True)

    edges = np.linspace(low, high, bins + 1)
    histograms = [np.histogram2d(pairs[:, 0], pairs[:, 1], bins=(edges, edges))[0] for pairs in (first_pairs, last_pairs)]
    max_count = max(float(hist.max()) for hist in histograms)

    color_norm = LogNorm(vmin=1, vmax=max(1.000001, max_count))
    cmap = get_colormap(cmap_name)
    os.makedirs(output_folder, exist_ok=True)

    saved_paths = []
    for state_number, folder, histogram, pairs in ((1, folders[0], histograms[0], first_pairs),(len(folders), folders[-1], histograms[-1], last_pairs)):
        fig, ax = plt.subplots(figsize=(9, 8))
        mesh = ax.pcolormesh(edges, edges, np.ma.masked_less_equal(histogram.T, 0),cmap=cmap, norm=color_norm, shading="auto", rasterized=True)
        ax.plot([low, high], [low, high], color="black", linewidth=1)
        ax.set_xlim(low, high)
        ax.set_ylim(low, high)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel(r"Birth ($\AA^2$)", fontsize=fontsize)
        ax.set_ylabel(r"Death ($\AA^2$)", fontsize=fontsize)
        ax.tick_params(axis="both", labelsize=fontsize)
        ax.grid(True, alpha=0.3)

        colorbar = fig.colorbar(mesh, ax=ax, fraction=0.046, pad=0.04)
        colorbar.set_label("Multiplicity", fontsize=fontsize)
        colorbar.ax.tick_params(labelsize=fontsize)
        fig.tight_layout()

        path = os.path.join(output_folder, f"PD_T{state_number}.png")
        fig.savefig(path, dpi=300, bbox_inches="tight")
        if show:
            plt.show()
        plt.close(fig)
        count_in_range = int(histogram.sum())
        print(f"Saved {path} | {folder} | pairs inside range: {count_in_range}/{len(pairs)}")
        saved_paths.append(path)

    return tuple(saved_paths)


if __name__ == "__main__":
    save_state_time_mapping(FOLDERS, TIMES_NS, OUTPUT_FOLDER)
    if RUN_REFERENCE_PDS:
        save_first_last_persistence_diagrams(H5_PATH, FOLDERS, OUTPUT_FOLDER, axis_range=REFERENCE_PD_RANGE,bins=REFERENCE_PD_BINS, cmap_name=REFERENCE_PD_CMAP,fontsize=16, show=SHOW_FIGURES)
      
    if RUN_TEMPORAL:
        analyze_temporal_pd(H5_PATH, FOLDERS, OUTPUT_FOLDER, N_ATOMS,times_ns=TIMES_NS,birth_range=BIRTH_RANGE,death_range=DEATH_RANGE,bins=N_BINS,
        sigma_bins=SMOOTH_SIGMA_BINS,fdr_q=FDR_Q,min_total_counts=MIN_TOTAL_COUNTS,opacity_percentile=OPACITY_PERCENTILE,cmap_name=CMAP_NAME,show=SHOW_FIGURES)

    if RUN_PAIRWISE:
        analyze_pairwise_pd_difference(h5_path=H5_PATH,folder_1="22d5kbar/2860000fs",folder_2="22d5kbar/4594800fs",output_folder=OUTPUT_FOLDER,n_atoms=18432,
        bins=N_BINS,sigma_bins=SMOOTH_SIGMA_BINS,fdr_q=FDR_Q,min_total_counts=MIN_TOTAL_COUNTS,opacity_percentile=OPACITY_PERCENTILE,cmap_name="crameri:vik",
        use_significance=True,show=True)

    if RUN_CENTROID:
        centroid_results = analyze_pd_centroid_trajectory(h5_path=H5_PATH,folders=FOLDERS,output_folder=OUTPUT_FOLDER,n_atoms=N_ATOMS, times_ns=TIMES_NS,birth_range=BIRTH_RANGE,
            death_range=DEATH_RANGE,bins=N_BINS,sigma_bins=SMOOTH_SIGMA_BINS,region_vertices=CENTROID_POLYGON,cmap_name=CENTROID_CMAP_NAME,show_ellipses=CENTROID_SHOW_ELLIPSES,
            background=CENTROID_BACKGROUND,show=SHOW_FIGURES)

    if RUN_RIDGE:
        ridge_points, ridge_summary = analyze_pd_density_ridge(h5_path=H5_PATH,folders=FOLDERS,output_folder=OUTPUT_FOLDER, n_atoms=N_ATOMS,times_ns=TIMES_NS,birth_range=BIRTH_RANGE, death_range=DEATH_RANGE,
            bins=N_BINS,sigma_bins=SMOOTH_SIGMA_BINS,region_vertices=RIDGE_POLYGON,death_slices=RIDGE_DEATH_SLICES,min_slice_fraction=RIDGE_MIN_SLICE_FRACTION,max_jump=RIDGE_MAX_JUMP,corridor_half_width=RIDGE_CORRIDOR_HALF_WIDTH,
            reference=RIDGE_REFERENCE, cmap_name=RIDGE_CMAP_NAME,background=RIDGE_SHOW_BACKGROUND,death_range_roi=RIDGE_DEATH_RANGE,temporal_tracks=RIDGE_TEMPORAL_TRACKS,show=SHOW_FIGURES)
