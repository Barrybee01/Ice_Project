#Updated FSDP script
#Includes the original FSDP calculation, but includes a filter to remove 3-rings
#Writes output stats
#Filters out best matching ring type and performs FSDP based on ring geometry
#Includes viewer to see best matching rings (relative to initial FSDP curve) in real space

import os
import io
import tempfile
import h5py
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from cmap import Colormap
import webbrowser
from pathlib import Path
import py3Dmol
import homcloud.py3dmolhelper as py3dmolhelper
import homcloud.interface as hc
from ase.io import read, write

def S_star(Q, deltas, sigma=0.05, chunk_size=2000):
    deltas = np.asarray(deltas, dtype=float).ravel()
    deltas = deltas[np.isfinite(deltas) & (deltas > 0)]
    Q = np.asarray(Q, dtype=float)
    total = np.zeros_like(Q, dtype=float)
    for start in range(0, len(deltas), chunk_size):
        mu = 2 * np.pi / deltas[start:start + chunk_size]
        total += np.exp(-0.5 * ((Q[:, None] - mu[None, :]) / sigma) ** 2).sum(axis=1)
    return total / len(deltas)


def _ring_groups(df, include_three_membered=True):
    atoms = pd.to_numeric(df["atom_count"], errors="coerce")
    sizes = pd.to_numeric(df["ring_size"], errors="coerce")
    valid = atoms.notna() & sizes.notna() & (sizes > 0) & np.isfinite(sizes)
    atoms, sizes = atoms[valid], sizes[valid]

    intervals = []
    if include_three_membered:
        intervals.append(("3", atoms == 3))
    intervals.extend((str(m), atoms == m) for m in range(4, 11))
    intervals.extend([
        ("11-14", (atoms >= 11) & (atoms <= 14)),
        ("15-19", (atoms >= 15) & (atoms <= 19)),
        ("20-30", (atoms >= 20) & (atoms <= 30))
    ])
    return {label: sizes[mask].to_numpy(dtype=float) for label, mask in intervals if mask.any()}


def _load_groups(source, include_three_membered=True):
    if isinstance(source, pd.DataFrame):
        df = source.copy()
    elif isinstance(source, (str, os.PathLike)):
        df = pd.read_csv(source, sep=None, engine="python")
    else:
        raise TypeError("source must be a CSV/text file path or pandas DataFrame.")

    if {"atom_count", "ring_size"}.issubset(df.columns):
        groups = _ring_groups(df, include_three_membered=include_three_membered)
    else:
        groups = {}
        for col in df.columns:
            values = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float)
            values = values[np.isfinite(values) & (values > 0)]
            if len(values):
                groups[str(col)] = values
    if not groups:
        raise ValueError("No positive ring-size data found in input.")
    return groups


def analyze_fsdp(source, output_folder, sigma=0.05, n_q=500, include_three_membered=True,
                 show=True):
    if n_q < 2:
        raise ValueError("n_q must be at least 2.")
    os.makedirs(output_folder, exist_ok=True)
    groups = _load_groups(source, include_three_membered=include_three_membered)
    all_deltas = np.concatenate(list(groups.values()))

    mus = 2 * np.pi / all_deltas
    q_min = max(0.0, mus.min() - 3 * sigma)
    q_max = mus.max() + 3 * sigma
    Q = np.linspace(q_min, q_max, n_q)

    curves = {name: S_star(Q, values, sigma=sigma) for name, values in groups.items()}
    curves["average"] = S_star(Q, all_deltas, sigma=sigma)

    curve_df = pd.DataFrame({"Q": Q, **curves})
    curves_path = os.path.join(output_folder, "FSDP_all_curves.txt")
    average_path = os.path.join(output_folder, "FSDP_average_curve.txt")
    curve_df.to_csv(curves_path, sep="\t", index=False, float_format="%.10g")
    curve_df[["Q", "average"]].rename(columns={"average": "S_star_average"}).to_csv(
        average_path, sep="\t", index=False, float_format="%.10g")

    avg_peak = float(Q[np.argmax(curves["average"])])
    peak_positions = {name: float(Q[np.argmax(curve)]) for name, curve in curves.items() if name != "average"}
    peaks = np.asarray(list(peak_positions.values()))
    std_peak = float(np.std(peaks, ddof=1)) if len(peaks) > 1 else float("nan")
    stderr_peak = std_peak / np.sqrt(len(peaks)) if len(peaks) > 1 else float("nan")

    peaks_df = pd.DataFrame([
        {"Group": name, "N_rings": len(groups[name]), "Q_peak": peak,
         "Difference": peak - avg_peak,
         "Relative_difference_percent": abs(peak - avg_peak) / abs(avg_peak) * 100 if avg_peak != 0 else np.nan}
        for name, peak in peak_positions.items()
    ])
    peaks_df.to_csv(os.path.join(output_folder, "FSDP_peak_positions.txt"),
                    sep="\t", index=False, float_format="%.8f")
    best_row = peaks_df.loc[peaks_df["Relative_difference_percent"].idxmin()]

    report_lines = [
        f"Q_peak = {avg_peak:.4f}", f"SD     = {std_peak:.4f}",
        f"SE     = {stderr_peak:.4f}", "", "Peak positions by loop type",
        "-" * 70,
        f"{'Loop type':<18}{'Q_peak':>12}{'Difference':>15}{'Rel. diff (%)':>20}"
    ]
    for _, row in peaks_df.iterrows():
        report_lines.append(f"{row['Group']:<18}{row['Q_peak']:>12.4f}"
                            f"{row['Difference']:>15.4f}{row['Relative_difference_percent']:>20.3f}")
    report_lines.extend([
        "-" * 70,
        f"Best match to averaged curve: {best_row['Group']}",
        f"Peak position              : {best_row['Q_peak']:.4f}",
        f"Average peak position      : {avg_peak:.4f}",
        f"Relative difference        : {best_row['Relative_difference_percent']:.3f}%",
        f"Total ring sizes used      : {len(all_deltas)}"
    ])
    report = "\n".join(report_lines)
    print(report)
    with open(os.path.join(output_folder, "FSDP_summary.txt"), "w", encoding="utf-8") as handle:
        handle.write(report + "\n")

    sns.set_style("white")
    fig, ax = plt.subplots(figsize=(10, 6))
    colors = [Colormap("colorbrewer:Set1")(x) for x in np.linspace(0.1, 0.9, len(groups))]
    for color, (name, curve) in zip(colors, ((k, v) for k, v in curves.items() if k != "average")):
        ax.plot(Q, curve, color=color, linewidth=2, label=f"$L_{{{name}}}$")
    ax.plot(Q, curves["average"], color="black", linestyle="--", linewidth=2.5,
            label=r"$L_{\mathrm{avg}}$")
    ax.legend(bbox_to_anchor=(1.05, 1), loc="upper left", fontsize=12)
    ax.set_xlabel(r"Q ($\AA^{-1}$)", fontsize=15)
    ax.set_ylabel(r"$S^*(Q)$", fontsize=15)
    ax.set_ylim(bottom=0)
    ax.margins(x=0)
    ax.tick_params(axis="both", labelsize=13)
    fig.tight_layout()
    fig.savefig(os.path.join(output_folder, "FSDP_curves.png"), dpi=300, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)
    return curve_df, peaks_df, report


def _group_mask(atom_counts, group_name):
    name = str(group_name)
    atom_counts = pd.to_numeric(atom_counts, errors="coerce")
    if name.isdigit():
        return atom_counts == int(name)
    if name in ("11-14", "15-19", "20-30"):
        low, high = map(int, name.split("-"))
        return atom_counts.between(low, high, inclusive="both")
    raise ValueError(f"Unrecognized ring-size group: {name}")


def analyze_best_match_shape_bins(df, best_group, output_folder, property_name,
                                  reference_Q, reference_curve, reference_peak,
                                  sigma=0.05, n_bins=4, binning="equal_width",
                                  show=True):

    if property_name not in ("roundness", "flatness"):
        raise ValueError("property_name must be 'roundness' or 'flatness'.")
    if n_bins != 4:
        raise ValueError("This analysis requires four bins.")
    if sigma <= 0 or binning not in ("equal_width", "quantile"):
        raise ValueError("sigma must be positive; binning must be 'equal_width' or 'quantile'.")

    Q = np.asarray(reference_Q, dtype=float)
    full_average = np.asarray(reference_curve, dtype=float)
    if Q.ndim != 1 or len(Q) < 2 or full_average.shape != Q.shape:
        raise ValueError("Reference Q and curve must be equally sized 1D arrays.")

    mask = _group_mask(df["atom_count"], best_group)
    subset = df.loc[mask, ["atom_count", "ring_size", property_name]].copy()
    for name in ("ring_size", property_name):
        subset[name] = pd.to_numeric(subset[name], errors="coerce")
    subset = subset.replace([np.inf, -np.inf], np.nan).dropna(subset=["ring_size", property_name])
    subset = subset[subset["ring_size"] > 0]
    if subset.empty:
        raise ValueError(f"No valid {property_name}/ring-size data in best-matching group {best_group}.")

    values = subset[property_name].to_numpy(dtype=float)
    if values.min() == values.max():
        raise ValueError(f"All {property_name} values are equal; cannot create four bins.")
    if binning == "equal_width":
        edges = np.linspace(values.min(), values.max(), n_bins + 1)
    else:
        edges = np.quantile(values, np.linspace(0, 1, n_bins + 1))
        if np.any(np.diff(edges) <= 0):
            raise ValueError(f"Repeated quantile edges for {property_name}; try equal_width.")

    # Bin assignment: lower-inclusive, upper-exclusive; last includes maximum.
    indices = np.clip(np.searchsorted(edges, values, side="right") - 1, 0, n_bins - 1)
    subset["bin"] = indices + 1
    counts = np.bincount(indices, minlength=n_bins)
    bin_df = pd.DataFrame({"bin": np.arange(1, n_bins + 1),
                           "lower_edge": edges[:-1], "upper_edge": edges[1:], "N_rings": counts})

    deltas = subset["ring_size"].to_numpy(dtype=float)
    curves = {f"bin_{i}": S_star(Q, subset.loc[subset["bin"] == i, "ring_size"], sigma=sigma)
              for i in range(1, n_bins + 1) if counts[i - 1] > 0}
    curves["selected_group_average"] = S_star(Q, deltas, sigma=sigma)
    curves["full_PD_average"] = full_average
    curve_df = pd.DataFrame({"Q": Q, **curves})

    peak_rows = []
    for i in range(1, n_bins + 1):
        key = f"bin_{i}"
        peak = float(Q[np.argmax(curves[key])]) if key in curves else float("nan")
        peak_rows.append({"bin": i, "N_rings": int(counts[i - 1]),
                          "lower_edge": edges[i - 1], "upper_edge": edges[i],
                          "Q_peak": peak, "Difference": peak - reference_peak,
                          "Relative_difference_percent": abs(peak - reference_peak) / abs(reference_peak) * 100
                          if reference_peak != 0 else float("nan")})
    peaks_df = pd.DataFrame(peak_rows)

    prefix = f"FSDP_best_match_{property_name}"
    os.makedirs(output_folder, exist_ok=True)
    curve_df.to_csv(os.path.join(output_folder, f"{prefix}_curves.txt"), sep="\t", index=False, float_format="%.10g")
    curve_df[["Q", "full_PD_average"]].to_csv(
        os.path.join(output_folder, f"{prefix}_average_curve.txt"), sep="\t", index=False, float_format="%.10g")
    curve_df[["Q", "selected_group_average"]].to_csv(
        os.path.join(output_folder, f"{prefix}_selected_group_average_curve.txt"),
        sep="\t", index=False, float_format="%.10g")
    peaks_df.to_csv(os.path.join(output_folder, f"{prefix}_peaks.txt"),
                    sep="\t", index=False, float_format="%.10g", na_rep="NaN")
    bin_df.to_csv(os.path.join(output_folder, f"{prefix}_bin_counts.txt"),
                  sep="\t", index=False, float_format="%.10g")

    report_lines = [
        f"Best-matching ring group: {best_group}",
        f"Property: {property_name}",
        f"Binning: {binning} ({n_bins} bins)",
        f"Rings with valid size and property: {len(subset)}",
        f"Reference peak from ORIGINAL FULL-PD average: {reference_peak:.6f}",
        f"Selected-group average peak: {Q[np.argmax(curves['selected_group_average'])]:.6f}",
        "Bin curves are compared with the original full-PD average peak.", "",
        f"{'Bin':>4} {'Range':>28} {'N':>9} {'Q_peak':>12} {'Difference':>12} {'Rel.diff(%)':>13}"
    ]
    for _, row in peaks_df.iterrows():
        label = f"[{row['lower_edge']:.6g}, {row['upper_edge']:.6g}]"
        report_lines.append(f"{int(row['bin']):>4} {label:>28} {int(row['N_rings']):>9} "
                            f"{row['Q_peak']:>12.6f} {row['Difference']:>12.6f} "
                            f"{row['Relative_difference_percent']:>13.3f}")
    report = "\n".join(report_lines)
    print("\n" + report)
    with open(os.path.join(output_folder, f"{prefix}_summary.txt"), "w", encoding="utf-8") as handle:
        handle.write(report + "\n")

    sns.set_style("white")
    fig, ax = plt.subplots(figsize=(10, 6))
    colors = [Colormap("colorbrewer:Set1")(x) for x in np.linspace(0.1, 0.9, n_bins)]
    symbol = "R" if property_name == "roundness" else "F"
    for i in range(1, n_bins + 1):
        key = f"bin_{i}"
        if key in curves:
            label = rf"${edges[i - 1]:.3g} < {symbol} < {edges[i]:.3g}$"
            ax.plot(Q, curves[key], color=colors[i - 1], linewidth=2, label=label)
    ax.plot(Q, full_average, "k--", linewidth=2.5, label="Full PD average")
    ax.set_xlabel(r"Q ($\AA^{-1}$)", fontsize=15)
    ax.set_ylabel(r"$S^*(Q)$", fontsize=15)
    ax.set_ylim(bottom=0)
    ax.margins(x=0)
    ax.tick_params(axis="both", labelsize=13)
    ax.legend(bbox_to_anchor=(1.05, 1), loc="upper left", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(output_folder, f"{prefix}_curves.png"), dpi=300, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)
    return curve_df, peaks_df, report


def export_optimal_ring_xyz(df, best_group, roundness_peaks, flatness_peaks,
                            xyz_path, ring_indices_path, output_folder,
                            index_base=0):


    def best_bin(peaks, property_name):
        valid = peaks.loc[
            peaks["N_rings"].gt(0) & peaks["Relative_difference_percent"].notna()
        ]
        if valid.empty:
            raise ValueError(f"No populated {property_name} bins have finite peaks.")
        row = valid.loc[valid["Relative_difference_percent"].idxmin()]
        return int(row["bin"]), float(row["lower_edge"]), float(row["upper_edge"])

    r_bin, r_low, r_high = best_bin(roundness_peaks, "roundness")
    f_bin, f_low, f_high = best_bin(flatness_peaks, "flatness")

    subset = df.loc[_group_mask(df["atom_count"], best_group)].copy()
    for column in ("roundness", "flatness", "ring_size"):
        subset[column] = pd.to_numeric(subset[column], errors="coerce")
    subset = subset.replace([np.inf, -np.inf], np.nan)
    # Match the precise bin construction used in analyze_best_match_shape_bins:
    # bin i includes its lower edge, excludes its upper edge; final bin includes max.
    def assigned_bin(values, edges):
        return np.clip(np.searchsorted(edges, values, side="right") - 1, 0, 3) + 1

    r_edges = np.r_[roundness_peaks.sort_values("bin")["lower_edge"].to_numpy(),
                    roundness_peaks.sort_values("bin")["upper_edge"].iloc[-1]]
    f_edges = np.r_[flatness_peaks.sort_values("bin")["lower_edge"].to_numpy(),
                    flatness_peaks.sort_values("bin")["upper_edge"].iloc[-1]]
    mask = (subset["roundness"].notna() & subset["flatness"].notna() &
            subset["ring_size"].gt(0) &
            (assigned_bin(subset["roundness"].to_numpy(), r_edges) == r_bin) &
            (assigned_bin(subset["flatness"].to_numpy(), f_edges) == f_bin))
    selected = subset.loc[mask].copy()

    mapping = pd.read_csv(ring_indices_path, dtype={"ring_index": "int64", "atom_indices": "string"})
    needed = {"ring_index", "atom_indices"}
    if not needed.issubset(mapping.columns):
        raise ValueError(f"Ring mapping CSV must contain {sorted(needed)}.")
    if mapping["ring_index"].duplicated().any():
        raise ValueError("Duplicate ring_index values found in ring mapping CSV.")
    mapping = mapping.set_index("ring_index")
    atoms = read(xyz_path, index=0)
    output_dir = os.path.join(output_folder, "Optimal_Rings")
    os.makedirs(output_dir, exist_ok=True)

    records = []
    missing = []
    for ring_index, row in selected.iterrows():
        if ring_index not in mapping.index:
            missing.append(int(ring_index))
            continue
        field = mapping.at[ring_index, "atom_indices"]
        if pd.isna(field):
            raise ValueError(f"Empty atom_indices for ring {ring_index}.")
        indices = np.array([int(x) for x in str(field).replace(";", " ").split()], dtype=int) - index_base
        if len(indices) == 0 or (indices < 0).any() or (indices >= len(atoms)).any():
            raise ValueError(f"Invalid atom indices for ring {ring_index}.")
        if len(np.unique(indices)) != len(indices):
            raise ValueError(f"Repeated atom index within ring {ring_index}.")
        if len(indices) != int(row["atom_count"]):
            raise ValueError(f"Ring {ring_index}: statistics contain {int(row['atom_count'])} atoms "
                             f"but mapping contains {len(indices)}.")
        ring_atoms = atoms[indices]
        filename = f"ring_{int(ring_index):07d}.xyz"
        write(os.path.join(output_dir, filename), ring_atoms, format="xyz",
              comment=f"ring_index={ring_index} roundness={row['roundness']:.8g} "
                      f"flatness={row['flatness']:.8g} ring_size={row['ring_size']:.8g}")
        records.append({
            "ring_index": int(ring_index), "filename": filename,
            "atom_count": int(row["atom_count"]), "ring_size": row["ring_size"],
            "roundness": row["roundness"], "flatness": row["flatness"],
            "birth_scale": row.get("birth_scale", np.nan),
            "death_scale": row.get("death_scale", np.nan)
        })

    manifest = pd.DataFrame(records, columns=["ring_index", "filename", "atom_count",
        "ring_size", "roundness", "flatness", "birth_scale", "death_scale"])
    manifest.to_csv(os.path.join(output_dir, "selected_rings.txt"), sep="\t", index=False)
    with open(os.path.join(output_dir, "selection_summary.txt"), "w", encoding="utf-8") as handle:
        handle.write(f"Best ring-count group: {best_group}\n")
        handle.write(f"Best roundness bin: {r_bin} [{r_low:.8g}, {r_high:.8g}]\n")
        handle.write(f"Best flatness bin: {f_bin} [{f_low:.8g}, {f_high:.8g}]\n")
        handle.write("Selection: intersection of both optimal bins\n")
        handle.write(f"Selected rings: {len(selected)}\n")
        handle.write(f"XYZ files written: {len(records)}\n")
        handle.write(f"Missing index mappings: {len(missing)}\n")
        if missing:
            handle.write("Missing ring indices: " + ", ".join(map(str, missing)) + "\n")
    print(f"Optimal shape bins: roundness {r_bin}, flatness {f_bin}.")
    print(f"Selected {len(selected)} rings; exported {len(records)} XYZ files to {output_dir}")
    if missing:
        print(f"WARNING: {len(missing)} selected rings missing atom-index mappings; see selection_summary.txt")
    return manifest


def create_optimal_rings_viewer(full_xyz_text, structure_atoms, ring_boundaries,
                                output_html, ring_color="green", ring_radius=0.2,
                                atom_opacity=0.35, atom_scale=0.3,
                                show_axes=True, axis_length=5.0, axis_radius=0.12,
                                viewer_width=1000, viewer_height=750,
                                background_color="white", open_browser=True):

    if not ring_boundaries:
        print("No successful stable-volume boundaries to visualize; skipping HTML.")
        return None

    view = py3Dmol.view(width=viewer_width, height=viewer_height)
    view.addModel(full_xyz_text, "xyz")
    view.setStyle({"stick": {"colorscheme": "default", "opacity": atom_opacity}})
    view.addStyle({"sphere": {"scale": atom_scale, "opacity": atom_opacity}})

    for boundary in ring_boundaries:
        py3dmolhelper.add_edges(view, boundary, ring_color, ring_radius)

    if show_axes:
        origin = structure_atoms.get_positions().min(axis=0)
        for label, direction, color in [
            ("X", [1, 0, 0], "red"),
            ("Y", [0, 1, 0], "green"),
            ("Z", [0, 0, 1], "blue")
        ]:
            endpoint = origin + axis_length * np.asarray(direction)
            start = dict(zip(("x", "y", "z"), map(float, origin)))
            end = dict(zip(("x", "y", "z"), map(float, endpoint)))
            view.addArrow({"start": start, "end": end,
                           "color": color, "radius": axis_radius})
            view.addLabel(label, {"position": end, "fontColor": color,
                                  "backgroundOpacity": 0, "fontSize": 18})

    view.setBackgroundColor(background_color)
    view.zoomTo()
    html = view._make_html()
    viewer_id = f"viewer_{view.uniqueid}"
    container_id = f"3dmolviewer_{view.uniqueid}"
    render_call = f"{viewer_id}.render();"
    if render_call not in html:
        raise RuntimeError("Could not locate the 3Dmol viewer initialization in HTML.")
    html = html.replace(render_call,
                        render_call + f"\nwindow.ringViewer={viewer_id};"
                        + f"\nwindow.ringBaseView={viewer_id}.getView().slice();", 1)

    controls = """
<div style="font-family:Arial;padding:15px;">
  <h3>Ring Visualization Controls</h3>
  <div>X rotation: <input type="range" id="rotX" min="-180" max="180" value="0" oninput="updateRotation()"> <span id="valX">0</span>°</div>
  <div>Y rotation: <input type="range" id="rotY" min="-180" max="180" value="0" oninput="updateRotation()"> <span id="valY">0</span>°</div>
  <div>Z rotation: <input type="range" id="rotZ" min="-180" max="180" value="0" oninput="updateRotation()"> <span id="valZ">0</span>°</div>
  <p><button onclick="resetRotation()">Reset rotation</button></p>
  <hr>
  <label>PNG resolution: </label>
  <select id="resolution">
    <option value="1">1000 x 750</option>
    <option value="2">2000 x 1500</option>
    <option value="3">3000 x 2250</option>
  </select>
  <button onclick="savePNG()">Save PNG</button>
  <p id="status"></p>
</div>
""".replace("1000 x 750", f"{viewer_width} x {viewer_height}") \
   .replace("2000 x 1500", f"{viewer_width * 2} x {viewer_height * 2}") \
   .replace("3000 x 2250", f"{viewer_width * 3} x {viewer_height * 3}")

    javascript = r"""
<script>
function getViewer() {
    if (!window.ringViewer) {
        document.getElementById("status").textContent = "3D viewer has not finished loading.";
        return null;
    }
    return window.ringViewer;
}
function updateRotation() {
    const viewer = getViewer();
    if (!viewer) return;
    const x = Number(document.getElementById("rotX").value);
    const y = Number(document.getElementById("rotY").value);
    const z = Number(document.getElementById("rotZ").value);
    document.getElementById("valX").textContent = x;
    document.getElementById("valY").textContent = y;
    document.getElementById("valZ").textContent = z;
    viewer.setView(window.ringBaseView.slice());
    viewer.rotate(x, "x");
    viewer.rotate(y, "y");
    viewer.rotate(z, "z");
    viewer.render();
}
function resetRotation() {
    for (const axis of ["X", "Y", "Z"]) {
        document.getElementById("rot" + axis).value = 0;
    }
    updateRotation();
}
function savePNG() {
    const viewer = getViewer();
    if (!viewer) return;
    const container = document.getElementById("VIEWER_CONTAINER_ID");
    const scale = Number(document.getElementById("resolution").value);
    const oldWidth = container.style.width;
    const oldHeight = container.style.height;
    const oldView = viewer.getView().slice();
    const status = document.getElementById("status");
    try {
        container.style.width = (VIEWER_WIDTH * scale) + "px";
        container.style.height = (VIEWER_HEIGHT * scale) + "px";
        viewer.resize();
        viewer.setView(oldView);
        viewer.render();
        requestAnimationFrame(function() {
            try {
                const link = document.createElement("a");
                link.href = viewer.pngURI();
                link.download = "ring_projection.png";
                document.body.appendChild(link);
                link.click();
                link.remove();
                status.textContent = "PNG export requested.";
            } catch (error) {
                status.textContent = "Export failed: " + error.message;
            } finally {
                container.style.width = oldWidth;
                container.style.height = oldHeight;
                viewer.resize();
                viewer.setView(oldView);
                viewer.render();
            }
        });
    } catch (error) {
        container.style.width = oldWidth;
        container.style.height = oldHeight;
        viewer.resize();
        viewer.setView(oldView);
        viewer.render();
        status.textContent = "Export failed: " + error.message;
    }
}
</script>
""".replace("VIEWER_CONTAINER_ID", container_id) \
   .replace("VIEWER_WIDTH", str(viewer_width)) \
   .replace("VIEWER_HEIGHT", str(viewer_height))

    complete_html = ("<!DOCTYPE html>\n<html>\n<head><meta charset='UTF-8'>"
                     "<title>Optimal Ring Visualization</title></head>\n<body>\n"
                     + controls + html + javascript + "\n</body>\n</html>")
    output_html = os.path.abspath(output_html)
    os.makedirs(os.path.dirname(output_html), exist_ok=True)
    with open(output_html, "w", encoding="utf-8") as f:
        f.write(complete_html)
    print(f"Saved exact-boundary viewer ({len(ring_boundaries)} rings): {output_html}")
    if open_browser:
        webbrowser.open(Path(output_html).as_uri())
    return output_html


def export_optimal_ring_xyz_from_h5(df, best_group, roundness_peaks, flatness_peaks,
                                    h5_path, folder, output_folder,
                                    pdgm_filename=None, xyz_filename=None,
                                    stable_threshold=0.01, match_tolerance=1e-6,
                                    create_viewer=True, open_viewer=True,
                                    ring_color="green", ring_radius=0.2,
                                    atom_opacity=0.35, atom_scale=0.3,
                                    show_axes=True, axis_length=5.0, axis_radius=0.12,
                                    viewer_width=1000, viewer_height=750):

    def choose_best_bin(peaks):
        rows = peaks.loc[peaks["N_rings"].gt(0) & peaks["Relative_difference_percent"].notna()]
        if rows.empty:
            raise ValueError("No populated shape bin has a finite FSDP peak.")
        row = rows.loc[rows["Relative_difference_percent"].idxmin()]
        return int(row["bin"])

    def get_edges(peaks):
        ordered = peaks.sort_values("bin")
        return np.r_[ordered["lower_edge"].to_numpy(dtype=float),
                     ordered["upper_edge"].iloc[-1]]

    def locate_asset(h5, selected_folder, suffix, specified_name=None):
        group = h5[selected_folder]
        if specified_name is not None:
            name = specified_name.strip("/")
            candidate = f"{selected_folder}/{name}"
            if candidate not in h5 or not isinstance(h5[candidate], h5py.Dataset):
                raise KeyError(f"Missing requested {suffix} file: {candidate}")
            return candidate
        matches = [f"{selected_folder}/{name}" for name, obj in group.items()
                   if isinstance(obj, h5py.Dataset) and name.lower().endswith(suffix)]
        if len(matches) != 1:
            raise ValueError(f"Expected one {suffix} file directly in {selected_folder}, "
                             f"found {len(matches)}: {matches}. Specify its filename explicitly.")
        return matches[0]

    folder = folder.strip("/").replace("\\", "/")
    selected = df.loc[_group_mask(df["atom_count"], best_group)].copy()
    for key in ("atom_count", "ring_size", "flatness", "roundness", "birth_scale", "death_scale"):
        selected[key] = pd.to_numeric(selected[key], errors="coerce")
    selected = selected.replace([np.inf, -np.inf], np.nan).dropna(
        subset=["atom_count", "ring_size", "flatness", "roundness", "birth_scale", "death_scale"])
    selected = selected[selected["ring_size"] > 0]

    r_edges = get_edges(roundness_peaks)
    f_edges = get_edges(flatness_peaks)
    r_bin = choose_best_bin(roundness_peaks)
    f_bin = choose_best_bin(flatness_peaks)

    r_assignment = np.clip(np.searchsorted(r_edges, selected["roundness"], side="right") - 1, 0, 3) + 1
    f_assignment = np.clip(np.searchsorted(f_edges, selected["flatness"], side="right") - 1, 0, 3) + 1
    selected = selected.loc[(r_assignment == r_bin) & (f_assignment == f_bin)]

    output_dir = os.path.join(output_folder, "Optimal_Rings")
    os.makedirs(output_dir, exist_ok=True)

    with h5py.File(h5_path, "r") as h5:
        if folder not in h5 or not isinstance(h5[folder], h5py.Group):
            raise KeyError(f"HDF5 group not found: {folder}")
        pdgm_path = locate_asset(h5, folder, ".pdgm", pdgm_filename)
        xyz_path = locate_asset(h5, folder, ".xyz", xyz_filename)
        pdgm_raw = h5[pdgm_path][:].tobytes()
        xyz_raw = h5[xyz_path][:].tobytes()

    records = []
    errors = []
    boundaries = []
    viewer_path = None

    with tempfile.TemporaryDirectory(prefix="fsdp_homcloud_", ignore_cleanup_errors=True) as temp_dir:
        local_pdgm = os.path.join(temp_dir, "diagram.pdgm")
        local_xyz = os.path.join(temp_dir, "structure.xyz")
        with open(local_pdgm, "wb") as handle:
            handle.write(pdgm_raw)
        with open(local_xyz, "wb") as handle:
            handle.write(xyz_raw)

        atoms = read(local_xyz, index=0)
        pdlist = hc.PDList(local_pdgm)
        pd1 = pdlist.dth_diagram(1)
        birth_array = np.asarray(pd1.births, dtype=float)
        death_array = np.asarray(pd1.deaths, dtype=float)

        for ring_index, row in selected.iterrows():
            b, d = float(row["birth_scale"]), float(row["death_scale"])
            distances = np.hypot(birth_array - b, death_array - d)
            nearest = float(distances.min())
            candidates = np.flatnonzero(np.isclose(distances, nearest, rtol=0, atol=1e-12))
            permissible = match_tolerance * max(1.0, abs(b), abs(d))
            if nearest > permissible or len(candidates) != 1:
                errors.append({"ring_index": int(ring_index), "reason": "missing_or_ambiguous_pd_pair",
                               "nearest_distance": nearest, "n_candidates": len(candidates)})
                continue

            try:
                pair = pd1.pair(int(candidates[0]))
                volume = pair.stable_volume(threshold=stable_threshold)
                atom_ids = np.asarray(volume.boundary_points("vertex_indexes"), dtype=int).ravel()
                atom_ids = np.unique(atom_ids)
                if not len(atom_ids) or np.any(atom_ids < 0) or np.any(atom_ids >= len(atoms)):
                    raise ValueError("Invalid boundary atom indices")
                if len(atom_ids) != int(row["atom_count"]):
                    raise ValueError(f"Ring atom count mismatch: stats={int(row['atom_count'])}, "
                                     f"stable boundary={len(atom_ids)}")
                filename = f"ring_{int(ring_index):07d}.xyz"
                # Use ASE's structure atom symbols rather than guessing labels.
                write(os.path.join(output_dir, filename), atoms[atom_ids], format="xyz")
                # The exact PH boundary is still available here. Keep it for
                # drawing in py3Dmol, rather than guessing bonds from XYZ.
                if create_viewer:
                    boundaries.append(volume.boundary())
                records.append({"ring_index": int(ring_index), "filename": filename,
                                "atom_count": int(row["atom_count"]), "ring_size": row["ring_size"],
                                "flatness": row["flatness"], "roundness": row["roundness"],
                                "birth_scale": b, "death_scale": d})
            except Exception as exc:
                errors.append({"ring_index": int(ring_index), "reason": str(exc),
                               "nearest_distance": nearest, "n_candidates": len(candidates)})

        if create_viewer and boundaries:
            # Build while the diagram/volume objects are still alive.
            try:
                with open(local_xyz, "r", encoding="utf-8") as f:
                    xyz_text = f.read()
                viewer_path = create_optimal_rings_viewer(
                    xyz_text, atoms, boundaries,
                    os.path.join(output_dir, "rings_visualization.html"),
                    ring_color=ring_color, ring_radius=ring_radius,
                    atom_opacity=atom_opacity, atom_scale=atom_scale,
                    show_axes=show_axes, axis_length=axis_length, axis_radius=axis_radius,
                    viewer_width=viewer_width, viewer_height=viewer_height,
                    open_browser=open_viewer
                )
            except Exception as exc:
                errors.append({"ring_index": -1, "reason": f"Viewer creation failed: {exc}",
                               "nearest_distance": np.nan, "n_candidates": 0})
                print(f"WARNING: Could not create viewer: {exc}")

        del pd1
        close = getattr(pdlist, "close", None)
        if callable(close):
            close()
        del pdlist

    manifest = pd.DataFrame(records, columns=["ring_index", "filename", "atom_count", "ring_size",
                                               "flatness", "roundness", "birth_scale", "death_scale"])
    manifest.to_csv(os.path.join(output_dir, "selected_rings.txt"), sep="\t", index=False)
    pd.DataFrame(errors, columns=["ring_index", "reason", "nearest_distance", "n_candidates"]).to_csv(
        os.path.join(output_dir, "failed_rings.txt"), sep="\t", index=False)
    with open(os.path.join(output_dir, "selection_summary.txt"), "w", encoding="utf-8") as handle:
        handle.write(f"HDF5 PDGM: {pdgm_path}\nHDF5 XYZ: {xyz_path}\n")
        handle.write(f"Best ring group: {best_group}\n")
        handle.write(f"Roundness bin: {r_bin}, edges: {r_edges[r_bin-1]:.8g} to {r_edges[r_bin]:.8g}\n")
        handle.write(f"Flatness bin: {f_bin}, edges: {f_edges[f_bin-1]:.8g} to {f_edges[f_bin]:.8g}\n")
        handle.write(f"Stable volume threshold: {stable_threshold}\n")
        handle.write(f"Selected rings: {len(selected)}\nXYZ files written: {len(records)}\n")
        handle.write(f"Failed or ambiguous rings: {len(errors)}\n")
        handle.write(f"Viewer HTML: {viewer_path or 'not created'}\n")
        handle.write("NOTE: XYZ coordinates are extracted as stored; periodic rings may need unwrapping.\n")
    print(f"Optimal shape selection: {len(selected)} rings; exported {len(records)} XYZ files; "
          f"{len(errors)} failures. See {output_dir}")
    return manifest


def analyze_fsdp_from_h5(h5_path, folder, output_folder, sigma=0.05, n_q=500,
                         include_three_membered=True, show=True, shape_binning="equal_width",
                         structure_xyz=None, ring_indices_csv=None, atom_index_base=0,
                         export_xyz_from_h5=False, pdgm_filename=None, xyz_filename=None,
                         stable_threshold=0.01, match_tolerance=1e-6,
                         create_viewer=True, open_viewer=True,
                         ring_color="green", ring_radius=0.2,
                         atom_opacity=0.35, atom_scale=0.3,
                         show_axes=True, axis_length=5.0, axis_radius=0.12,
                         viewer_width=1000, viewer_height=750):

    folder = folder.strip("/").replace("\\", "/")
    dataset_path = f"{folder}/Persistent_island_ring_stats.txt"
    columns = ["atom_count", "ring_size", "flatness", "roundness",
               "pair_type", "birth_scale", "death_scale"]

    with h5py.File(h5_path, "r") as h5:
        if dataset_path not in h5:
            raise KeyError(f"Dataset not found in HDF5: {dataset_path}")
        raw = h5[dataset_path][:].tobytes()

    df = pd.read_csv(io.BytesIO(raw), sep=",", header=None, names=columns, comment="#")
    for col in ("atom_count", "ring_size", "roundness", "flatness"):
        df[col] = pd.to_numeric(df[col], errors="coerce")

    folder_label = folder.replace("/", "_").replace(" ", "_")
    target_output = os.path.join(output_folder, folder_label)
    print(f"FSDP source: {dataset_path} (full persistence diagram)")
    print(f"Output directory: {target_output}")

    # Keep the original full-PD calculation and all original output files.
    result = analyze_fsdp(df, target_output, sigma=sigma, n_q=n_q,
                          include_three_membered=include_three_membered,
                          show=show)

    # Best matching ring-size population is identified by its peak proximity
    # to the FULL diagram's average curve.
    full_curves, peaks_df, _ = result
    reference_Q = full_curves["Q"].to_numpy(dtype=float)
    reference_curve = full_curves["average"].to_numpy(dtype=float)
    reference_peak = float(reference_Q[np.argmax(reference_curve)])
    best_group = str(peaks_df.loc[peaks_df["Relative_difference_percent"].idxmin(), "Group"])
    print(f"\nShape-resolved FSDP analysis: original best-matching ring group = {best_group}")

    shape_peaks = {}
    for property_name in ("roundness", "flatness"):
        _, shape_peaks[property_name], _ = analyze_best_match_shape_bins(
            df, best_group, target_output, property_name,
            reference_Q=reference_Q, reference_curve=reference_curve, reference_peak=reference_peak,
            sigma=sigma, n_bins=4, binning=shape_binning, show=show)

    if export_xyz_from_h5:
        if structure_xyz is not None or ring_indices_csv is not None:
            raise ValueError("Choose either export_xyz_from_h5=True or external XYZ/index CSV files.")
        export_optimal_ring_xyz_from_h5(
            df, best_group, shape_peaks["roundness"], shape_peaks["flatness"],
            h5_path=h5_path, folder=folder, output_folder=target_output,
            pdgm_filename=pdgm_filename, xyz_filename=xyz_filename,
            stable_threshold=stable_threshold, match_tolerance=match_tolerance,
            create_viewer=create_viewer, open_viewer=open_viewer,
            ring_color=ring_color, ring_radius=ring_radius,
            atom_opacity=atom_opacity, atom_scale=atom_scale,
            show_axes=show_axes, axis_length=axis_length, axis_radius=axis_radius,
            viewer_width=viewer_width, viewer_height=viewer_height)

    if (structure_xyz is None) != (ring_indices_csv is None):
        raise ValueError("Provide both structure_xyz and ring_indices_csv for XYZ export.")
    if structure_xyz is not None:
        export_optimal_ring_xyz(
            df, best_group, shape_peaks["roundness"], shape_peaks["flatness"],
            xyz_path=structure_xyz, ring_indices_path=ring_indices_csv,
            output_folder=target_output, index_base=atom_index_base)
    return result


if __name__ == "__main__":
    # Example; change to your real paths.
    h5_path = r"D:\Ring_Statistics.h5"
    output_folder = r"D:\Ring_Analysis"
    folder = "25kbar"  # Or "22d5kbar/p1_actual_suffix"
    analyze_fsdp_from_h5(h5_path, folder, output_folder)

