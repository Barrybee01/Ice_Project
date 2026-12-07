import os
import glob
import csv
import re
import shutil
import webbrowser
from pathlib import Path
import h5py
import numpy as np
from scipy.spatial import cKDTree
from Individual_Ring_Viewer import read_xyz, visualize_individual_rings


def _find_structure_asset(h5, folder, xyz_filename=None):
    folder = folder.strip('/').replace('\\', '/')
    if folder not in h5 or not isinstance(h5[folder], h5py.Group):
        raise KeyError(f'HDF5 group not found: {folder}')
    group = h5[folder]
    if xyz_filename is not None:
        key = f'{folder}/{xyz_filename}'
        if key not in h5 or not isinstance(h5[key], h5py.Dataset):
            raise KeyError(f'Structure XYZ missing in HDF5: {key}')
        return key
    files = [f'{folder}/{name}' for name, obj in group.items()
             if isinstance(obj, h5py.Dataset) and name.lower().endswith('.xyz')]
    if len(files) != 1:
        raise ValueError(f'Expected exactly one XYZ in {folder}; found {len(files)}: {files}. '
                         'Set xyz_filename explicitly.')
    return files[0]


def _match_ring_atoms(ring, structure, tolerance):
    """Map each ring XYZ row to one *unique* full-cell atom index."""
    full_xyz = np.asarray([a['xyz'] for a in structure], dtype=float)
    full_el = np.asarray([a['element'] for a in structure])
    result, used = [], set()
    for row, a in enumerate(ring, start=1):
        candidates = np.flatnonzero(full_el == a['element'])
        if not len(candidates):
            raise ValueError(f'No {a["element"]} atoms in full structure')
        # KDTree within each element, for performance with larger structures.
        # Created lazily once per ring; no PH recalculation involved.
        if row == 1:
            trees = {el: (ids, cKDTree(full_xyz[ids])) for el in set(full_el)
                     for ids in [np.flatnonzero(full_el == el)]}
        ids, tree = trees[a['element']]
        local = tree.query_ball_point(a['xyz'], r=tolerance)
        if len(local) != 1:
            raise ValueError(f'Ring atom row {row} ({a["element"]}) matched {len(local)} '
                             f'full-cell atoms within {tolerance:g} A; unique match required')
        idx = int(ids[local[0]])
        if idx in used:
            raise ValueError(f'Duplicate full-cell atom {idx} in ring XYZ')
        used.add(idx)
        result.append(idx)
    return result


def _water_owners(structure, cutoff):
    """Assign each H to its nearest O under NON-PERIODIC XYZ coordinates."""
    xyz = np.asarray([a['xyz'] for a in structure], dtype=float)
    species = np.asarray([a['element'] for a in structure])
    oxygens = np.flatnonzero(species == 'O')
    hydrogens = np.flatnonzero(species == 'H')
    if not len(oxygens) or not len(hydrogens):
        raise ValueError('Full structure needs both O and H atoms')
    tree = cKDTree(xyz[oxygens])
    distances, idx = tree.query(xyz[hydrogens], k=1)
    owners = {int(h): int(oxygens[j]) for h, d, j in zip(hydrogens, distances, idx)
              if np.isfinite(d) and d <= cutoff}
    members = {int(o): [] for o in oxygens}
    for h, o in owners.items():
        members[o].append(h)
    for group in members.values():
        group.sort()
    return owners, members


def _expand(ids, structure, owners, members):
    elements = [a['element'] for a in structure]
    water_oxygens = set()
    for atom_id in ids:
        if elements[atom_id] == 'O':
            water_oxygens.add(atom_id)
        elif elements[atom_id] == 'H':
            if atom_id not in owners:
                raise ValueError(f'H {atom_id} has no O within cutoff')
            water_oxygens.add(owners[atom_id])
        else:
            raise ValueError(f'Boundary contains non-water atom {atom_id}')
    groups = {}
    for oxygen in sorted(water_oxygens):
        h = members[oxygen]
        if len(h) != 2:
            raise ValueError(f'Oxygen {oxygen} has {len(h)} hydrogens within cutoff, expected 2')
        groups[oxygen] = [oxygen, *h]
    ring_set = set(ids)
    added = [idx for group in groups.values() for idx in group if idx not in ring_set]
    return ids + added, groups, ring_set


def _write_xyz(path, atoms, indices, description):
    with open(path, 'w', encoding='utf-8') as f:
        f.write(f'{len(indices)}\n{description}\n')
        for i in indices:
            a = atoms[i]
            x, y, z = a['xyz']
            f.write(f'{a["element"]} {x:.10f} {y:.10f} {z:.10f}\n')


def prepare_existing_ring_viewers(h5_path, folder, output_folder,
                                  xyz_filename=None, selected_ring_files=None,
                                  oh_cutoff=1.15, match_tolerance=1e-3,
                                  generate_html=True, open_browser=True,
                                  ring_color='green', ring_radius=0.2,
                                  atom_opacity=0.35, atom_scale=0.3,
                                  show_axes=True, axis_length=5.0, axis_radius=0.12,
                                  viewer_width=1000, viewer_height=750):
    """Use existing ring XYZs, generate complete-H2O XYZs, atom roles and HTML.

    output_folder: the ROOT results folder, matching analyze_fsdp_from_h5.
    The original selected ring files are NEVER changed.
    Returns a dictionary of paths and success/failure counts.
    """
    label = folder.strip('/').replace('\\', '/').replace('/', '_')
    rings_dir = os.path.join(output_folder, label, 'Optimal_Rings')
    if not os.path.isdir(rings_dir):
        raise FileNotFoundError(f'Existing Optimal_Rings folder not found: {rings_dir}')
    if selected_ring_files is None:
        ring_paths = sorted(glob.glob(os.path.join(rings_dir, 'ring_*.xyz')))
    else:
        ring_paths = [os.path.join(rings_dir, os.path.basename(str(p))) for p in selected_ring_files]
    if not ring_paths:
        raise FileNotFoundError(f'No existing ring_*.xyz files found in {rings_dir}')

    with h5py.File(h5_path, 'r') as h5:
        key = _find_structure_asset(h5, folder, xyz_filename)
        raw = h5[key][()].tobytes()
    full_path = os.path.join(rings_dir, 'structure_full.xyz')
    # This writes a NEW full-cell copy, without touching the selected ring files.
    with open(full_path, 'wb') as f:
        f.write(raw)
    structure = read_xyz(full_path)
    owners, members = _water_owners(structure, oh_cutoff)
    mol_dir = os.path.join(rings_dir, 'Complete_Molecules')
    os.makedirs(mol_dir, exist_ok=True)

    successful, failed = [], []
    for path in ring_paths:
        stem = Path(path).stem
        try:
            if not os.path.isfile(path):
                raise FileNotFoundError(path)
            ring = read_xyz(path)
            indices = _match_ring_atoms(ring, structure, match_tolerance)
            expanded, groups, ring_ids = _expand(indices, structure, owners, members)
            xyz_out = os.path.join(mol_dir, f'{stem}_full_molecules.xyz')
            roles_out = os.path.join(mol_dir, f'{stem}_atom_roles.txt')
            _write_xyz(xyz_out, structure, expanded, f'complete H2O molecules; original ring {stem}')
            with open(roles_out, 'w', newline='', encoding='utf-8') as f:
                writer = csv.DictWriter(f, fieldnames=[
                    'xyz_row_1based', 'original_atom_index_0based', 'element',
                    'is_ring_boundary', 'molecule_oxygen_index_0based'], delimiter='\t')
                writer.writeheader()
                for row, atom_id in enumerate(expanded, start=1):
                    writer.writerow({
                        'xyz_row_1based': row,
                        'original_atom_index_0based': atom_id,
                        'element': structure[atom_id]['element'],
                        'is_ring_boundary': int(atom_id in ring_ids),
                        'molecule_oxygen_index_0based': atom_id if structure[atom_id]['element'] == 'O' else owners[atom_id]
                    })
            successful.append((stem, os.path.basename(path), len(indices), len(groups), len(expanded)))
            print(f'{stem}: {len(indices)} original ring atoms -> {len(groups)} complete water molecules ({len(expanded)} atoms)')
        except Exception as exc:
            failed.append((stem, str(exc)))
            print(f'SKIPPED {stem}: {exc}')

    manifest = os.path.join(mol_dir, 'expanded_rings.txt')
    with open(manifest, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f, delimiter='\t')
        writer.writerow(['ring', 'source_xyz', 'n_ring_atoms', 'n_molecules', 'n_expanded_atoms'])
        writer.writerows(successful)
    with open(os.path.join(mol_dir, 'failed_expansions.txt'), 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f, delimiter='\t')
        writer.writerow(['ring', 'reason'])
        writer.writerows(failed)

    if not successful:
        raise RuntimeError(f'No ring molecules reconstructed; see {mol_dir}/failed_expansions.txt')

    htmls = []
    if generate_html:
        # The existing viewer reads the generated XYZ and atom-role files.
        # If ring_<id>_edges.json exists, it renders the EXACT saved HomCloud edges.
        htmls = visualize_individual_rings(
            full_xyz_file=full_path, rings_folder=rings_dir,
            selected_ring_files=[name for _, name, *_ in successful],
            oh_cutoff=oh_cutoff, coordinate_tolerance=match_tolerance,
            ring_color=ring_color, ring_radius=ring_radius,
            atom_opacity=atom_opacity, atom_scale=atom_scale,
            show_axes=show_axes, axis_length=axis_length,
            axis_radius=axis_radius, viewer_width=viewer_width,
            viewer_height=viewer_height, open_browser=open_browser)
    print(f'Structure: {key}\nOriginal rings preserved: {rings_dir}\n'
          f'Expanded: {len(successful)}, failed: {len(failed)}, HTML: {len(htmls)}')
    return {'rings_folder': rings_dir, 'full_xyz_file': full_path,
            'molecules_folder': mol_dir, 'html_files': htmls,
            'successful': len(successful), 'failed': len(failed)}


if __name__ == '__main__':
    H5_FILE = r'E:\PhD project\Amorphous ice calculations\1h to HDA to VHDA final ring stats\VHDA ice ring stats\0-35kbar_compression_ring_stats.h5'
    OUTPUT_FOLDER = r'E:\PhD project\Amorphous ice calculations\1h to HDA to VHDA final ring stats\VHDA ice ring stats'
    FOLDER = '22d5kbar/p3_4895000fs'
    SELECTED_RINGS = ['ring_0000024.xyz']  # None to process ALL existing ring XYZs.
    prepare_existing_ring_viewers(H5_FILE, FOLDER, OUTPUT_FOLDER,selected_ring_files=SELECTED_RINGS,oh_cutoff=1.15, open_browser=True)
