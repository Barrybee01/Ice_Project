import csv
import glob
import html
import json
import math
import os
import re
import webbrowser
from pathlib import Path

def read_xyz(path):
    with open(path, "r", encoding="utf-8-sig") as handle:
        lines = handle.readlines()
    if len(lines) < 2:
        raise ValueError(f"Invalid XYZ file: {path}")
    try:
        n = int(lines[0].strip())
    except ValueError as exc:
        raise ValueError(f"Expected a standard XYZ atom count in {path}") from exc
    if len(lines) < 2 + n:
        raise ValueError(f"Incomplete XYZ file: {path}: expected {n} atoms")
    atoms = []
    for i, line in enumerate(lines[2:2 + n]):
        parts = line.split()
        if len(parts) < 4:
            raise ValueError(f"Malformed XYZ atom row {i + 1} in {path}")
        atoms.append({"element": parts[0].capitalize(),
                      "xyz": [float(v) for v in parts[1:4]]})
    return atoms


def xyz_text(atoms, comment="Generated for individual PH ring visualization"):
    return "\n".join([str(len(atoms)), comment] + [
        f"{a['element']} {a['xyz'][0]:.10f} {a['xyz'][1]:.10f} {a['xyz'][2]:.10f}"
        for a in atoms
    ]) + "\n"


def distance(a, b):
    return math.dist(a, b)


def read_roles(path, expanded, full_atoms, coordinate_tolerance):
    with open(path, "r", newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file, delimiter="\t")
        roles = list(reader)
    expected = {"xyz_row_1based", "original_atom_index_0based", "is_ring_boundary",
                "molecule_oxygen_index_0based"}
    if not roles or not expected.issubset(roles[0]):
        raise ValueError(f"Missing required role-file columns: {path}")
    if len(roles) != len(expanded):
        raise ValueError(f"Role / XYZ row-count mismatch: {path}")
    records = []
    original_ids = set()
    for i, (role, atom) in enumerate(zip(roles, expanded)):
        row = int(role["xyz_row_1based"])
        original_id = int(role["original_atom_index_0based"])
        oxygen = int(role["molecule_oxygen_index_0based"])
        ring = int(role["is_ring_boundary"]) == 1
        if row != i + 1 or not (0 <= original_id < len(full_atoms)):
            raise ValueError(f"Invalid role row/original atom index in {path}: row {row}")
        if not (0 <= oxygen < len(full_atoms)) or full_atoms[oxygen]["element"] != "O":
            raise ValueError(f"Invalid molecule oxygen in {path}: row {row}")
        source = full_atoms[original_id]
        if atom["element"] != source["element"]:
            raise ValueError(f"Element mismatch in {path}: row {row}")
        if distance(atom["xyz"], source["xyz"]) > coordinate_tolerance:
            raise ValueError(f"Coordinate mismatch between ring XYZ and original full structure: row {row}")
        if original_id in original_ids:
            raise ValueError(f"Duplicate original atom index {original_id} in {path}")
        original_ids.add(original_id)
        records.append({"element": atom["element"], "xyz": atom["xyz"],
                        "original_index": original_id, "oxygen_index": oxygen,
                        "ring": ring})
    return records


def read_boundary_edges(path):
    if not os.path.isfile(path):
        return None
    with open(path, "r", encoding="utf-8") as file:
        data = json.load(file)
    if isinstance(data, dict):
        data = data.get("edges", data.get("boundary_edges"))
    if not isinstance(data, list):
        raise ValueError(f"Expected a list of boundary edges in {path}")
    for edge in data:
        if (not isinstance(edge, list) or len(edge) != 2 or
                any(not isinstance(p, list) or len(p) != 3 for p in edge)):
            raise ValueError(f"Malformed boundary edge in {path}")
    return data


def build_molecule_bonds(records, oh_cutoff):
    # ONLY the mapping written by the FSDP exporter determines O-H ownership.
    by_id = {a["original_index"]: a for a in records}
    bonds = []
    warnings = []
    for atom in records:
        if atom["element"] != "H":
            continue
        oxygen = by_id.get(atom["oxygen_index"])
        if oxygen is None or oxygen["element"] != "O":
            warnings.append(f"No parent oxygen for H index {atom['original_index']}")
            continue
        bond_length = distance(atom["xyz"], oxygen["xyz"])
        if bond_length <= oh_cutoff:
            bonds.append([oxygen["xyz"], atom["xyz"]])
        else:
            warnings.append(f"O-H bond across periodic boundary or too long: {bond_length:.3f} A; "
                            f"O={atom['oxygen_index']} H={atom['original_index']}")
    return bonds, warnings


def _js_json(data):
    # Avoid closing script tags if data contains unusual text.
    return json.dumps(data, ensure_ascii=False).replace("<", "\\u003c")


def make_html(title, full_atoms, records, bonds, edges, warnings,
              width, height, ring_color, ring_radius, atom_opacity, atom_scale,
              show_axes, axis_length, axis_radius, background_color):
    full_xyz = xyz_text(full_atoms)
    expanded_xyz = xyz_text(records)
    ring_atoms = [a for a in records if a["ring"]]
    if not ring_atoms:
        raise ValueError("The role file contains no boundary atoms")
    origin = [min(a["xyz"][j] for a in full_atoms) for j in range(3)]
    payload = {"fullXYZ": full_xyz, "expandedXYZ": expanded_xyz,
               "boundaryAtoms": ring_atoms, "moleculeAtoms": [a for a in records if not a["ring"]],
               "bonds": bonds, "edges": edges or [], "origin": origin,
               "warnings": warnings, "ringColor": ring_color, "ringRadius": ring_radius,
               "opacity": atom_opacity, "atomScale": atom_scale,
               "showAxes": show_axes, "axisLength": axis_length,
               "axisRadius": axis_radius, "background": background_color,
               "width": width, "height": height}
    safe_title = html.escape(title, quote=True)
    template = r'''<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>__TITLE__</title>
<script src="https://3Dmol.org/build/3Dmol-min.js"></script>
<style>
 body{font:14px Arial,sans-serif;margin:16px;background:#fafafa;color:#202329}
 .toolbar{display:flex;flex-wrap:wrap;align-items:center;gap:13px;margin-bottom:12px}
 .toolbar label{white-space:nowrap}.toolbar input[type=range]{width:125px;vertical-align:middle}
 button,select{padding:5px 9px} #viewer{width:__WIDTH__px;height:__HEIGHT__px;background:white;border:1px solid #ddd;position:relative;max-width:100%}
 #status{font-size:12px;color:#555;margin:10px 0}.legend{margin:8px 0;color:#444}
</style></head><body>
<h3>__TITLE__</h3>
<div class="toolbar">
<label><input type="checkbox" id="full" checked onchange="changeStructure()">Full cell</label>
<label>X <input type="range" id="rx" min="-180" max="180" value="0" oninput="rotateView()"><span id="vx">0</span>°</label>
<label>Y <input type="range" id="ry" min="-180" max="180" value="0" oninput="rotateView()"><span id="vy">0</span>°</label>
<label>Z <input type="range" id="rz" min="-180" max="180" value="0" oninput="rotateView()"><span id="vz">0</span>°</label>
<button onclick="resetView()">Reset rotation</button>
<button onclick="zoomRing()">Zoom to ring</button>
<button onclick="zoomFull()">Zoom to cell</button>
<select id="resolution"><option value="1">1000 × 750</option><option value="2">2000 × 1500</option><option value="3">3000 × 2250</option></select>
<button onclick="savePNG()">Save PNG</button>
</div>
<div class="legend">Green/selected-colour spheres = original PH boundary atoms · Red/white spheres + grey O–H bonds = additional molecule atoms · Thick edges = exact HomCloud geometry only if an edge file was supplied.</div>
<div id="viewer"></div><div id="status"></div>
<script>
const DATA=__DATA__;
let viewer=null, baseView=null;
const statusEl=document.getElementById('status');
function point(p){return {x:p[0],y:p[1],z:p[2]};}
function fullStyle(){return {stick:{colorscheme:'default',opacity:DATA.opacity},sphere:{scale:DATA.atomScale,opacity:DATA.opacity}};}
function draw(){
 if(!window.$3Dmol){statusEl.textContent='Could not load 3Dmol.js. Check internet access.';return;}
 viewer=$3Dmol.createViewer(document.getElementById('viewer'),{backgroundColor:DATA.background,antialias:true,preserveDrawingBuffer:true});
 viewer.addModel(DATA.fullXYZ,'xyz');
 viewer.setStyle({model:0},fullStyle());
 // Invisible model exists only to target ring zoom; all visible ring geometry is explicit.
 viewer.addModel(DATA.expandedXYZ,'xyz');
 viewer.setStyle({model:1},{});
 DATA.bonds.forEach(edge=>viewer.addCylinder({start:point(edge[0]),end:point(edge[1]),radius:0.075,color:'lightgray'}));
 DATA.moleculeAtoms.forEach(a=>viewer.addSphere({center:point(a.xyz),radius:a.element==='O'?0.28:0.17,color:a.element==='O'?'#e03c38':'#f4f4f4'}));
 DATA.boundaryAtoms.forEach(a=>viewer.addSphere({center:point(a.xyz),radius:a.element==='O'?0.35:0.24,color:DATA.ringColor}));
 DATA.edges.forEach(edge=>viewer.addCylinder({start:point(edge[0]),end:point(edge[1]),radius:DATA.ringRadius,color:DATA.ringColor}));
 if(DATA.showAxes){const axes=[['X',[1,0,0],'red'],['Y',[0,1,0],'green'],['Z',[0,0,1],'blue']];
   axes.forEach(([name,dir,color])=>{const e=dir.map((v,i)=>DATA.origin[i]+v*DATA.axisLength);
     viewer.addArrow({start:point(DATA.origin),end:point(e),color:color,radius:DATA.axisRadius});
     viewer.addLabel(name,{position:point(e),fontColor:color,backgroundOpacity:0,fontSize:18});});}
 viewer.zoomTo({model:1});viewer.render();baseView=viewer.getView().slice();
 const msg=DATA.edges.length?'Exact PH edges displayed.':'PH boundary atoms highlighted; no exact edge file found.';
 statusEl.textContent=msg+(DATA.warnings.length?' Warnings: '+DATA.warnings.join(' | '):'');
}
function changeStructure(){if(!viewer)return; viewer.setStyle({model:0},document.getElementById('full').checked?fullStyle():{});viewer.render();}
function rotateView(){if(!viewer)return;let r=['x','y','z'].map(a=>Number(document.getElementById('r'+a).value));
 ['x','y','z'].forEach((a,i)=>document.getElementById('v'+a).textContent=String(r[i]));
 viewer.setView(baseView.slice());viewer.rotate(r[0],'x');viewer.rotate(r[1],'y');viewer.rotate(r[2],'z');viewer.render();}
function resetSliders(){['x','y','z'].forEach(a=>document.getElementById('r'+a).value='0');}
function resetView(){resetSliders();rotateView();}
function zoomRing(){if(!viewer)return;viewer.zoomTo({model:1});viewer.render();baseView=viewer.getView().slice();resetView();}
function zoomFull(){if(!viewer)return;viewer.zoomTo({model:0});viewer.render();baseView=viewer.getView().slice();resetView();}
function savePNG(){
 if(!viewer)return;
 const el=document.getElementById('viewer'),scale=Number(document.getElementById('resolution').value);
 const oldW=el.style.width,oldH=el.style.height,oldView=viewer.getView().slice();
 try{
   el.style.width=(DATA.width*scale)+'px';el.style.height=(DATA.height*scale)+'px';
   viewer.resize();viewer.setView(oldView);viewer.render();
   requestAnimationFrame(()=>requestAnimationFrame(()=>{
     try{const png=viewer.pngURI();const link=document.createElement('a');link.href=png;
       link.download='__PNG_NAME__';document.body.appendChild(link);link.click();link.remove();
       statusEl.textContent='PNG export requested.';
     }catch(e){statusEl.textContent='PNG export failed: '+e.message;}
     finally{el.style.width=oldW;el.style.height=oldH;viewer.resize();viewer.setView(oldView);viewer.render();}
   }));
 }catch(e){el.style.width=oldW;el.style.height=oldH;viewer.resize();viewer.setView(oldView);viewer.render();statusEl.textContent=e.message;}
}
window.addEventListener('load',draw);
</script></body></html>'''
    return (template.replace('__TITLE__', safe_title)
            .replace('__WIDTH__', str(width)).replace('__HEIGHT__', str(height))
            .replace('__DATA__', _js_json(payload))
            .replace('__PNG_NAME__', re.sub(r'[^A-Za-z0-9_.-]+','_', title)+'.png'))


def visualize_individual_rings(full_xyz_file, rings_folder, output_folder=None,
                               selected_ring_files=None, max_rings=None,
                               oh_cutoff=1.15, coordinate_tolerance=1e-3,
                               ring_color="green", ring_radius=0.2,
                               atom_opacity=0.35, atom_scale=0.3,
                               show_axes=True, axis_length=5.0, axis_radius=0.12,
                               viewer_width=1000, viewer_height=750,
                               background_color="white", open_browser=True):
    """Write one standalone HTML for each optimal ring with complete H2O molecules.

    `rings_folder` = .../Optimal_Rings, not .../Complete_Molecules.
    `selected_ring_files` optionally lists filenames such as ['ring_0000001.xyz'].
    Returns a list of created HTML paths. See viewer_index.html for all results.
    """
    full_xyz_file = os.path.abspath(full_xyz_file)
    rings_folder = os.path.abspath(rings_folder)
    molecule_folder = os.path.join(rings_folder, "Complete_Molecules")
    output_folder = os.path.abspath(output_folder or os.path.join(rings_folder, "Individual_Viewers"))
    if not os.path.isfile(full_xyz_file):
        raise FileNotFoundError(full_xyz_file)
    if not os.path.isdir(molecule_folder):
        raise FileNotFoundError(f"Missing Complete_Molecules folder: {molecule_folder}")
    full_atoms = read_xyz(full_xyz_file)
    if selected_ring_files is None:
        ring_files = sorted(glob.glob(os.path.join(rings_folder, "ring_*.xyz")))
    else:
        ring_files = [os.path.join(rings_folder, os.path.basename(name)) for name in selected_ring_files]
    if max_rings is not None:
        ring_files = ring_files[:max_rings]
    if not ring_files:
        raise ValueError(f"No ring_*.xyz files found in {rings_folder}")
    os.makedirs(output_folder, exist_ok=True)
    created, failed = [], []
    for ring_file in ring_files:
        stem = Path(ring_file).stem
        expanded_file = os.path.join(molecule_folder, stem + "_full_molecules.xyz")
        roles_file = os.path.join(molecule_folder, stem + "_atom_roles.txt")
        edge_file = os.path.join(molecule_folder, stem + "_edges.json")
        if not os.path.isfile(edge_file):
            edge_file = os.path.join(rings_folder, stem + "_edges.json")
        try:
            if not os.path.isfile(ring_file) or not os.path.isfile(expanded_file) or not os.path.isfile(roles_file):
                raise FileNotFoundError("Missing corresponding ring, expanded XYZ, or atom-role file")
            ring_only = read_xyz(ring_file)
            expanded = read_xyz(expanded_file)
            records = read_roles(roles_file, expanded, full_atoms, coordinate_tolerance)
            boundary_atoms = [a for a in records if a["ring"]]
            if len(boundary_atoms) != len(ring_only):
                raise ValueError("Boundary atom count differs from original ring XYZ")
            # Check that the ring-only atoms match the selected boundary atom set.
            unmatched = list(boundary_atoms)
            for a in ring_only:
                hit = next((i for i, b in enumerate(unmatched)
                            if a["element"] == b["element"] and
                            distance(a["xyz"], b["xyz"]) <= coordinate_tolerance), None)
                if hit is None:
                    raise ValueError("Ring-only XYZ differs from role-identified boundary atoms")
                unmatched.pop(hit)
            edges = read_boundary_edges(edge_file)
            bonds, warnings = build_molecule_bonds(records, oh_cutoff)
            page = make_html(stem, full_atoms, records, bonds, edges, warnings,
                             viewer_width, viewer_height, ring_color, ring_radius,
                             atom_opacity, atom_scale, show_axes, axis_length,
                             axis_radius, background_color)
            out = os.path.join(output_folder, stem + ".html")
            with open(out, "w", encoding="utf-8") as handle:
                handle.write(page)
            created.append(out)
            print(f"Created: {out}")
        except Exception as exc:
            failed.append((stem, str(exc)))
            print(f"SKIPPED {stem}: {exc}")
    if not created:
        raise RuntimeError(f"No viewers generated. First error: {failed[:1]}")
    items = "\n".join(f'<li><a href="{html.escape(os.path.basename(p), quote=True)}">'
                      f'{html.escape(Path(p).stem)}</a></li>' for p in created)
    index_file = os.path.join(output_folder, "viewer_index.html")
    with open(index_file, "w", encoding="utf-8") as handle:
        handle.write('<!doctype html><meta charset="utf-8"><title>Optimal ring viewers</title>'
                     '<h2>Individual optimal ring viewers</h2><ul>' + items + '</ul>')
    if failed:
        with open(os.path.join(output_folder, "viewer_failures.txt"), "w", encoding="utf-8") as handle:
            for stem, why in failed:
                handle.write(f"{stem}\t{why}\n")
    if open_browser:
        webbrowser.open(Path(index_file).as_uri())
    print(f"\nCreated {len(created)} viewers; skipped {len(failed)}. Index: {index_file}")
    return created


if __name__ == "__main__":
    # Set these paths when running this module directly. Normally call it from main.py.
    FULL_XYZ = r"E:\Path\To\35kbar.xyz"
    RINGS_FOLDER = r"E:\Path\To\35kbar\Optimal_Rings"
    visualize_individual_rings(FULL_XYZ, RINGS_FOLDER)
