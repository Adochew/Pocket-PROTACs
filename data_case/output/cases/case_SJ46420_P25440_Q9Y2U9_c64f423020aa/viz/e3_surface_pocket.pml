reinitialize
bg_color white
load D:/Adochew Project/pythonProject/PROTAC-STAN/MyProtac/data_case/04_pockets_p2rank/structures/9bcc.cif, e3
hide everything, e3

# base surface
show surface, e3
set surface_quality, 1
set transparency, 0.35, e3
color gray85, e3

python
from pymol import cmd
import numpy as np

pm = np.array([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0], dtype=int).astype(bool)

# residue order from CA atoms
resi_ca = []
cmd.iterate("e3 and chain A and name CA", "resi_ca.append(resi)", space={"resi_ca": resi_ca})

seen = set()
resi_list = []
for r in resi_ca:
    if r not in seen:
        seen.add(r)
        resi_list.append(r)

L_struct = len(resi_list)
L_mask = len(pm)
L = min(L_struct, L_mask)

# pocket residues in structure numbering
pocket_resi = [resi_list[i] for i in range(L) if pm[i]]

# build selection string safely
if len(pocket_resi) > 0:
    # join like "12+15+18"
    sel_resi = "+".join([str(r) for r in pocket_resi])
    cmd.select("pocket_e3", f"e3 and chain A and resi {sel_resi}")
else:
    cmd.select("pocket_e3", "none")

python end

# highlight pocket on surface: make pocket less transparent + different color
set transparency, 0.05, pocket_e3
color red, pocket_e3

# optional: also show pocket sidechains
show sticks, pocket_e3
set stick_radius, 0.22
color red, pocket_e3

zoom e3
set ray_opaque_background, 0
ray 2400, 1800
png ../data_case/output/cases/case_SJ46420_P25440_Q9Y2U9_c64f423020aa/viz/e3_surface_pocket.png, dpi=300
