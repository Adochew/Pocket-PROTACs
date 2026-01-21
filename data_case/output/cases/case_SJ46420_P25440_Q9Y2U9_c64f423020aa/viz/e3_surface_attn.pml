reinitialize
bg_color white
load D:/Adochew Project/pythonProject/PROTAC-STAN/MyProtac/data_case/04_pockets_p2rank/structures/9bcc.cif, e3
hide everything, e3
show surface, e3
set surface_quality, 1
set transparency, 0.15, e3
set ray_opaque_background, 0

python
from pymol import cmd
import numpy as np

# attention list (length = L_model)
a = np.array([0.3017433285713196, 0.22906319797039032, 0.3376457095146179, 0.49959301948547363, 0.15247134864330292, 0.2767235040664673, 0.27099746465682983, 0.27418252825737, 0.5730767846107483, 0.10662103444337845, 0.1799716055393219, 0.10276757925748825, 0.36848315596580505, 0.12256083637475967, 0.22041933238506317, 0.22362466156482697, 0.10649089515209198, 0.5462883114814758, 0.21652019023895264, 0.45667561888694763, 0.3702021837234497, 0.23072576522827148, 0.6208352446556091, 0.2757399380207062, 0.33128586411476135, 0.5193405747413635, 0.4452495276927948, 0.14668036997318268, 0.24767091870307922, 0.5194961428642273, 0.25415125489234924, 0.17794610559940338, 0.4453321695327759, 0.37716975808143616, 0.36599525809288025, 0.34335434436798096, 0.7078343629837036, 0.6356745958328247, 0.5149028897285461, 0.7101331949234009, 0.758563220500946, 0.5945709943771362, 0.5775820016860962, 0.7302783727645874, 0.5605545043945312, 0.5009491443634033, 0.5145896673202515, 0.6820804476737976, 0.5707464218139648, 0.4512467086315155, 0.5672479867935181, 0.61004239320755, 0.6634436845779419, 0.5178996324539185, 0.6019637584686279, 0.6915208101272583, 0.4828636050224304, 0.6678777933120728, 0.8506069183349609, 0.8256096839904785, 0.7994013428688049, 0.8550994992256165, 0.8462387919425964, 0.9152934551239014, 1.0, 0.835990309715271], dtype=float)

# build residue order list from CA atoms in this chain (structure order)
resi_ca = []
cmd.iterate("e3 and chain A and name CA", "resi_ca.append(resi)", space={"resi_ca": resi_ca})

# unique while keeping order
seen = set()
resi_list = []
for r in resi_ca:
    if r not in seen:
        seen.add(r)
        resi_list.append(r)

L_struct = len(resi_list)
L_attn = len(a)
L = min(L_struct, L_attn)

# clear b-factor first
cmd.alter("e3 and chain A", "b=0.0")

# assign attention into b-factor
for i in range(L):
    r = resi_list[i]
    v = float(a[i])
    cmd.alter(f"e3 and chain A and resi {r}", f"b={v}")

cmd.rebuild()
python end

# color by b-factor
spectrum b, blue_white_red, e3 and chain A, minimum=0, maximum=1
set surface_color, gray85, e3 and chain A

# make the spectrum visible on surface
set surface_ramp_above_mode, 1

zoom e3
ray 2400, 1800
png ../data_case/output/cases/case_SJ46420_P25440_Q9Y2U9_c64f423020aa/viz/e3_surface_attn.png, dpi=300
