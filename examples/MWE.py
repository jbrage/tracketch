# %%
from tracketch import EtchedTrack

# a 4 MeV alpha particle entering TASTRAK at 40 degrees to the normal, etched for 2 h in
# 7.25 N NaOH at 70 C (bulk etch rate 1.73 um/h)
tr = EtchedTrack("4He", E_MeV=4.0, V_b_um_h=1.73, angle_deg=40.0, t_h=2.0)
print(tr)

# the opening on the etched surface and the depth of the pit, in um
print(tr.mouth_minor_um, tr.mouth_major_um, tr.depth_um)

# the same track under the dose model, and with the bond-scission model's chain alone
print(EtchedTrack("4He", E_MeV=4.0, V_b_um_h=1.73, angle_deg=40.0, t_h=2.0, model="dose"))
print(EtchedTrack("4He", E_MeV=4.0, V_b_um_h=1.73, angle_deg=40.0, t_h=2.0, surface_slowdown=False))

# the same with its uncertainty band, from the bulk etch rate's error and, for the bond-scission
# model, Yamada's constant y and the bridge's characteristic dose, one at a time, added in
# quadrature: tr.lower and tr.upper
tr = EtchedTrack("4He", E_MeV=4.0, V_b_um_h=1.73, angle_deg=40.0, t_h=2.0,
                 uncertainty=True, V_b_err_um_h=0.05)
print(tr)
print(tr.lower["depth_um"], tr.depth_um, tr.upper["depth_um"])
