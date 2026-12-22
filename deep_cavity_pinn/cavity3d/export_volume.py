"""Velocity of a trained 3D PINN and of an OpenFOAM case on the OpenFOAM cell-centre grid, for ../figures.
usage: python export_volume.py <OpenFOAM case> <run dir> <out.npz>      arrays are indexed [z, y, x, component]"""
import sys
import numpy as np
import compare3d as cmp
ref, run, out = sys.argv[1:4]; xs, ys, zs, Uo, t = cmp.load_of(ref); Up, res = cmp.pinn_on_grid(run, xs, ys, zs)
np.savez_compressed(out, xs=xs, ys=ys, zs=zs, D=res["args"]["D"], Re=res["args"]["Re"], pinn=Up.astype("f4"), of=Uo.astype("f4"))
