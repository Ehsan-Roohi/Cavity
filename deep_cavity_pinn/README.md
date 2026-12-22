# Hard-constrained PINNs for deep lid-driven cavities (2D, 3D) and a lid-driven wedge

Code for the study of E. Roohi (University of Massachusetts Amherst) and C. J. McDevitt (University of Florida).
Steady incompressible Navier-Stokes, trained on the equation residuals only. The boundary conditions and zero divergence hold exactly
for any network weights. Earlier preprint, two-dimensional case: [arXiv:2610.38814](https://arxiv.org/abs/2610.38814).

| folder | content |
|---|---|
| `cavity3d/` | 3D cavity: velocity = curl of a vector potential, `A = A_lid + B^2 E N_A`; OpenFOAM reference set-up; comparison |
| `wedge/` | 2D wedge: stream function in `ln r`, envelope `r^lambda` for the corner eddies; two controls; OpenFOAM reference |
| `cavity2d/` | 2D cavity: `psi = psi_lid + B^2 E N_psi`, with the boundary factors `poly`, `tanh` and `adf` |
| `figures/` | streamlines and lit 3D rendering of the eddies (numpy/scipy only) |
| `openfoam_template/` | `simpleFoam` settings shared by the reference cases |

## Set-up

```bash
pip install -r requirements.txt
python get_dependencies.py                      # optimizer and trainer, see NOTICE.md
export PYTHONPATH=$PWD/external:$PYTHONPATH
(cd cavity3d && python selftest3d.py)           # exact walls, lid and zero divergence, random weights; seconds on a CPU
(cd wedge && python selftest_wedge.py)
(cd cavity2d && python selftest_v2.py)
```

Tested from a clean install with Python 3.9, PyTorch 2.8 and pytorch-optimizer 3.11.

## Three-dimensional cavity, D/W = 5

```bash
cd cavity3d
COMMON="--D 5 --kind adf --features multiscale --n 131072 --chunk 65536 --soap-steps 10000 --steps 10000 --ssb-m 10001"
python cavity3d.py --Re 100 $COMMON --out runs/re100
python cavity3d.py --Re 250 $COMMON --init runs/re100/weights.pth --out runs/re250
python cavity3d.py --Re 500 $COMMON --init runs/re250/weights.pth --out runs/re500
python cavity3d.py --Re 500 $COMMON --soap-steps 0 --init runs/re500/weights.pth --out runs/re500_cont
```

These are the options of the reported runs. They took 5.5, 7.8, 6.4 and 3.6 hours on one NVIDIA B200 in double precision.
`--ssb-m` must exceed the number of quasi-Newton steps; its store needs tens of GB of GPU memory. Lower `--chunk` if memory is short.
At Re = 1000 the three-dimensional training did not reach an accurate solution.

Difference from a finite-volume solution on 96 x 339 x 96 cells, velocity (relative RMS):

| Re | interior | lid corner | floor region |
|---|---|---|---|
| 100 | 0.14 % | 0.19 % | 6.0 % |
| 250 | 0.18 % | 0.21 % | 4.8 % |
| 500 | 0.27 % | 0.23 % | 5.5 % |

Reference and comparison (OpenFOAM, `simpleFoam`):

```bash
python make_of3d_case.py of/D5_re250_fine 5 250 fine 64     # then blockMesh, decomposePar, simpleFoam, reconstructPar,
                                                            # postProcess -func writeCellCentres -latestTime
python compare3d.py of/D5_re250_fine 5 runs/re250
python export_volume.py of/D5_re250_fine runs/re250 vol.npz
python ../figures/trace3d.py vol.npz lines.npz && python ../figures/render3d.py vol.npz lines.npz render.npz 300 8
```

## Lid-driven wedge, half-angle 15 degrees, Re = 100

```bash
cd wedge
python wedge2d.py --out runs/env                                                    # with the envelope: six eddies
python wedge2d.py --envelope 0 --sampler area --out runs/control1
python wedge2d.py --envelope 0 --sampler log --weight-envelope 2 --out runs/control2
python openfoam/make_wedge_case.py of/fine 192 16                                   # finite-volume reference
```

The defaults of `wedge2d.py` are the settings of the reported runs.

## Two-dimensional cavity

```bash
cd cavity2d
python run_v2.py --Re 100 --D 5 --envelope --seed 12345 --n-pde 131072 --n-test 131072 --chunk 65536 --soap-batch 131072 --out runs/re100
python run_v2.py --Re 250 --D 5 --envelope --seed 12345 --n-pde 131072 --n-test 131072 --chunk 65536 --soap-batch 131072 \
       --init runs/re100/weights.pth --out runs/re250
```

Options are those of `train.py`; use 20000 `--steps` from Re = 1000. The environment variable `CAVITY_BC_KIND` selects `tanh` (default) or
`adf`, and `CAVITY_BC_LEN=0` gives the polynomial factor of the earlier version.

See [NOTICE.md](NOTICE.md) for authorship and terms.
