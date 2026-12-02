# Solenoid magnetic field

Computes the magnetic field of a small coil (a solenoid) numerically, plots its field lines, and
simulates how cells tagged with magnetic beads move as they sink past it.

<p align="center">
  <img src="img/wire-loop.jpg" alt="3-D plot of the helical coil" width="45%">
  <img src="img/field-loop.jpg" alt="Field lines of the coil in the y-z plane" width="45%">
</p>

The coil is modelled as a helix of wire split into short straight segments. The field at each
point is the sum of every segment's contribution, using the
[Biot–Savart law](https://en.wikipedia.org/wiki/Biot%E2%80%93Savart_law). The right-hand plot is
a slice through the middle of the coil (the y–z plane, x = 0). The grey circles are the wire
crossing that plane, and the arrows show the field's direction and strength.

## Requirements

Python 3 with NumPy, Matplotlib, SciPy and tqdm:

```sh
pip install -r requirements.txt
```

## Field lines: `field.py`

```sh
python field.py 10      # a coil with 10 loops
```

The only argument is the number of loops. The script computes the field on a 30 × 30 grid,
then:
- writes `field.dat`, with columns `y z u v`: each grid point and the field's y and z components;
- saves the arrow plot as `field-loop-test.png` and `field-loop-test.jpg`;
- shows the plot in a window.

Run time grows with the number of loops: about 15 seconds for 3 loops.

`field.dat` is appended to, not replaced, so delete it before running again. The figures are
saved at print resolution (20 × 16 inches at 600 dpi). Lower `figsize` and `dpi` in
`plot_field` for quicker, smaller output.

The script also computes the force on a magnetic bead, which is proportional to B·∇B. To use it,
uncomment `plot_forces()` and `plot_solenoid()` (the 3-D plot of the coil) in the `__main__`
block:

![Force on a magnetic bead above the coil](img/forces-loop.jpg)

## Cell trajectories: `forces.py`

```sh
python forces.py 10
```

This simulates a cell (35 µm radius) carrying a magnetic bead (3.5 µm radius) as it sinks
through water toward a dish sitting on the coil. Gravity and the magnetic force (B·∇B, from the
same field calculation) act against viscous drag, and the path is integrated with SciPy's
`odeint`. The script starts 10 cells evenly around a circle above the coil, plus one with no
field for comparison, and shows their paths in 3-D.

<p align="center">
  <img src="img/traj.png" alt="A cell's path with and without the magnetic field" width="45%">
  <img src="img/diff.jpg" alt="Height over time with and without the field" width="45%">
</p>

With the field on, cells are pulled toward the coil and reach the bottom of the dish in about 40%
of the time they take to settle under gravity alone. The right-hand plot shows height over time;
the code that drew it is commented out in `forces.py`'s `__main__` block, and needs moving below
the `run()` call to work. The script takes about 50 seconds for a 3-loop coil.

## Parameters

Both scripts set their parameters at the top of the file.

**Coil**

| Variable | Meaning | Default |
|---|---|---|
| `n` | number of loops (the command-line argument) | – |
| `R` | radius of a loop (mm) | 0.5 |
| `wr` | radius of the wire (mm) | 0.1 |
| `p` | pitch: distance between loops, centre to centre (mm) | 0.1 |
| `N` | straight segments per loop | 100 |
| `I` | current | −1 in `field.py`, 10 in `forces.py` |
| `mu` | permeability (μ in the Biot–Savart law) | 1 |
| `gs` | grid points along each axis | 30 |

**Cells and beads** (`forces.py`, SI units)

| Variable | Meaning | Default |
|---|---|---|
| `Rb`, `Rc` | bead and cell radius (m) | 3.5e-6, 3.5e-5 |
| `chi` | bead magnetic susceptibility | 0.17 |
| `rhob`, `rhoc`, `rhow` | bead, cell and water density (kg/m³) | 1500, 1020, 1000 |
| `muw` | viscosity of the medium (Pa·s) | 0.01 |
| `t0`, `t1`, `tstep` | time range and step, in units of the settling time | 0, 1, 0.01 |

## Figures

`img/` has the figures above plus a few variants: SVG versions, a single-loop coil
(`*-circle.*`), and other trajectory views (`traj_*.png`).

## License

[Apache 2.0](LICENSE)
