# cing.net — Protein Dynamics Homepage

A personal homepage that doubles as a real-time coarse-grained protein dynamics simulation. Eight peptide fragments fold and interact with an anchored 3D fullerene-style carbon skull wearing polygonal green glasses through BAOAB Langevin dynamics using a Dry MARTINI 2.2 forcefield, rendered live in the browser at 60+ FPS with a zero-dependency WebGL2 illustrative renderer.

**Live:** [cing.net](https://cing.net)

## How It Works

The simulation runs entirely client-side with zero external dependencies or build steps:

1. **Peptide motifs (`sim.js`) & anchored carbon skull (`nanostructure.js`)** — 8 chains of 16–24 residues drawn from all 20 standard amino acids mapped to MARTINI 2.2 coarse-grained beads (backbone `BB` + sidechains `SC1–SC4`), with zwitterionic termini (`Qd`/`Qa`) and amphipathic α-helix, helix-turn-helix, and β-hairpin motifs surrounding a frozen 3D carbon nanostructure skull (`SC4` fullerene cage + `SC5` aromatic green glasses) anchored at the origin.

2. **Dry MARTINI 2.2 forcefield (`sim.js`)** — Native GROMACS/MARTINI physical units (`nm`, `kJ/mol`, `ps`, `amu`, `K`) with true bead masses (`72 amu` standard, `45 amu` S-ring beads) and a `0.020 ps` timestep. Includes harmonic bonds, mass-weighted SHAKE/RATTLE constraints, G96 cosine-harmonic angles (including `BB–BB–SC1` sidechain orientation), right-handed IUPAC proper dihedrals, aromatic planarity improper dihedrals, a precomputed 36×36 Dry MARTINI implicit-solvent Lennard-Jones table (force-shifted with soft-core repulsion and S–S scaling, active both intra- and intermolecularly for genuine hydrophobic collapse and oligomerization), force-shifted Debye–Hückel screened electrostatics, and soft spherical droplet confinement. All force loops run over flat TypedArray SoA buffers with a zero-allocation cell linked-list.

3. **BAOAB Langevin dynamics (`sim.js`)** — Symplectic BAOAB thermostatting anneals from 400 K to 300 K, preserving kinetic equipartition and smooth peptide diffusion.

4. **Custom WebGL2 illustrative renderer (`renderer.js`)** — Ray-casted instanced sphere and cylinder impostors with exact perspective `gl_FragDepth`, physically proportional regular/S-bead radii, white backbone and tinted sidechain bond cylinders, per-chain N→C gradient colors, half-resolution SSAO with bilateral edge-preserving blur, and David Goodsell–inspired screen-space ink outlines in 4 draw calls per frame.

5. **Interactive VSync loop (`app.js`)** — `requestAnimationFrame` with a fixed-timestep physics accumulator, interactive drag-to-orbit and scroll-to-zoom camera, and real-time FPS/temperature readout.

## Running Locally

No build step required — pure vanilla JS/HTML/CSS served statically.

```bash
python3 -m http.server 4173
# Open http://127.0.0.1:4173/
```

## Controls

| Input | Action |
|-------|--------|
| **Pause** button / `Space` | Toggle simulation |
| **Reseed** button / `R` | Regenerate all peptides with a new random seed |
| **Drag** canvas | Orbit camera around the peptide ensemble |
| **Scroll** canvas | Zoom in / out |

## Architecture

```
index.html         Page layout and script loader (zero external dependencies)
sim.js             Dry MARTINI 2.2 SoA physics engine + BAOAB integrator
nanostructure.js   Procedural 3D fullerene carbon skull + polygonal green glasses
renderer.js        Custom WebGL2 ray-casted sphere/cylinder + SSAO/outline renderer
app.js             requestAnimationFrame loop, HUD controls, and window.__simDebug
styles.css         HUD overlay styling
assets/            Avatar and favicon
```

## Deployment

Deployed to [cing.net](https://cing.net) via GitHub Pages from the `main` branch.
