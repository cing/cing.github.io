(function (globalScope) {
  "use strict";

  const DEG = Math.PI / 180;
  const CHAIN_IDS = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789";

  // ─── Simulation Parameters (MARTINI 2.2 / Dry MARTINI native units) ───
  // Units: length = nm, energy = kJ/mol, time = ps, mass = amu (g/mol), T = K
  // Exact unit identity: 1 kJ / (mol * nm * amu) = 1 nm / ps^2

  const SIM = {
    fragmentCount: 8,
    minResidues: 16,
    maxResidues: 24,
    substepsPerFrame: 8,       // 8 * 0.015 ps = 0.12 ps simulated per 60Hz frame (~7.2 ps/s)
    totalAnnealCycles: 1200,   // ~20s at 60 FPS: 400 K -> 300 K
    initialSpread: 4.8,        // nm
    dt: 0.015,                 // ps (stable for stiff helical dihedrals & 45 amu S-beads)
    gamma: 1.5,                // 1/ps Langevin friction (smooth implicit-solvent damping)
    kB: 0.008314462618,        // kJ/(mol*K)
    fCoulomb: 138.935458,      // kJ*nm/(mol*e^2)
    tempStart: 400,            // K
    tempEnd: 300,              // K
    dropletRadius: 5.8,        // nm (soft harmonic spherical confinement)
    dropletK: 18.0,            // kJ/(mol*nm^2)
    carbonAttractionScale: 0.42, // compensates for higher 0.33 nm carbon cage density so adsorption stays reversible
    hardBoxRadius: 9.0,        // nm (safety clamp only)
    ljCutoff: 1.2,             // nm
    dielectric: 25.0,          // effective implicit-solvent dielectric for Dry MARTINI
    debyeKappa: 1.0,           // 1/nm (~100 mM physiological ionic strength)
    cellSize: 1.3,             // nm (>= ljCutoff)
    constraintIters: 8,
    minimizationSteps: 120,
    maxForce: 25000,           // kJ/(mol*nm) safety cap
    maxSpeed: 5.0              // nm/ps safety cap (~25x thermal speed at 300K)
  };

  // ─── 18 Base MARTINI Bead Types + 18 Small (S-) Ring Bead Types ───

  const BASE_TYPES = [
    "P5", "P4", "P3", "P2", "P1",       // 0..4   Polar
    "Nda", "Nd", "Na", "N0",            // 5..8   Nonpolar / H-bonding
    "C5", "C4", "C3", "C2", "C1",       // 9..13  Apolar / Hydrophobic
    "Qda", "Qd", "Qa", "Q0"             // 14..17 Charged
  ];

  const BEAD_TYPES = BASE_TYPES.concat(BASE_TYPES.map(function (t) { return "S" + t; }));
  const NUM_BEAD_TYPES = BEAD_TYPES.length; // 36
  const BEAD_TYPE_INDEX = {};
  for (let i = 0; i < NUM_BEAD_TYPES; i++) BEAD_TYPE_INDEX[BEAD_TYPES[i]] = i;

  function isSmallTypeIdx(tIdx) {
    return tIdx >= 18;
  }

  function beadMassFromTypeIdx(tIdx) {
    return tIdx >= 18 ? 45.0 : 72.0; // amu: 45 for S-beads, 72 for standard beads
  }

  function beadChargeFromTypeIdx(tIdx) {
    const base = tIdx >= 18 ? tIdx - 18 : tIdx;
    if (base === 14 || base === 15) return 1.0;  // Qda, Qd
    if (base === 16) return -1.0;                // Qa
    return 0.0;
  }

  // ─── Dry MARTINI 18x18 Implicit-Solvent Interaction Matrix ───
  // Based on Marrink et al. (2007) Table 2 adapted for implicit water (Arnarez et al., JCTC 2015):
  // - Polar-polar (P-P, P-Q) weakened to represent implicit hydration (no polar globule collapse)
  // - Apolar-apolar (C-C) kept strong to drive hydrophobic core & interface formation
  // - Polar-apolar (P-C, Q-C) weak + super-repulsive sigma (0.62 nm for level IX)
  // - Nda-Nda (beta backbone H-bonding) moderately attractive to support beta-sheet pairing
  // - S-S pairs scale epsilon by 0.75 with sigma = 0.43 nm (MARTINI 2.2 rule)

  // Effective Dry MARTINI epsilon levels in kJ/mol (at 300 K, kB*T = 2.494 kJ/mol)
  // Hydrated polar & polar-apolar pairs (W1, W2, R1, IX) use purely repulsive WCA
  // (truncated at r_min = 2^(1/6)*sigma) to model implicit hydration shells and prevent
  // irreversible vacuum-like aggregation while keeping hydrophobic folding & transient dimers dynamic.
  const DRY_EPS = {
    H1: 2.8,   // Hydrophobic core (C1-C1, C1-C2) ~1.12 kT
    H2: 2.4,   // Moderate hydrophobic / aromatic (C2-C3, C4-C5, SC5-SC5) ~0.96 kT
    H3: 2.2,   // Beta H-bonding / mild hydrophobic (Nda-Nda, C4-C5) ~0.88 kT
    M1: 1.6,   // Moderate polar H-bond (Nd-Na, N-C5) ~0.64 kT
    M2: 1.1,   // Mild attraction (N0-N0, N-N, P1-P1) ~0.44 kT
    W1: 2.0,   // Repulsive-only WCA (hydrated polar)
    W2: 2.0,   // Repulsive-only WCA (hydrated polar-polar / P-Q)
    R1: 2.0,   // Repulsive-only WCA (polar-apolar)
    IX: 2.0    // Repulsive-only WCA (super-repulsive polar/charged vs hydrophobic, sigma = 0.62 nm)
  };
  const WCA_LEVELS = { W1: true, W2: true, R1: true, IX: true };
  const TWO_SIXTH = Math.pow(2.0, 1.0 / 6.0);

  // Symmetric 18x18 level matrix indexed by BASE_TYPES:
  //  0:P5  1:P4  2:P3  3:P2  4:P1 | 5:Nda 6:Nd  7:Na  8:N0 | 9:C5 10:C4 11:C3 12:C2 13:C1 | 14:Qda 15:Qd 16:Qa 17:Q0
  const DRY_LEVEL_MATRIX = [
    // P5   P4   P3   P2   P1  | Nda  Nd   Na   N0  | C5   C4   C3   C2   C1  | Qda  Qd   Qa   Q0
    ["W2","W2","W2","W2","W1", "W1","W1","W1","W2", "R1","R1","IX","IX","IX", "W2","W2","W2","W2"], // 0  P5
    ["W2","W2","W2","W1","W1", "W1","W1","W1","W2", "R1","R1","IX","IX","IX", "W2","W2","W2","W2"], // 1  P4
    ["W2","W2","W1","W1","W1", "W1","W1","W1","W1", "W2","R1","R1","IX","IX", "W2","W2","W2","W2"], // 2  P3
    ["W2","W1","W1","W1","M2", "M2","W1","W1","W1", "W2","W2","R1","R1","IX", "W2","W2","W2","W2"], // 3  P2
    ["W1","W1","W1","M2","M2", "M2","M2","M2","W1", "W1","W2","R1","R1","R1", "W1","W1","W1","W2"], // 4  P1

    ["W1","W1","W1","M2","M2", "H3","M1","M1","M2", "M2","W1","W2","R1","R1", "M2","M2","M2","W1"], // 5  Nda
    ["W1","W1","W1","W1","M2", "M1","M2","M1","M2", "M2","W1","W2","R1","R1", "M2","W1","M1","W1"], // 6  Nd
    ["W1","W1","W1","W1","M2", "M1","M1","M2","M2", "M2","W1","W2","R1","R1", "M2","M1","W1","W1"], // 7  Na
    ["W2","W2","W1","W1","W1", "M2","M2","M2","M2", "M1","M2","W1","W2","R1", "W1","W1","W1","W1"], // 8  N0

    ["R1","R1","W2","W2","W1", "M2","M2","M2","M1", "H2","H2","H3","H3","H3", "W2","W2","W2","W2"], // 9  C5
    ["R1","R1","R1","W2","W2", "W1","W1","W1","M2", "H2","H2","H2","H2","H3", "R1","R1","R1","W2"], // 10 C4
    ["IX","IX","R1","R1","R1", "W2","W2","W2","W1", "H3","H2","H2","H1","H1", "IX","IX","IX","R1"], // 11 C3
    ["IX","IX","IX","R1","R1", "R1","R1","R1","W2", "H3","H2","H1","H1","H1", "IX","IX","IX","IX"], // 12 C2
    ["IX","IX","IX","IX","R1", "R1","R1","R1","R1", "H3","H3","H1","H1","H1", "IX","IX","IX","IX"], // 13 C1

    ["W2","W2","W2","W2","W1", "M2","M2","M2","W1", "W2","R1","IX","IX","IX", "W1","W2","W1","W2"], // 14 Qda
    ["W2","W2","W2","W2","W1", "M2","W1","M1","W1", "W2","R1","IX","IX","IX", "W2","W2","W1","W2"], // 15 Qd
    ["W2","W2","W2","W2","W1", "M2","M1","W1","W1", "W2","R1","IX","IX","IX", "W1","W1","W2","W2"], // 16 Qa
    ["W2","W2","W2","W2","W2", "W1","W1","W1","W1", "W2","W2","R1","IX","IX", "W2","W2","W2","W2"]  // 17 Q0
  ];

  // Precomputed 36x36 flat lookup tables (zero regex/string work in force loop!)
  const PAIR_EPS = new Float64Array(NUM_BEAD_TYPES * NUM_BEAD_TYPES);
  const PAIR_SIGMA = new Float64Array(NUM_BEAD_TYPES * NUM_BEAD_TYPES);
  const PAIR_RCUT = new Float64Array(NUM_BEAD_TYPES * NUM_BEAD_TYPES);
  const PAIR_RCUT2 = new Float64Array(NUM_BEAD_TYPES * NUM_BEAD_TYPES);
  const PAIR_SOFT_R = new Float64Array(NUM_BEAD_TYPES * NUM_BEAD_TYPES);
  const PAIR_F_SOFT = new Float64Array(NUM_BEAD_TYPES * NUM_BEAD_TYPES);
  const PAIR_F_CUT = new Float64Array(NUM_BEAD_TYPES * NUM_BEAD_TYPES);
  // Peptide-vs-dense-carbon-nanostructure tables (attractive pairs scaled by SIM.carbonAttractionScale)
  const CARBON_EPS = new Float64Array(NUM_BEAD_TYPES * NUM_BEAD_TYPES);
  const CARBON_F_SOFT = new Float64Array(NUM_BEAD_TYPES * NUM_BEAD_TYPES);
  const CARBON_F_CUT = new Float64Array(NUM_BEAD_TYPES * NUM_BEAD_TYPES);

  (function buildPairTables() {
    for (let i = 0; i < NUM_BEAD_TYPES; i++) {
      const bi = i >= 18 ? i - 18 : i;
      const smallI = i >= 18;
      for (let j = 0; j < NUM_BEAD_TYPES; j++) {
        const bj = j >= 18 ? j - 18 : j;
        const smallJ = j >= 18;
        const level = DRY_LEVEL_MATRIX[bi][bj];
        let eps = DRY_EPS[level];
        let sigma;

        if (level === "IX") {
          sigma = (smallI && smallJ) ? 0.54 : (smallI || smallJ) ? 0.58 : 0.62;
        } else if (smallI && smallJ) {
          sigma = 0.43;
          if (!WCA_LEVELS[level]) eps *= 0.75; // MARTINI 2.2 S-S scaling
        } else if (smallI || smallJ) {
          sigma = 0.45;
        } else {
          sigma = 0.47;
        }

        // Purely repulsive WCA for hydrated polar/polar-apolar pairs: cutoff at r_min = 2^(1/6)*sigma (fCut = 0!)
        const isWca = !!WCA_LEVELS[level];
        const rCut = isWca ? sigma * TWO_SIXTH : SIM.ljCutoff;
        const invRCut = 1.0 / rCut;
        let fCut = 0.0;
        if (!isWca) {
          const srC = sigma * invRCut;
          const srC2 = srC * srC;
          const srC6 = srC2 * srC2 * srC2;
          fCut = 24.0 * eps * (2.0 * srC6 * srC6 - srC6) * invRCut;
        }

        // Soft-core onset at rSoft = 0.65 * sigma (continuous repulsive ramp below rSoft)
        const rSoft = 0.65 * sigma;
        const invRSoft = 1.0 / rSoft;
        const srS = sigma * invRSoft;
        const srS2 = srS * srS;
        const srS6 = srS2 * srS2 * srS2;
        const fSoft = 24.0 * eps * (2.0 * srS6 * srS6 - srS6) * invRSoft - fCut;

        const idx = i * NUM_BEAD_TYPES + j;
        PAIR_EPS[idx] = eps;
        PAIR_SIGMA[idx] = sigma;
        PAIR_RCUT[idx] = rCut;
        PAIR_RCUT2[idx] = rCut * rCut;
        PAIR_SOFT_R[idx] = rSoft;
        PAIR_F_SOFT[idx] = fSoft;
        PAIR_F_CUT[idx] = fCut;

        // Dense carbon nanostructure pair scaling (steric WCA kept full; attractive wells scaled)
        const cScale = isWca ? 1.0 : SIM.carbonAttractionScale;
        CARBON_EPS[idx] = eps * cScale;
        CARBON_F_CUT[idx] = fCut * cScale;
        CARBON_F_SOFT[idx] = fSoft * cScale;
      }
    }
  })();

  // Precomputed Coulomb cutoff shift constants
  const COUL_SCALE = SIM.fCoulomb / SIM.dielectric;
  const COUL_RCUT = SIM.ljCutoff;
  const COUL_F_CUT_UNIT = Math.exp(-SIM.debyeKappa * COUL_RCUT) *
    (1.0 / (COUL_RCUT * COUL_RCUT) + SIM.debyeKappa / COUL_RCUT);
  const COUL_SOFT_R = 0.32; // nm
  const COUL_F_SOFT_UNIT = Math.exp(-SIM.debyeKappa * COUL_SOFT_R) *
    (1.0 / (COUL_SOFT_R * COUL_SOFT_R) + SIM.debyeKappa / COUL_SOFT_R) - COUL_F_CUT_UNIT;

  // ─── MARTINI 2.2 Residue Definitions ───
  // Angles use G96 cosine-harmonic potential: V = 0.5 * K * (cos(theta) - cos(theta0))^2
  // Impropers enforce aromatic ring planarity: V = 0.5 * K * (xi - xi0)^2

  const MARTINI_RESIDUES = {
    GLY: { beads: [{ name: "BB", type: null }], bonds: [], angles: [], impropers: [] },
    ALA: { beads: [{ name: "BB", type: null }], bonds: [], angles: [], impropers: [] },
    VAL: {
      beads: [{ name: "BB", type: null }, { name: "SC1", type: "C2" }],
      bonds: [{ a: 0, b: 1, r0: 0.265, K: 7500 }],
      angles: [], impropers: []
    },
    LEU: {
      beads: [{ name: "BB", type: null }, { name: "SC1", type: "C1" }],
      bonds: [{ a: 0, b: 1, r0: 0.330, K: 7500 }],
      angles: [], impropers: []
    },
    ILE: {
      beads: [{ name: "BB", type: null }, { name: "SC1", type: "C1" }],
      bonds: [{ a: 0, b: 1, r0: 0.310, K: 7500 }],
      angles: [], impropers: []
    },
    PRO: {
      beads: [{ name: "BB", type: null }, { name: "SC1", type: "C3" }],
      bonds: [{ a: 0, b: 1, r0: 0.300, K: 7500 }],
      angles: [], impropers: []
    },
    PHE: {
      beads: [
        { name: "BB", type: null },
        { name: "SC1", type: "SC5" },
        { name: "SC2", type: "SC5" },
        { name: "SC3", type: "SC5" }
      ],
      bonds: [
        { a: 0, b: 1, r0: 0.310, K: 7500 },
        { a: 1, b: 2, r0: 0.270, K: 0, constraint: true },
        { a: 1, b: 3, r0: 0.270, K: 0, constraint: true },
        { a: 2, b: 3, r0: 0.270, K: 0, constraint: true }
      ],
      angles: [
        { a: 0, b: 1, c: 2, theta0: 150 * DEG, K: 50 },
        { a: 0, b: 1, c: 3, theta0: 150 * DEG, K: 50 }
      ],
      impropers: [
        { a: 0, b: 2, c: 3, d: 1, xi0: 0, K: 50 }
      ]
    },
    TYR: {
      beads: [
        { name: "BB", type: null },
        { name: "SC1", type: "SC4" },
        { name: "SC2", type: "SC4" },
        { name: "SC3", type: "SP1" }
      ],
      bonds: [
        { a: 0, b: 1, r0: 0.320, K: 5000 },
        { a: 1, b: 2, r0: 0.270, K: 0, constraint: true },
        { a: 1, b: 3, r0: 0.270, K: 0, constraint: true },
        { a: 2, b: 3, r0: 0.270, K: 0, constraint: true }
      ],
      angles: [
        { a: 0, b: 1, c: 2, theta0: 150 * DEG, K: 50 },
        { a: 0, b: 1, c: 3, theta0: 150 * DEG, K: 50 }
      ],
      impropers: [
        { a: 0, b: 2, c: 3, d: 1, xi0: 0, K: 50 }
      ]
    },
    TRP: {
      beads: [
        { name: "BB", type: null },
        { name: "SC1", type: "SC4" },
        { name: "SC2", type: "SNd" },
        { name: "SC3", type: "SC5" },
        { name: "SC4", type: "SC5" }
      ],
      bonds: [
        { a: 0, b: 1, r0: 0.300, K: 5000 },
        { a: 1, b: 2, r0: 0.270, K: 0, constraint: true },
        { a: 2, b: 3, r0: 0.270, K: 0, constraint: true },
        { a: 3, b: 4, r0: 0.270, K: 0, constraint: true },
        { a: 1, b: 3, r0: 0.270, K: 0, constraint: true },
        { a: 2, b: 4, r0: 0.270, K: 0, constraint: true }
      ],
      angles: [
        { a: 0, b: 1, c: 2, theta0: 150 * DEG, K: 50 },
        { a: 0, b: 1, c: 3, theta0: 90 * DEG, K: 50 }
      ],
      impropers: [
        { a: 1, b: 2, c: 3, d: 4, xi0: 0, K: 200 },
        { a: 0, b: 2, c: 3, d: 1, xi0: 0, K: 50 }
      ]
    },
    SER: {
      beads: [{ name: "BB", type: null }, { name: "SC1", type: "P1" }],
      bonds: [{ a: 0, b: 1, r0: 0.250, K: 7500 }],
      angles: [], impropers: []
    },
    THR: {
      beads: [{ name: "BB", type: null }, { name: "SC1", type: "P1" }],
      bonds: [{ a: 0, b: 1, r0: 0.260, K: 7500 }],
      angles: [], impropers: []
    },
    CYS: {
      beads: [{ name: "BB", type: null }, { name: "SC1", type: "C5" }],
      bonds: [{ a: 0, b: 1, r0: 0.310, K: 7500 }],
      angles: [], impropers: []
    },
    MET: {
      beads: [{ name: "BB", type: null }, { name: "SC1", type: "C5" }],
      bonds: [{ a: 0, b: 1, r0: 0.400, K: 2500 }],
      angles: [], impropers: []
    },
    ASP: {
      beads: [{ name: "BB", type: null }, { name: "SC1", type: "Qa" }],
      bonds: [{ a: 0, b: 1, r0: 0.320, K: 7500 }],
      angles: [], impropers: []
    },
    GLU: {
      beads: [{ name: "BB", type: null }, { name: "SC1", type: "Qa" }],
      bonds: [{ a: 0, b: 1, r0: 0.400, K: 5000 }],
      angles: [], impropers: []
    },
    ASN: {
      beads: [{ name: "BB", type: null }, { name: "SC1", type: "P5" }],
      bonds: [{ a: 0, b: 1, r0: 0.320, K: 5000 }],
      angles: [], impropers: []
    },
    GLN: {
      beads: [{ name: "BB", type: null }, { name: "SC1", type: "P4" }],
      bonds: [{ a: 0, b: 1, r0: 0.400, K: 5000 }],
      angles: [], impropers: []
    },
    LYS: {
      beads: [
        { name: "BB", type: null },
        { name: "SC1", type: "C3" },
        { name: "SC2", type: "Qd" }
      ],
      bonds: [
        { a: 0, b: 1, r0: 0.330, K: 5000 },
        { a: 1, b: 2, r0: 0.280, K: 5000 }
      ],
      angles: [
        { a: 0, b: 1, c: 2, theta0: 150 * DEG, K: 25 }
      ],
      impropers: []
    },
    ARG: {
      beads: [
        { name: "BB", type: null },
        { name: "SC1", type: "N0" },
        { name: "SC2", type: "Qd" }
      ],
      bonds: [
        { a: 0, b: 1, r0: 0.330, K: 5000 },
        { a: 1, b: 2, r0: 0.340, K: 5000 }
      ],
      angles: [
        { a: 0, b: 1, c: 2, theta0: 150 * DEG, K: 25 }
      ],
      impropers: []
    },
    HIS: {
      beads: [
        { name: "BB", type: null },
        { name: "SC1", type: "SC4" },
        { name: "SC2", type: "SP1" },
        { name: "SC3", type: "SP1" }
      ],
      bonds: [
        { a: 0, b: 1, r0: 0.320, K: 7500 },
        { a: 1, b: 2, r0: 0.270, K: 0, constraint: true },
        { a: 1, b: 3, r0: 0.270, K: 0, constraint: true },
        { a: 2, b: 3, r0: 0.270, K: 0, constraint: true }
      ],
      angles: [
        { a: 0, b: 1, c: 2, theta0: 150 * DEG, K: 50 },
        { a: 0, b: 1, c: 3, theta0: 150 * DEG, K: 50 }
      ],
      impropers: [
        { a: 0, b: 2, c: 3, d: 1, xi0: 0, K: 50 }
      ]
    }
  };

  // Secondary-structure-dependent backbone bonded parameters (MARTINI 2.2)
  // Proper dihedral V = K * [1 + cos(n*phi - phi0)]:
  //   Helix: phi0 = -120 deg => min at phi = +60 deg (right-handed alpha-helix!)
  //   Beta:  phi0 = 0 deg    => min at phi = +-180 deg (extended beta-strand)
  const BB_PARAMS = {
    helix: {
      bbType: "N0",
      bond: { r0: 0.310, K: 0, constraint: true },
      angle: { theta0: 96 * DEG, K: 700 },
      dihedral: { n: 1, phi0: -120 * DEG, K: 400 },
      initDih: 60 * DEG
    },
    beta: {
      bbType: "Nda",
      bond: { r0: 0.350, K: 1250, constraint: false },
      angle: { theta0: 134 * DEG, K: 25 },
      dihedral: { n: 1, phi0: 0 * DEG, K: 15 },
      initDih: 165 * DEG
    },
    coil: {
      bbType: "P5",
      bond: { r0: 0.350, K: 1250, constraint: false },
      angle: { theta0: 127 * DEG, K: 25 },
      dihedral: null,
      initDih: null
    }
  };

  // Sequence-propensity pools for biologically realistic peptide motifs
  const HYDROPHOBIC_HELIX = ["LEU", "ILE", "ALA", "VAL", "MET", "PHE", "TRP"];
  const POLAR_HELIX = ["GLU", "LYS", "GLN", "ARG", "ALA", "ASP", "SER", "HIS"];
  const HYDROPHOBIC_BETA = ["VAL", "ILE", "PHE", "TYR", "LEU", "TRP", "CYS"];
  const POLAR_BETA = ["THR", "SER", "LYS", "GLU", "GLN", "ARG", "ASP", "ASN"];
  const TURN_COIL = ["GLY", "PRO", "SER", "ASN", "ASP", "THR", "ALA", "GLN", "LYS"];

  // ─── Deterministic PRNG (Mulberry32) ───

  function createRng(seed) {
    let t = seed >>> 0;
    return function () {
      t = (t + 0x6D2B79F5) >>> 0;
      let x = Math.imul(t ^ (t >>> 15), t | 1);
      x ^= x + Math.imul(x ^ (x >>> 7), x | 61);
      return ((x ^ (x >>> 14)) >>> 0) / 4294967296;
    };
  }

  function pick(rng, arr) {
    return arr[Math.floor(rng() * arr.length)];
  }

  function randRange(rng, lo, hi) {
    return lo + rng() * (hi - lo);
  }

  function randInt(rng, lo, hi) {
    return Math.floor(randRange(rng, lo, hi + 1));
  }

  function randomUnitVec(rng) {
    const u = rng();
    const z = 2 * rng() - 1;
    const r = Math.sqrt(Math.max(0, 1 - z * z));
    const phi = 2 * Math.PI * u;
    return [r * Math.cos(phi), r * Math.sin(phi), z];
  }

  function clamp(x, lo, hi) {
    return x < lo ? lo : x > hi ? hi : x;
  }

  function smoothstep(t) {
    const x = clamp(t, 0, 1);
    return x * x * (3 - 2 * x);
  }

  function wrapAngle(a) {
    while (a > Math.PI) a -= 2 * Math.PI;
    while (a < -Math.PI) a += 2 * Math.PI;
    return a;
  }

  // ─── Peptide Architecture Generator ───
  // Creates realistic peptide motifs: amphipathic alpha-helices, helix-turn-helix
  // hairpins, and beta-hairpins so hydrophobic faces & turns drive genuine folding.

  function generatePeptideMotif(rng, fragIdx) {
    const nRes = randInt(rng, SIM.minResidues, SIM.maxResidues);
    const ss = new Array(nRes);
    const resTypes = new Array(nRes);

    // Choose architectural archetype per chain for rich visual & folding diversity
    const archRoll = (fragIdx % 3 === 0) ? 0 : (fragIdx % 3 === 1) ? 1 : (rng() < 0.55 ? 0 : 2);

    if (archRoll === 0) {
      // Amphipathic alpha-helix (or helix-turn-helix for longer peptides)
      if (nRes >= 20 && rng() < 0.55) {
        const turnStart = Math.floor(nRes / 2) - 1;
        const turnEnd = turnStart + 3;
        for (let r = 0; r < nRes; r++) {
          if (r === 0 || r === nRes - 1 || (r >= turnStart && r < turnEnd)) {
            ss[r] = "coil";
            resTypes[r] = pick(rng, TURN_COIL);
          } else {
            ss[r] = "helix";
            // Heptad repeat (a, d hydrophobic) for coiled-coil / helical bundle packing
            const phase = (r < turnStart ? r : r - turnEnd) % 7;
            const isHydro = (phase === 0 || phase === 3 || (phase === 4 && rng() < 0.4));
            resTypes[r] = pick(rng, isHydro ? HYDROPHOBIC_HELIX : POLAR_HELIX);
          }
        }
      } else {
        for (let r = 0; r < nRes; r++) {
          if (r === 0 || r === nRes - 1) {
            ss[r] = "coil";
            resTypes[r] = pick(rng, TURN_COIL);
          } else {
            ss[r] = "helix";
            const phase = r % 7;
            const isHydro = (phase === 0 || phase === 3 || (phase === 4 && rng() < 0.35));
            resTypes[r] = pick(rng, isHydro ? HYDROPHOBIC_HELIX : POLAR_HELIX);
          }
        }
      }
    } else if (archRoll === 1) {
      // Beta-hairpin (two amphipathic beta strands linked by a 3-residue turn)
      const mid = Math.floor(nRes / 2);
      const turnStart = mid - 1;
      const turnEnd = mid + 2;
      for (let r = 0; r < nRes; r++) {
        if (r === 0 || r === nRes - 1 || (r >= turnStart && r < turnEnd)) {
          ss[r] = "coil";
          resTypes[r] = pick(rng, TURN_COIL);
        } else {
          ss[r] = "beta";
          // Alternating hydrophobic/polar pattern along beta strand
          const isHydro = (r % 2 === 0);
          resTypes[r] = pick(rng, isHydro ? HYDROPHOBIC_BETA : POLAR_BETA);
        }
      }
    } else {
      // Mixed alpha-beta-coil fragment
      const split = Math.floor(nRes * 0.5);
      for (let r = 0; r < nRes; r++) {
        if (r === 0 || r === nRes - 1 || (r >= split - 1 && r <= split + 1)) {
          ss[r] = "coil";
          resTypes[r] = pick(rng, TURN_COIL);
        } else if (r < split - 1) {
          ss[r] = "helix";
          const phase = r % 7;
          resTypes[r] = pick(rng, (phase === 0 || phase === 3) ? HYDROPHOBIC_HELIX : POLAR_HELIX);
        } else {
          ss[r] = "beta";
          resTypes[r] = pick(rng, (r % 2 === 0) ? HYDROPHOBIC_BETA : POLAR_BETA);
        }
      }
    }

    return { nRes, ss, resTypes };
  }

  // ─── Core MD Simulation Engine (Flat SoA TypedArrays) ───

  class MartiniSimulation {
    constructor(seed, nanostructure) {
      this.seed = (seed >>> 0) || 1;
      this.nanostructure = nanostructure || null;
      this.rng = createRng(this.seed);
      this.cycle = 0;
      this.timePs = 0;

      // Per-bead SoA arrays
      this.nBeads = 0;
      this.pos = new Float64Array(0);       // 3 * nBeads (nm)
      this.vel = new Float64Array(0);       // 3 * nBeads (nm/ps)
      this.force = new Float64Array(0);     // 3 * nBeads (kJ/(mol*nm))
      this.invMass = new Float64Array(0);   // nBeads (1/amu)
      this.charge = new Float64Array(0);    // nBeads (e)
      this.typeIdx = new Uint8Array(0);     // nBeads (0..35)
      this.chainIdx = new Uint16Array(0);   // nBeads
      this.resIdx = new Uint16Array(0);     // nBeads (local within chain)
      this.isBB = new Uint8Array(0);        // nBeads (0 or 1)
      this.isSmall = new Uint8Array(0);     // nBeads (0 or 1)
      this.gradT = new Float32Array(0);     // nBeads (0..1 N->C)

      // Metadata for UI/debug
      this.chains = [];

      // Bonded interaction SoA arrays
      this.nSprings = 0;
      this.springI = new Int32Array(0);
      this.springJ = new Int32Array(0);
      this.springR0 = new Float64Array(0);
      this.springK = new Float64Array(0);

      this.nConstraints = 0;
      this.conI = new Int32Array(0);
      this.conJ = new Int32Array(0);
      this.conR0 = new Float64Array(0);
      this.conWA = new Float64Array(0);
      this.conWB = new Float64Array(0);

      this.nAngles = 0;
      this.angI = new Int32Array(0);
      this.angJ = new Int32Array(0);
      this.angKIdx = new Int32Array(0);
      this.angCos0 = new Float64Array(0);
      this.angK = new Float64Array(0);

      this.nDihedrals = 0;
      this.dihI = new Int32Array(0);
      this.dihJ = new Int32Array(0);
      this.dihKIdx = new Int32Array(0);
      this.dihL = new Int32Array(0);
      this.dihN = new Int32Array(0);
      this.dihPhi0 = new Float64Array(0);
      this.dihK = new Float64Array(0);

      this.nImpropers = 0;
      this.impI = new Int32Array(0);
      this.impJ = new Int32Array(0);
      this.impKIdx = new Int32Array(0);
      this.impL = new Int32Array(0);
      this.impXi0 = new Float64Array(0);
      this.impK = new Float64Array(0);

      // Visual bond topology (all covalent bonds: BB-BB and SC bonds)
      this.nVisBonds = 0;
      this.visBondI = new Int32Array(0);
      this.visBondJ = new Int32Array(0);
      this.visBondIsBB = new Uint8Array(0);

      // Fast exclusion lookup: sorted neighbor arrays or flat bitset (nBeads <= ~512 => tiny!)
      this.exclStride = 0;
      this.exclMatrix = new Uint8Array(0);

      // Preallocated flat cell linked-list for zero-GC spatial neighbor search
      this.gridDim = Math.ceil((2 * SIM.hardBoxRadius) / SIM.cellSize) + 2;
      this.gridOffset = Math.floor(this.gridDim / 2);
      this.numCells = this.gridDim * this.gridDim * this.gridDim;
      this.cellHead = new Int32Array(this.numCells);
      this.beadNext = new Int32Array(0);
      this.beadCell = new Int32Array(0);
      this.occupiedCells = new Int32Array(0);
      this.cellVisited = new Uint8Array(this.numCells);

      // Precomputed static cell linked-list for anchored carbon nanostructure
      this.staticCellHead = new Int32Array(this.numCells);
      this.staticBeadNext = new Int32Array(0);
      this.staticBoundR = 0;
      this._buildStaticGrid();

      // Box-Muller spare Gaussian
      this._hasSpareGauss = false;
      this._spareGauss = 0;

      // Diagnostics
      this.lastMetrics = {
        totalBeads: 0,
        clashes: 0,
        interContacts: 0,
        intraContacts: 0,
        carbonContacts: 0,
        totalPairs: 0,
        kineticTempK: SIM.tempStart,
        potentialEnergy: 0
      };
      this.computeMs = 0;

      this.reseed(this.seed);
    }

    _buildStaticGrid() {
      this.staticCellHead.fill(-1);
      const ns = this.nanostructure;
      if (!ns || ns.nBeads === 0) {
        this.staticBeadNext = new Int32Array(0);
        this.staticBoundR = 0;
        return;
      }
      const nS = ns.nBeads;
      const pos = ns.pos;
      this.staticBeadNext = new Int32Array(nS);
      this.staticBoundR = ns.boundingRadius || 2.5;
      const gDim = this.gridDim;
      const gDim2 = gDim * gDim;
      const gOff = this.gridOffset;
      const invCell = 1.0 / SIM.cellSize;
      const gMax = gDim - 2;

      for (let i = 0; i < nS; i++) {
        const i3 = i * 3;
        let cx = Math.floor(pos[i3] * invCell) + gOff;
        let cy = Math.floor(pos[i3 + 1] * invCell) + gOff;
        let cz = Math.floor(pos[i3 + 2] * invCell) + gOff;
        if (cx < 1) cx = 1; else if (cx > gMax) cx = gMax;
        if (cy < 1) cy = 1; else if (cy > gMax) cy = gMax;
        if (cz < 1) cz = 1; else if (cz > gMax) cz = gMax;
        const cid = cx + cy * gDim + cz * gDim2;
        this.staticBeadNext[i] = this.staticCellHead[cid];
        this.staticCellHead[cid] = i;
      }
    }

    gauss() {
      if (this._hasSpareGauss) {
        this._hasSpareGauss = false;
        return this._spareGauss;
      }
      const u1 = Math.max(1e-12, this.rng());
      const u2 = this.rng();
      const mag = Math.sqrt(-2.0 * Math.log(u1));
      const angle = 2.0 * Math.PI * u2;
      this._spareGauss = mag * Math.sin(angle);
      this._hasSpareGauss = true;
      return mag * Math.cos(angle);
    }

    currentTemp() {
      const p = clamp(this.cycle / SIM.totalAnnealCycles, 0, 1);
      return SIM.tempStart + (SIM.tempEnd - SIM.tempStart) * smoothstep(p);
    }

    // ─── System Construction & Minimization ───

    reseed(seedOverride) {
      if (Number.isFinite(seedOverride)) this.seed = seedOverride >>> 0;
      else this.seed = (this.seed + 1) >>> 0;
      this.rng = createRng(this.seed);
      this._hasSpareGauss = false;
      this.cycle = 0;
      this.timePs = 0;

      const beadsTmp = [];
      const springsTmp = [];
      const consTmp = [];
      const anglesTmp = [];
      const dihsTmp = [];
      const impsTmp = [];
      const visBondsTmp = [];
      const exclPairs = [];
      const chainCenters = [];
      this.chains = [];

      const rng = this.rng;

      for (let fi = 0; fi < SIM.fragmentCount; fi++) {
        const motif = generatePeptideMotif(rng, fi);
        const nRes = motif.nRes;
        const ss = motif.ss;
        const resTypes = motif.resTypes;

        const bbGlobalIdx = new Int32Array(nRes);
        const resBeadCounts = new Int32Array(nRes);
        const nResMax1 = Math.max(1, nRes - 1);

        // 1. Create beads for this chain
        for (let r = 0; r < nRes; r++) {
          const resDef = MARTINI_RESIDUES[resTypes[r]];
          // Zwitterionic termini: N-term BB = Qd (+1), C-term BB = Qa (-1)
          let bbTypeStr = BB_PARAMS[ss[r]].bbType;
          if (r === 0) bbTypeStr = "Qd";
          else if (r === nRes - 1) bbTypeStr = "Qa";

          const bbIdx = beadsTmp.length;
          bbGlobalIdx[r] = bbIdx;
          resBeadCounts[r] = resDef.beads.length;

          beadsTmp.push({
            pos: [0, 0, 0],
            typeIdx: BEAD_TYPE_INDEX[bbTypeStr],
            chainIdx: fi,
            resIdx: r,
            isBB: 1,
            gradT: r / nResMax1
          });

          for (let b = 1; b < resDef.beads.length; b++) {
            beadsTmp.push({
              pos: [0, 0, 0],
              typeIdx: BEAD_TYPE_INDEX[resDef.beads[b].type],
              chainIdx: fi,
              resIdx: r,
              isBB: 0,
              gradT: r / nResMax1
            });
          }

          // Intra-residue exclusions (all beads within same residue)
          for (let a = 0; a < resDef.beads.length; a++) {
            for (let b = a + 1; b < resDef.beads.length; b++) {
              exclPairs.push([bbIdx + a, bbIdx + b]);
            }
          }

          // Intra-residue bonds
          for (let k = 0; k < resDef.bonds.length; k++) {
            const bd = resDef.bonds[k];
            const gi = bbIdx + bd.a;
            const gj = bbIdx + bd.b;
            if (bd.constraint) {
              consTmp.push({ i: gi, j: gj, r0: bd.r0 });
            } else {
              springsTmp.push({ i: gi, j: gj, r0: bd.r0, K: bd.K });
            }
            // Visual bonds: for TRP avoid crossing diagonals (1-3, 2-4) if we want clean ring outline,
            // keeping the 5 perimeter + bridge bonds
            const isTrpDiag = (resTypes[r] === "TRP" && ((bd.a === 1 && bd.b === 3) || (bd.a === 2 && bd.b === 4)));
            if (!isTrpDiag) {
              visBondsTmp.push({ i: gi, j: gj, isBB: 0 });
            }
          }

          // Intra-residue angles
          for (let k = 0; k < resDef.angles.length; k++) {
            const an = resDef.angles[k];
            anglesTmp.push({
              i: bbIdx + an.a,
              j: bbIdx + an.b,
              k: bbIdx + an.c,
              cos0: Math.cos(an.theta0),
              K: an.K
            });
          }

          // Intra-residue improper dihedrals (aromatic planarity)
          for (let k = 0; k < resDef.impropers.length; k++) {
            const im = resDef.impropers[k];
            impsTmp.push({
              i: bbIdx + im.a,
              j: bbIdx + im.b,
              k: bbIdx + im.c,
              l: bbIdx + im.d,
              xi0: im.xi0,
              K: im.K
            });
          }
        }

        // 2. Backbone bonds, angles, dihedrals, and BB-BB-SC1 orientation angles
        for (let r = 0; r < nRes - 1; r++) {
          const gi = bbGlobalIdx[r];
          const gj = bbGlobalIdx[r + 1];
          const bbp = BB_PARAMS[ss[r]];
          if (bbp.bond.constraint) {
            consTmp.push({ i: gi, j: gj, r0: bbp.bond.r0 });
          } else {
            springsTmp.push({ i: gi, j: gj, r0: bbp.bond.r0, K: bbp.bond.K });
          }
          visBondsTmp.push({ i: gi, j: gj, isBB: 1 });
          exclPairs.push([gi, gj]);
        }

        for (let r = 0; r < nRes - 2; r++) {
          const gi = bbGlobalIdx[r];
          const gj = bbGlobalIdx[r + 1];
          const gk = bbGlobalIdx[r + 2];
          const bbp = BB_PARAMS[ss[r + 1]];
          anglesTmp.push({
            i: gi, j: gj, k: gk,
            cos0: Math.cos(bbp.angle.theta0),
            K: bbp.angle.K
          });
          exclPairs.push([gi, gk]); // 1-3 backbone exclusion
        }

        for (let r = 0; r < nRes - 3; r++) {
          const bbp = BB_PARAMS[ss[r + 1]];
          if (bbp.dihedral) {
            dihsTmp.push({
              i: bbGlobalIdx[r],
              j: bbGlobalIdx[r + 1],
              k: bbGlobalIdx[r + 2],
              l: bbGlobalIdx[r + 3],
              n: bbp.dihedral.n,
              phi0: bbp.dihedral.phi0,
              K: bbp.dihedral.K
            });
          }
          // 1-4 backbone exclusion for helical turns (prevents tight i,i+3 BB over-repulsion)
          if (ss[r + 1] === "helix") {
            exclPairs.push([bbGlobalIdx[r], bbGlobalIdx[r + 3]]);
          }
        }

        // BB-BB-SC1 sidechain orientation angles + adjacent BB-SC exclusions
        const cosBBSC = Math.cos(100 * DEG);
        for (let r = 0; r < nRes; r++) {
          const nResBeads = resBeadCounts[r];
          if (nResBeads <= 1) continue;
          const bbCur = bbGlobalIdx[r];
          const sc1 = bbCur + 1;

          if (r > 0) {
            anglesTmp.push({ i: bbGlobalIdx[r - 1], j: bbCur, k: sc1, cos0: cosBBSC, K: 25 });
            for (let b = 1; b < nResBeads; b++) exclPairs.push([bbGlobalIdx[r - 1], bbCur + b]);
          }
          if (r < nRes - 1) {
            anglesTmp.push({ i: bbGlobalIdx[r + 1], j: bbCur, k: sc1, cos0: cosBBSC, K: 15 });
            for (let b = 1; b < nResBeads; b++) exclPairs.push([bbGlobalIdx[r + 1], bbCur + b]);
          }
        }

        // 3. Build local chain geometry at origin (right-handed helices + self-avoiding coils)
        const chainStart = bbGlobalIdx[0];
        this._placeChainBackbone(beadsTmp, bbGlobalIdx, nRes, ss, [0, 0, 0]);

        // 4. Place sidechain coordinates cleanly outward from backbone
        this._placeChainSidechains(beadsTmp, bbGlobalIdx, nRes, resTypes);

        // 5. Find a clash-free rigid-body pose outside the skull/glasses and clear of all prior chains
        const placedCenter = this._placeChainClashFree(beadsTmp, chainStart, beadsTmp.length, chainCenters);
        chainCenters.push(placedCenter);

        this.chains.push({
          id: fi,
          chainChar: CHAIN_IDS[fi % CHAIN_IDS.length],
          nRes,
          ss,
          resTypes,
          bbGlobalIdx
        });
      }

      // Pack into flat TypedArrays
      const N = beadsTmp.length;
      this.nBeads = N;
      this.pos = new Float64Array(N * 3);
      this.vel = new Float64Array(N * 3);
      this.force = new Float64Array(N * 3);
      this.invMass = new Float64Array(N);
      this.charge = new Float64Array(N);
      this.typeIdx = new Uint8Array(N);
      this.chainIdx = new Uint16Array(N);
      this.resIdx = new Uint16Array(N);
      this.isBB = new Uint8Array(N);
      this.isSmall = new Uint8Array(N);
      this.gradT = new Float32Array(N);

      for (let i = 0; i < N; i++) {
        const b = beadsTmp[i];
        this.pos[i * 3] = b.pos[0];
        this.pos[i * 3 + 1] = b.pos[1];
        this.pos[i * 3 + 2] = b.pos[2];
        this.typeIdx[i] = b.typeIdx;
        this.invMass[i] = 1.0 / beadMassFromTypeIdx(b.typeIdx);
        this.charge[i] = beadChargeFromTypeIdx(b.typeIdx);
        this.chainIdx[i] = b.chainIdx;
        this.resIdx[i] = b.resIdx;
        this.isBB[i] = b.isBB;
        this.isSmall[i] = isSmallTypeIdx(b.typeIdx) ? 1 : 0;
        this.gradT[i] = b.gradT;
      }

      // Pack springs
      this.nSprings = springsTmp.length;
      this.springI = new Int32Array(this.nSprings);
      this.springJ = new Int32Array(this.nSprings);
      this.springR0 = new Float64Array(this.nSprings);
      this.springK = new Float64Array(this.nSprings);
      for (let k = 0; k < this.nSprings; k++) {
        this.springI[k] = springsTmp[k].i;
        this.springJ[k] = springsTmp[k].j;
        this.springR0[k] = springsTmp[k].r0;
        this.springK[k] = springsTmp[k].K;
      }

      // Pack mass-weighted constraints
      this.nConstraints = consTmp.length;
      this.conI = new Int32Array(this.nConstraints);
      this.conJ = new Int32Array(this.nConstraints);
      this.conR0 = new Float64Array(this.nConstraints);
      this.conWA = new Float64Array(this.nConstraints);
      this.conWB = new Float64Array(this.nConstraints);
      for (let k = 0; k < this.nConstraints; k++) {
        const i = consTmp[k].i;
        const j = consTmp[k].j;
        const imA = this.invMass[i];
        const imB = this.invMass[j];
        const invSum = 1.0 / (imA + imB);
        this.conI[k] = i;
        this.conJ[k] = j;
        this.conR0[k] = consTmp[k].r0;
        this.conWA[k] = imA * invSum;
        this.conWB[k] = imB * invSum;
      }

      // Pack angles
      this.nAngles = anglesTmp.length;
      this.angI = new Int32Array(this.nAngles);
      this.angJ = new Int32Array(this.nAngles);
      this.angKIdx = new Int32Array(this.nAngles);
      this.angCos0 = new Float64Array(this.nAngles);
      this.angK = new Float64Array(this.nAngles);
      for (let k = 0; k < this.nAngles; k++) {
        this.angI[k] = anglesTmp[k].i;
        this.angJ[k] = anglesTmp[k].j;
        this.angKIdx[k] = anglesTmp[k].k;
        this.angCos0[k] = anglesTmp[k].cos0;
        this.angK[k] = anglesTmp[k].K;
      }

      // Pack proper dihedrals
      this.nDihedrals = dihsTmp.length;
      this.dihI = new Int32Array(this.nDihedrals);
      this.dihJ = new Int32Array(this.nDihedrals);
      this.dihKIdx = new Int32Array(this.nDihedrals);
      this.dihL = new Int32Array(this.nDihedrals);
      this.dihN = new Int32Array(this.nDihedrals);
      this.dihPhi0 = new Float64Array(this.nDihedrals);
      this.dihK = new Float64Array(this.nDihedrals);
      for (let k = 0; k < this.nDihedrals; k++) {
        this.dihI[k] = dihsTmp[k].i;
        this.dihJ[k] = dihsTmp[k].j;
        this.dihKIdx[k] = dihsTmp[k].k;
        this.dihL[k] = dihsTmp[k].l;
        this.dihN[k] = dihsTmp[k].n;
        this.dihPhi0[k] = dihsTmp[k].phi0;
        this.dihK[k] = dihsTmp[k].K;
      }

      // Pack improper dihedrals
      this.nImpropers = impsTmp.length;
      this.impI = new Int32Array(this.nImpropers);
      this.impJ = new Int32Array(this.nImpropers);
      this.impKIdx = new Int32Array(this.nImpropers);
      this.impL = new Int32Array(this.nImpropers);
      this.impXi0 = new Float64Array(this.nImpropers);
      this.impK = new Float64Array(this.nImpropers);
      for (let k = 0; k < this.nImpropers; k++) {
        this.impI[k] = impsTmp[k].i;
        this.impJ[k] = impsTmp[k].j;
        this.impKIdx[k] = impsTmp[k].k;
        this.impL[k] = impsTmp[k].l;
        this.impXi0[k] = impsTmp[k].xi0;
        this.impK[k] = impsTmp[k].K;
      }

      // Pack visual bonds
      this.nVisBonds = visBondsTmp.length;
      this.visBondI = new Int32Array(this.nVisBonds);
      this.visBondJ = new Int32Array(this.nVisBonds);
      this.visBondIsBB = new Uint8Array(this.nVisBonds);
      for (let k = 0; k < this.nVisBonds; k++) {
        this.visBondI[k] = visBondsTmp[k].i;
        this.visBondJ[k] = visBondsTmp[k].j;
        this.visBondIsBB[k] = visBondsTmp[k].isBB;
      }

      // Pack flat O(1) exclusion matrix (N*N bytes; for N=300 that's only 90 KB)
      this.exclStride = N;
      this.exclMatrix = new Uint8Array(N * N);
      for (let k = 0; k < exclPairs.length; k++) {
        const a = exclPairs[k][0];
        const b = exclPairs[k][1];
        this.exclMatrix[a * N + b] = 1;
        this.exclMatrix[b * N + a] = 1;
      }

      // Allocate spatial cell list arrays
      this.beadNext = new Int32Array(N);
      this.beadCell = new Int32Array(N);
      this.occupiedCells = new Int32Array(N);

      // Center ensemble at origin (only when no anchored nanostructure is fixed at origin)
      if (!this.nanostructure) this._recenterCOM();

      // Run steepest-descent energy minimization to resolve any initial steric overlaps
      this.minimize(SIM.minimizationSteps);

      // Initialize Maxwell-Boltzmann velocities at tempStart and enforce RATTLE
      this._initVelocities(SIM.tempStart);
      this.computeForces();
    }

    _placeChainBackbone(beadsTmp, bbGlobalIdx, nRes, ss, center) {
      if (nRes === 0) return;
      const rng = this.rng;
      const p0 = beadsTmp[bbGlobalIdx[0]].pos;
      p0[0] = center[0]; p0[1] = center[1]; p0[2] = center[2];
      if (nRes === 1) return;

      const d0 = randomUnitVec(rng);
      const r01 = BB_PARAMS[ss[0]].bond.r0;
      const p1 = beadsTmp[bbGlobalIdx[1]].pos;
      p1[0] = p0[0] + d0[0] * r01;
      p1[1] = p0[1] + d0[1] * r01;
      p1[2] = p0[2] + d0[2] * r01;
      if (nRes === 2) return;

      // Place bead 2 with ideal bond angle
      const theta1 = BB_PARAMS[ss[1]].angle.theta0;
      const r12 = BB_PARAMS[ss[1]].bond.r0;
      let ref = [0, 1, 0];
      if (Math.abs(d0[1]) > 0.9) ref = [1, 0, 0];
      let perpX = d0[1] * ref[2] - d0[2] * ref[1];
      let perpY = d0[2] * ref[0] - d0[0] * ref[2];
      let perpZ = d0[0] * ref[1] - d0[1] * ref[0];
      const pLen = Math.hypot(perpX, perpY, perpZ) || 1;
      perpX /= pLen; perpY /= pLen; perpZ /= pLen;
      const cosDefl1 = Math.cos(Math.PI - theta1);
      const sinDefl1 = Math.sin(Math.PI - theta1);
      const p2 = beadsTmp[bbGlobalIdx[2]].pos;
      p2[0] = p1[0] + (d0[0] * cosDefl1 + perpX * sinDefl1) * r12;
      p2[1] = p1[1] + (d0[1] * cosDefl1 + perpY * sinDefl1) * r12;
      p2[2] = p1[2] + (d0[2] * cosDefl1 + perpZ * sinDefl1) * r12;

      // Place remaining beads using IUPAC dihedral convention (NeRF placement)
      for (let r = 3; r < nRes; r++) {
        const prev3 = beadsTmp[bbGlobalIdx[r - 3]].pos;
        const prev2 = beadsTmp[bbGlobalIdx[r - 2]].pos;
        const prev1 = beadsTmp[bbGlobalIdx[r - 1]].pos;
        const bbpPrev = BB_PARAMS[ss[r - 1]];
        const bbpDih = BB_PARAMS[ss[r - 2]];

        const bondLen = bbpPrev.bond.r0;
        const theta = bbpPrev.angle.theta0;

        // b1 = prev2 - prev3, b2 = prev1 - prev2
        const b1x = prev2[0] - prev3[0], b1y = prev2[1] - prev3[1], b1z = prev2[2] - prev3[2];
        const b2x = prev1[0] - prev2[0], b2y = prev1[1] - prev2[1], b2z = prev1[2] - prev2[2];
        const b2L = Math.hypot(b2x, b2y, b2z) || 1;
        const ux = b2x / b2L, uy = b2y / b2L, uz = b2z / b2L;

        // Normal n = normalize(b1 x u)
        let nx = b1y * uz - b1z * uy;
        let ny = b1z * ux - b1x * uz;
        let nz = b1x * uy - b1y * ux;
        let nL = Math.hypot(nx, ny, nz);
        if (nL < 1e-6) {
          const rv = randomUnitVec(rng);
          nx = rv[1] * uz - rv[2] * uy;
          ny = rv[2] * ux - rv[0] * uz;
          nz = rv[0] * uy - rv[1] * ux;
          nL = Math.hypot(nx, ny, nz) || 1;
        }
        nx /= nL; ny /= nL; nz /= nL;

        // In-plane perpendicular m = n x u
        const mx = ny * uz - nz * uy;
        const my = nz * ux - nx * uz;
        const mz = nx * uy - ny * ux;

        // With b3 = cD*u + sD*(cP*m + sP*n): matches IUPAC phi = atan2(sin(phi), cos(phi)) exactly.
        // For flexible coil residues, sample candidate dihedrals to avoid self-clashing back onto earlier beads.
        const cD = Math.cos(Math.PI - theta);
        const sD = Math.sin(Math.PI - theta);
        const nTries = bbpDih.initDih !== null ? 1 : 16;
        let bestX = prev1[0], bestY = prev1[1], bestZ = prev1[2];
        let bestClear2 = -1;

        for (let t = 0; t < nTries; t++) {
          const dih = bbpDih.initDih !== null
            ? bbpDih.initDih + randRange(rng, -0.22, 0.22)
            : randRange(rng, -Math.PI, Math.PI);
          const cP = Math.cos(dih);
          const sP = Math.sin(dih);
          const cx = prev1[0] + (cD * ux + sD * (cP * mx + sP * nx)) * bondLen;
          const cy = prev1[1] + (cD * uy + sD * (cP * my + sP * ny)) * bondLen;
          const cz = prev1[2] + (cD * uz + sD * (cP * mz + sP * nz)) * bondLen;

          let minD2 = 1e9;
          for (let prev = 0; prev <= r - 2; prev++) {
            const pp = beadsTmp[bbGlobalIdx[prev]].pos;
            const d2 = (cx - pp[0]) * (cx - pp[0]) + (cy - pp[1]) * (cy - pp[1]) + (cz - pp[2]) * (cz - pp[2]);
            if (d2 < minD2) minD2 = d2;
          }
          if (minD2 > bestClear2) {
            bestClear2 = minD2;
            bestX = cx; bestY = cy; bestZ = cz;
          }
          if (minD2 >= 0.54 * 0.54) break;
        }

        const pos = beadsTmp[bbGlobalIdx[r]].pos;
        pos[0] = bestX;
        pos[1] = bestY;
        pos[2] = bestZ;
      }

      // Shift chain so its midpoint is at `center`
      let sx = 0, sy = 0, sz = 0;
      for (let r = 0; r < nRes; r++) {
        const p = beadsTmp[bbGlobalIdx[r]].pos;
        sx += p[0]; sy += p[1]; sz += p[2];
      }
      const ox = center[0] - sx / nRes;
      const oy = center[1] - sy / nRes;
      const oz = center[2] - sz / nRes;
      for (let r = 0; r < nRes; r++) {
        const p = beadsTmp[bbGlobalIdx[r]].pos;
        p[0] += ox; p[1] += oy; p[2] += oz;
      }
    }

    _placeChainSidechains(beadsTmp, bbGlobalIdx, nRes, resTypes) {
      const rng = this.rng;
      for (let r = 0; r < nRes; r++) {
        const resDef = MARTINI_RESIDUES[resTypes[r]];
        if (resDef.beads.length <= 1) continue;

        const bbIdx = bbGlobalIdx[r];
        const bbPos = beadsTmp[bbIdx].pos;

        // Compute outward normal from local backbone bisector so helical & beta sidechains project cleanly outward
        let ox = 0, oy = 0, oz = 0;
        let tx = 1, ty = 0, tz = 0;
        if (r > 0 && r < nRes - 1) {
          const pPrev = beadsTmp[bbGlobalIdx[r - 1]].pos;
          const pNext = beadsTmp[bbGlobalIdx[r + 1]].pos;
          let u1x = pPrev[0] - bbPos[0], u1y = pPrev[1] - bbPos[1], u1z = pPrev[2] - bbPos[2];
          let u2x = pNext[0] - bbPos[0], u2y = pNext[1] - bbPos[1], u2z = pNext[2] - bbPos[2];
          const l1 = Math.hypot(u1x, u1y, u1z) || 1;
          const l2 = Math.hypot(u2x, u2y, u2z) || 1;
          u1x /= l1; u1y /= l1; u1z /= l1;
          u2x /= l2; u2y /= l2; u2z /= l2;
          // Outward bisector points away from interior of turn/helix
          ox = -(u1x + u2x); oy = -(u1y + u2y); oz = -(u1z + u2z);
          tx = u2x - u1x; ty = u2y - u1y; tz = u2z - u1z;
        } else if (nRes > 1) {
          const pOther = r === 0 ? beadsTmp[bbGlobalIdx[1]].pos : beadsTmp[bbGlobalIdx[nRes - 2]].pos;
          tx = pOther[0] - bbPos[0]; ty = pOther[1] - bbPos[1]; tz = pOther[2] - bbPos[2];
        }

        const tL = Math.hypot(tx, ty, tz) || 1;
        tx /= tL; ty /= tL; tz /= tL;

        let oL = Math.hypot(ox, oy, oz);
        if (oL < 0.15) {
          // Straight segment: pick alternating perpendicular vector
          let refX = 0, refY = 1, refZ = 0;
          if (Math.abs(ty) > 0.9) { refX = 1; refY = 0; refZ = 0; }
          ox = ty * refZ - tz * refY;
          oy = tz * refX - tx * refZ;
          oz = tx * refY - ty * refX;
          oL = Math.hypot(ox, oy, oz) || 1;
          const flip = (r % 2 === 0) ? 1 : -1;
          ox *= flip; oy *= flip; oz *= flip;
        }
        ox /= oL; oy /= oL; oz /= oL;

        // Tangent orthogonal to outward vector (for placing planar rings)
        let bx = oy * tz - oz * ty;
        let by = oz * tx - ox * tz;
        let bz = ox * ty - oy * tx;
        const bL = Math.hypot(bx, by, bz) || 1;
        bx /= bL; by /= bL; bz /= bL;

        // Place SC1
        const sc1Bond = resDef.bonds[0];
        const d1 = sc1Bond ? sc1Bond.r0 : 0.30;
        const sc1Pos = beadsTmp[bbIdx + 1].pos;
        sc1Pos[0] = bbPos[0] + ox * d1;
        sc1Pos[1] = bbPos[1] + oy * d1;
        sc1Pos[2] = bbPos[2] + oz * d1;

        const nB = resDef.beads.length;
        if (nB === 3) {
          // Linear 2-bead sidechain (LYS, ARG): bend gently at ~150 deg
          const d2 = resDef.bonds[1] ? resDef.bonds[1].r0 : 0.30;
          const sc2Pos = beadsTmp[bbIdx + 2].pos;
          const dirX = ox * 0.866 + bx * 0.5;
          const dirY = oy * 0.866 + by * 0.5;
          const dirZ = oz * 0.866 + bz * 0.5;
          sc2Pos[0] = sc1Pos[0] + dirX * d2;
          sc2Pos[1] = sc1Pos[1] + dirY * d2;
          sc2Pos[2] = sc1Pos[2] + dirZ * d2;
        } else if (nB === 4) {
          // Planar equilateral triangle ring (PHE, TYR, HIS): SC1-SC2-SC3 side 0.270 nm
          const s = 0.270;
          const c30 = Math.cos(30 * DEG);
          const s30 = Math.sin(30 * DEG);
          const sc2Pos = beadsTmp[bbIdx + 2].pos;
          const sc3Pos = beadsTmp[bbIdx + 3].pos;
          sc2Pos[0] = sc1Pos[0] + (ox * c30 + bx * s30) * s;
          sc2Pos[1] = sc1Pos[1] + (oy * c30 + by * s30) * s;
          sc2Pos[2] = sc1Pos[2] + (oz * c30 + bz * s30) * s;
          sc3Pos[0] = sc1Pos[0] + (ox * c30 - bx * s30) * s;
          sc3Pos[1] = sc1Pos[1] + (oy * c30 - by * s30) * s;
          sc3Pos[2] = sc1Pos[2] + (oz * c30 - bz * s30) * s;
        } else if (nB === 5) {
          // Planar bicyclic diamond (TRP): SC1-SC2-SC3 and SC2-SC3-SC4 equilateral triangles (side 0.270 nm)
          // BB-SC1-SC2 = 150 deg, BB-SC1-SC3 = 90 deg
          const s = 0.270;
          const sc2Pos = beadsTmp[bbIdx + 2].pos;
          const sc3Pos = beadsTmp[bbIdx + 3].pos;
          const sc4Pos = beadsTmp[bbIdx + 4].pos;
          // Angle from +o: SC2 at +30 deg (so BB-SC1-SC2 = 150 deg), SC3 at +90 deg (so BB-SC1-SC3 = 90 deg)
          const c30 = Math.cos(30 * DEG), s30 = Math.sin(30 * DEG);
          sc2Pos[0] = sc1Pos[0] + (ox * c30 + bx * s30) * s;
          sc2Pos[1] = sc1Pos[1] + (oy * c30 + by * s30) * s;
          sc2Pos[2] = sc1Pos[2] + (oz * c30 + bz * s30) * s;
          sc3Pos[0] = sc1Pos[0] + bx * s;
          sc3Pos[1] = sc1Pos[1] + by * s;
          sc3Pos[2] = sc1Pos[2] + bz * s;
          // SC4 completes the diamond across SC2-SC3: SC4 = SC2 + SC3 - SC1
          sc4Pos[0] = sc2Pos[0] + sc3Pos[0] - sc1Pos[0];
          sc4Pos[1] = sc2Pos[1] + sc3Pos[1] - sc1Pos[1];
          sc4Pos[2] = sc2Pos[2] + sc3Pos[2] - sc1Pos[2];
        }
        void rng;
      }
    }

    // Place a newly built local chain (centered at origin) into a clash-free 3D rigid pose
    // clear of both the anchored nanostructure (skull + glasses) and all previously placed chains.
    _placeChainClashFree(beadsTmp, chainStart, chainEnd, existingCenters) {
      const rng = this.rng;
      const count = chainEnd - chainStart;
      if (count <= 0) return [0, 0, 0];

      // Store local coordinates centered at chain COM
      let cx = 0, cy = 0, cz = 0;
      for (let i = chainStart; i < chainEnd; i++) {
        cx += beadsTmp[i].pos[0]; cy += beadsTmp[i].pos[1]; cz += beadsTmp[i].pos[2];
      }
      cx /= count; cy /= count; cz /= count;
      const local = new Float64Array(count * 3);
      for (let i = 0; i < count; i++) {
        const p = beadsTmp[chainStart + i].pos;
        local[i * 3] = p[0] - cx;
        local[i * 3 + 1] = p[1] - cy;
        local[i * 3 + 2] = p[2] - cz;
      }

      const ns = this.nanostructure;
      const hasNs = !!(ns && ns.nBeads > 0);
      const nsPos = hasNs ? ns.pos : null;
      const nsN = hasNs ? ns.nBeads : 0;
      const nsSdf = (hasNs && typeof ns.sdf === "function") ? ns.sdf : null;

      const minPepClear2 = 0.62 * 0.62;
      const minSkullClear2 = 0.58 * 0.58;
      const minSdfClear = 0.55;
      const minRad = hasNs ? Math.max(3.1, this.staticBoundR + 1.05) : 0.6;
      const maxRad = hasNs ? Math.max(minRad + 1.4, SIM.dropletRadius - 0.35) : SIM.initialSpread;

      let bestMargin = -1e9;
      let bestCoords = new Float64Array(count * 3);
      let bestCenter = [0, 0, 0];
      const trialCoords = new Float64Array(count * 3);

      for (let attempt = 0; attempt < 160; attempt++) {
        // Sample random 3D orthonormal rotation frame (u, v, w)
        const uxv = randomUnitVec(rng);
        let vx = rng() * 2 - 1, vy = rng() * 2 - 1, vz = rng() * 2 - 1;
        const dotUV = vx * uxv[0] + vy * uxv[1] + vz * uxv[2];
        vx -= dotUV * uxv[0]; vy -= dotUV * uxv[1]; vz -= dotUV * uxv[2];
        let vL = Math.hypot(vx, vy, vz);
        if (vL < 1e-6) { vx = -uxv[1]; vy = uxv[0]; vz = 0; vL = Math.hypot(vx, vy, vz) || 1; }
        vx /= vL; vy /= vL; vz /= vL;
        const wx = uxv[1] * vz - uxv[2] * vy;
        const wy = uxv[2] * vx - uxv[0] * vz;
        const wz = uxv[0] * vy - uxv[1] * vx;

        // Sample candidate chain center (expand search radius slightly if early attempts are crowded)
        const dir = randomUnitVec(rng);
        const expand = attempt > 80 ? 0.6 : 0.0;
        const rad = randRange(rng, minRad, maxRad + expand);
        const tx = dir[0] * rad, ty = dir[1] * rad, tz = dir[2] * rad;

        // Evaluate minimum clearance across every bead of this chain
        let minMargin = 1e9;
        let failedFast = false;

        for (let i = 0; i < count; i++) {
          const lx = local[i * 3], ly = local[i * 3 + 1], lz = local[i * 3 + 2];
          const px = tx + uxv[0] * lx + vx * ly + wx * lz;
          const py = ty + uxv[1] * lx + vy * ly + wy * lz;
          const pz = tz + uxv[2] * lx + vz * ly + wz * lz;
          trialCoords[i * 3] = px;
          trialCoords[i * 3 + 1] = py;
          trialCoords[i * 3 + 2] = pz;

          // 1. Check skull interior SDF clearance
          if (nsSdf) {
            const sd = nsSdf(px, py, pz) - minSdfClear;
            if (sd < minMargin) minMargin = sd;
            if (sd < bestMargin) { failedFast = true; break; }
          }

          // 2. Check all static skull + green glasses beads
          if (hasNs) {
            for (let s = 0; s < nsN; s++) {
              const s3 = s * 3;
              const dx = px - nsPos[s3], dy = py - nsPos[s3 + 1], dz = pz - nsPos[s3 + 2];
              const d2 = dx * dx + dy * dy + dz * dz;
              if (d2 < minSkullClear2) {
                const m = Math.sqrt(d2) - 0.58;
                if (m < minMargin) minMargin = m;
                if (minMargin < bestMargin) { failedFast = true; break; }
              }
            }
            if (failedFast) break;
          }

          // 3. Check all previously placed peptide beads
          for (let j = 0; j < chainStart; j++) {
            const op = beadsTmp[j].pos;
            const dx = px - op[0], dy = py - op[1], dz = pz - op[2];
            const d2 = dx * dx + dy * dy + dz * dz;
            if (d2 < minPepClear2) {
              const m = Math.sqrt(d2) - 0.62;
              if (m < minMargin) minMargin = m;
              if (minMargin < bestMargin) { failedFast = true; break; }
            }
          }
          if (failedFast) break;
        }

        if (!failedFast && minMargin > bestMargin) {
          bestMargin = minMargin;
          bestCoords.set(trialCoords);
          bestCenter[0] = tx; bestCenter[1] = ty; bestCenter[2] = tz;
          if (bestMargin >= 0) break; // Strictly clash-free pose found!
        }
      }

      for (let i = 0; i < count; i++) {
        const p = beadsTmp[chainStart + i].pos;
        p[0] = bestCoords[i * 3];
        p[1] = bestCoords[i * 3 + 1];
        p[2] = bestCoords[i * 3 + 2];
      }
      void existingCenters;
      return bestCenter;
    }

    _recenterCOM() {
      const N = this.nBeads;
      if (N === 0) return;
      const pos = this.pos;
      let sx = 0, sy = 0, sz = 0;
      for (let i = 0; i < N; i++) {
        const i3 = i * 3;
        sx += pos[i3]; sy += pos[i3 + 1]; sz += pos[i3 + 2];
      }
      const invN = 1.0 / N;
      const cx = sx * invN, cy = sy * invN, cz = sz * invN;
      for (let i = 0; i < N; i++) {
        const i3 = i * 3;
        pos[i3] -= cx; pos[i3 + 1] -= cy; pos[i3 + 2] -= cz;
      }
    }

    _initVelocities(tempK) {
      const N = this.nBeads;
      const vel = this.vel;
      const invMass = this.invMass;
      const kBT = SIM.kB * tempK;
      let px = 0, py = 0, pz = 0, totalM = 0;

      for (let i = 0; i < N; i++) {
        const sigmaV = Math.sqrt(kBT * invMass[i]);
        const i3 = i * 3;
        const vx = sigmaV * this.gauss();
        const vy = sigmaV * this.gauss();
        const vz = sigmaV * this.gauss();
        vel[i3] = vx; vel[i3 + 1] = vy; vel[i3 + 2] = vz;
        const m = 1.0 / invMass[i];
        px += m * vx; py += m * vy; pz += m * vz;
        totalM += m;
      }

      // Remove net COM momentum
      if (totalM > 0) {
        const vxCom = px / totalM, vyCom = py / totalM, vzCom = pz / totalM;
        for (let i = 0; i < N; i++) {
          const i3 = i * 3;
          vel[i3] -= vxCom; vel[i3 + 1] -= vyCom; vel[i3 + 2] -= vzCom;
        }
      }

      this.enforceVelocityConstraints(SIM.constraintIters);
    }

    minimize(steps) {
      const N = this.nBeads;
      const pos = this.pos;
      const force = this.force;
      let stepSize = 0.008; // nm max displacement per iteration
      for (let s = 0; s < steps; s++) {
        this.computeForces();
        let maxF = 0;
        for (let i = 0; i < N; i++) {
          const i3 = i * 3;
          const f2 = force[i3] * force[i3] + force[i3 + 1] * force[i3 + 1] + force[i3 + 2] * force[i3 + 2];
          if (f2 > maxF) maxF = f2;
        }
        maxF = Math.sqrt(maxF);
        if (maxF < 25.0) break;
        const scale = Math.min(stepSize / maxF, 1.2e-5);
        for (let i = 0; i < N; i++) {
          const i3 = i * 3;
          pos[i3] += force[i3] * scale;
          pos[i3 + 1] += force[i3 + 1] * scale;
          pos[i3 + 2] += force[i3 + 2] * scale;
        }
        this.enforcePositionConstraints(SIM.constraintIters);
        stepSize = Math.min(0.02, stepSize * 1.03);
      }
      if (!this.nanostructure) this._recenterCOM();
    }

    // ─── Zero-Allocation Force Computation ───

    computeForces(computeEnergy) {
      const t0 = typeof performance !== "undefined" ? performance.now() : 0;
      const N = this.nBeads;
      const pos = this.pos;
      const force = this.force;
      force.fill(0);

      let potentialEnergy = 0;

      // 1. Harmonic springs: V = 0.5 * K * (r - r0)^2
      const nSpr = this.nSprings;
      const sprI = this.springI, sprJ = this.springJ, sprR0 = this.springR0, sprK = this.springK;
      for (let s = 0; s < nSpr; s++) {
        const i3 = sprI[s] * 3;
        const j3 = sprJ[s] * 3;
        const dx = pos[j3] - pos[i3];
        const dy = pos[j3 + 1] - pos[i3 + 1];
        const dz = pos[j3 + 2] - pos[i3 + 2];
        const r = Math.sqrt(dx * dx + dy * dy + dz * dz);
        if (r < 1e-10) continue;
        const dr = r - sprR0[s];
        const K = sprK[s];
        if (computeEnergy) potentialEnergy += 0.5 * K * dr * dr;
        const fmag = (K * dr) / r;
        const fx = fmag * dx, fy = fmag * dy, fz = fmag * dz;
        force[i3] += fx; force[i3 + 1] += fy; force[i3 + 2] += fz;
        force[j3] -= fx; force[j3 + 1] -= fy; force[j3 + 2] -= fz;
      }

      // 2. G96 Cosine-harmonic angles: V = 0.5 * K * (cos(theta) - cos(theta0))^2
      // No Math.acos, no 1/sin(theta) singularity!
      const nAng = this.nAngles;
      const angI = this.angI, angJ = this.angJ, angKIdx = this.angKIdx;
      const angCos0 = this.angCos0, angK = this.angK;
      for (let a = 0; a < nAng; a++) {
        const i3 = angI[a] * 3;
        const j3 = angJ[a] * 3;
        const k3 = angKIdx[a] * 3;

        const ux = pos[i3] - pos[j3];
        const uy = pos[i3 + 1] - pos[j3 + 1];
        const uz = pos[i3 + 2] - pos[j3 + 2];
        const vx = pos[k3] - pos[j3];
        const vy = pos[k3 + 1] - pos[j3 + 1];
        const vz = pos[k3 + 2] - pos[j3 + 2];

        const uLen = Math.sqrt(ux * ux + uy * uy + uz * uz);
        const vLen = Math.sqrt(vx * vx + vy * vy + vz * vz);
        if (uLen < 1e-10 || vLen < 1e-10) continue;

        const invU = 1.0 / uLen;
        const invV = 1.0 / vLen;
        const uhx = ux * invU, uhy = uy * invU, uhz = uz * invU;
        const vhx = vx * invV, vhy = vy * invV, vhz = vz * invV;

        const cosT = uhx * vhx + uhy * vhy + uhz * vhz;
        const dCos = cosT - angCos0[a];
        const K = angK[a];
        if (computeEnergy) potentialEnergy += 0.5 * K * dCos * dCos;

        const coeff = -K * dCos; // -dV/d(cosT)
        const cI = coeff * invU;
        const cK = coeff * invV;

        const fix = cI * (vhx - cosT * uhx);
        const fiy = cI * (vhy - cosT * uhy);
        const fiz = cI * (vhz - cosT * uhz);

        const fkx = cK * (uhx - cosT * vhx);
        const fky = cK * (uhy - cosT * vhy);
        const fkz = cK * (uhz - cosT * vhz);

        force[i3] += fix; force[i3 + 1] += fiy; force[i3 + 2] += fiz;
        force[k3] += fkx; force[k3 + 1] += fky; force[k3 + 2] += fkz;
        force[j3] -= fix + fkx; force[j3 + 1] -= fiy + fky; force[j3 + 2] -= fiz + fkz;
      }

      // 3. Proper dihedrals (IUPAC right-handed convention): V = K * (1 + cos(n*phi - phi0))
      const nDih = this.nDihedrals;
      const dihI = this.dihI, dihJ = this.dihJ, dihKIdx = this.dihKIdx, dihL = this.dihL;
      const dihN = this.dihN, dihPhi0 = this.dihPhi0, dihK = this.dihK;
      for (let d = 0; d < nDih; d++) {
        const e = this._applyTorsion(
          dihI[d] * 3, dihJ[d] * 3, dihKIdx[d] * 3, dihL[d] * 3,
          false, dihN[d], dihPhi0[d], dihK[d], computeEnergy
        );
        if (computeEnergy) potentialEnergy += e;
      }

      // 4. Improper dihedrals (aromatic ring planarity): V = 0.5 * K * (xi - xi0)^2
      const nImp = this.nImpropers;
      const impI = this.impI, impJ = this.impJ, impKIdx = this.impKIdx, impL = this.impL;
      const impXi0 = this.impXi0, impK = this.impK;
      for (let d = 0; d < nImp; d++) {
        const e = this._applyTorsion(
          impI[d] * 3, impJ[d] * 3, impKIdx[d] * 3, impL[d] * 3,
          true, 1, impXi0[d], impK[d], computeEnergy
        );
        if (computeEnergy) potentialEnergy += e;
      }

      // 5. Non-bonded interactions: flat cell linked-list (zero allocations)
      // Populate spatial grid
      const cellHead = this.cellHead;
      const beadNext = this.beadNext;
      const beadCell = this.beadCell;
      const occupiedCells = this.occupiedCells;
      const cellVisited = this.cellVisited;
      const gDim = this.gridDim;
      const gDim2 = gDim * gDim;
      const gOff = this.gridOffset;
      const invCell = 1.0 / SIM.cellSize;
      const gMax = gDim - 2;

      let nOcc = 0;
      for (let i = 0; i < N; i++) {
        const i3 = i * 3;
        let cx = Math.floor(pos[i3] * invCell) + gOff;
        let cy = Math.floor(pos[i3 + 1] * invCell) + gOff;
        let cz = Math.floor(pos[i3 + 2] * invCell) + gOff;
        if (cx < 1) cx = 1; else if (cx > gMax) cx = gMax;
        if (cy < 1) cy = 1; else if (cy > gMax) cy = gMax;
        if (cz < 1) cz = 1; else if (cz > gMax) cz = gMax;

        const cid = cx + cy * gDim + cz * gDim2;
        beadCell[i] = cid;
        if (cellVisited[cid] === 0) {
          cellVisited[cid] = 1;
          cellHead[cid] = -1;
          occupiedCells[nOcc++] = cid;
        }
        beadNext[i] = cellHead[cid];
        cellHead[cid] = i;
      }

      const ljCut2 = SIM.ljCutoff * SIM.ljCutoff;
      const clashCut2 = 0.30 * 0.30;
      const contactCut2 = 0.65 * 0.65;
      const excl = this.exclMatrix;
      const stride = this.exclStride;
      const typeIdx = this.typeIdx;
      const charge = this.charge;
      const chainIdx = this.chainIdx;
      const resIdx = this.resIdx;
      const kappa = SIM.debyeKappa;

      let clashes = 0;
      let interContacts = 0;
      let intraContacts = 0;
      let pairs = 0;

      // 13 forward half-shell neighbor cell offsets + self (Newton's 3rd law!)
      const nbOffsets = [
        1,
        gDim - 1, gDim, gDim + 1,
        gDim2 - gDim - 1, gDim2 - gDim, gDim2 - gDim + 1,
        gDim2 - 1, gDim2, gDim2 + 1,
        gDim2 + gDim - 1, gDim2 + gDim, gDim2 + gDim + 1
      ];

      for (let oi = 0; oi < nOcc; oi++) {
        const cid = occupiedCells[oi];

        // 5a. Pairs within the same cell
        for (let a = cellHead[cid]; a !== -1; a = beadNext[a]) {
          const a3 = a * 3;
          const ax = pos[a3], ay = pos[a3 + 1], az = pos[a3 + 2];
          const ta = typeIdx[a] * NUM_BEAD_TYPES;
          const qa = charge[a];
          const ca = chainIdx[a];
          const ra = resIdx[a];
          const exclRow = a * stride;

          for (let b = beadNext[a]; b !== -1; b = beadNext[b]) {
            if (excl[exclRow + b]) continue;
            const b3 = b * 3;
            const dx = pos[b3] - ax;
            const dy = pos[b3 + 1] - ay;
            const dz = pos[b3 + 2] - az;
            const r2 = dx * dx + dy * dy + dz * dz;
            if (r2 >= ljCut2) continue;

            pairs++;
            if (r2 < clashCut2) clashes++;
            if (r2 < contactCut2) {
              if (ca !== chainIdx[b]) interContacts++;
              else if (Math.abs(ra - resIdx[b]) >= 4) intraContacts++;
            }

            const ePair = this._applyNonBondedPair(
              a3, b3, dx, dy, dz, r2, ta + typeIdx[b], qa * charge[b], kappa, computeEnergy
            );
            if (computeEnergy) potentialEnergy += ePair;
          }
        }

        // 5b. Pairs with 13 forward neighbor cells
        for (let nbi = 0; nbi < 13; nbi++) {
          const ncid = cid + nbOffsets[nbi];
          if (cellVisited[ncid] === 0) continue;

          for (let a = cellHead[cid]; a !== -1; a = beadNext[a]) {
            const a3 = a * 3;
            const ax = pos[a3], ay = pos[a3 + 1], az = pos[a3 + 2];
            const ta = typeIdx[a] * NUM_BEAD_TYPES;
            const qa = charge[a];
            const ca = chainIdx[a];
            const ra = resIdx[a];
            const exclRow = a * stride;

            for (let b = cellHead[ncid]; b !== -1; b = beadNext[b]) {
              if (excl[exclRow + b]) continue;
              const b3 = b * 3;
              const dx = pos[b3] - ax;
              const dy = pos[b3 + 1] - ay;
              const dz = pos[b3 + 2] - az;
              const r2 = dx * dx + dy * dy + dz * dz;
              if (r2 >= ljCut2) continue;

              pairs++;
              if (r2 < clashCut2) clashes++;
              if (r2 < contactCut2) {
                if (ca !== chainIdx[b]) interContacts++;
                else if (Math.abs(ra - resIdx[b]) >= 4) intraContacts++;
              }

              const ePair = this._applyNonBondedPair(
                a3, b3, dx, dy, dz, r2, ta + typeIdx[b], qa * charge[b], kappa, computeEnergy
              );
              if (computeEnergy) potentialEnergy += ePair;
            }
          }
        }
      }

      // Reset only occupied cells (O(N), not O(numCells))
      for (let oi = 0; oi < nOcc; oi++) {
        cellVisited[occupiedCells[oi]] = 0;
      }

      // 5c. Peptide interactions with anchored carbon nanostructure (precomputed static cell grid)
      let carbonContacts = 0;
      const ns = this.nanostructure;
      if (ns && ns.nBeads > 0) {
        const sPos = ns.pos;
        const sType = ns.typeIdx;
        const sHead = this.staticCellHead;
        const sNext = this.staticBeadNext;
        const boundCut = this.staticBoundR + SIM.ljCutoff;
        const boundCut2 = boundCut * boundCut;
        const cContact2 = 0.62 * 0.62;

        for (let a = 0; a < N; a++) {
          const a3 = a * 3;
          const ax = pos[a3], ay = pos[a3 + 1], az = pos[a3 + 2];
          if (ax * ax + ay * ay + az * az > boundCut2) continue;

          const baseCid = beadCell[a];
          const ta = typeIdx[a] * NUM_BEAD_TYPES;

          for (let dz = -1; dz <= 1; dz++) {
            const zOff = baseCid + dz * gDim2;
            for (let dy = -1; dy <= 1; dy++) {
              const yzOff = zOff + dy * gDim;
              for (let dx = -1; dx <= 1; dx++) {
                for (let sb = sHead[yzOff + dx]; sb !== -1; sb = sNext[sb]) {
                  const s3 = sb * 3;
                  const rx = sPos[s3] - ax;
                  const ry = sPos[s3 + 1] - ay;
                  const rz = sPos[s3 + 2] - az;
                  const r2 = rx * rx + ry * ry + rz * rz;
                  const pairIdx = ta + sType[sb];
                  if (r2 >= PAIR_RCUT2[pairIdx]) continue;

                  pairs++;
                  if (r2 < cContact2) carbonContacts++;

                  const r = Math.sqrt(r2);
                  const invR = r > 1e-10 ? 1.0 / r : 1e10;
                  const sigma = PAIR_SIGMA[pairIdx];
                  const eps = CARBON_EPS[pairIdx];
                  const rSoft = PAIR_SOFT_R[pairIdx];
                  const fCut = CARBON_F_CUT[pairIdx];
                  const rCutP = PAIR_RCUT[pairIdx];

                  let fScalar;
                  if (r < rSoft) {
                    const fSoft = CARBON_F_SOFT[pairIdx];
                    const drs = rSoft - r;
                    fScalar = fSoft * (1.0 + 2.0 * drs / rSoft);
                    if (computeEnergy) {
                      const srS = sigma / rSoft;
                      const srS2 = srS * srS;
                      const srS6 = srS2 * srS2 * srS2;
                      const uSoft = 4.0 * eps * (srS6 * srS6 - srS6);
                      const srC = sigma / rCutP;
                      const srC2 = srC * srC;
                      const srC6 = srC2 * srC2 * srC2;
                      const uCut = 4.0 * eps * (srC6 * srC6 - srC6);
                      const uSfAtSoft = (uSoft - uCut) + (rSoft - rCutP) * fCut;
                      potentialEnergy += uSfAtSoft + fSoft * drs + (fSoft / rSoft) * drs * drs;
                    }
                  } else {
                    const sr = sigma * invR;
                    const sr2 = sr * sr;
                    const sr6 = sr2 * sr2 * sr2;
                    const sr12 = sr6 * sr6;
                    fScalar = 24.0 * eps * (2.0 * sr12 - sr6) * invR - fCut;
                    if (computeEnergy) {
                      const srC = sigma / rCutP;
                      const srC2 = srC * srC;
                      const srC6 = srC2 * srC2 * srC2;
                      const uCut = 4.0 * eps * (srC6 * srC6 - srC6);
                      potentialEnergy += (4.0 * eps * (sr12 - sr6) - uCut) + (r - rCutP) * fCut;
                    }
                  }

                  const fOverR = fScalar * invR;
                  force[a3] -= fOverR * rx;
                  force[a3 + 1] -= fOverR * ry;
                  force[a3 + 2] -= fOverR * rz;
                }
              }
            }
          }
        }
      }

      // 6. Soft spherical harmonic droplet boundary (replaces sticky cube walls)
      const rDrop = SIM.dropletRadius;
      const rDrop2 = rDrop * rDrop;
      const kDrop = SIM.dropletK;
      for (let i = 0; i < N; i++) {
        const i3 = i * 3;
        const x = pos[i3], y = pos[i3 + 1], z = pos[i3 + 2];
        const r2 = x * x + y * y + z * z;
        if (r2 > rDrop2) {
          const r = Math.sqrt(r2);
          const excess = r - rDrop;
          if (computeEnergy) potentialEnergy += 0.5 * kDrop * excess * excess;
          const fScale = -kDrop * excess / r;
          force[i3] += fScale * x;
          force[i3 + 1] += fScale * y;
          force[i3 + 2] += fScale * z;
        }
      }

      // 7. Safety force cap (rarely triggered with proper masses)
      const maxF = SIM.maxForce;
      const maxF2 = maxF * maxF;
      for (let i = 0; i < N; i++) {
        const i3 = i * 3;
        const fx = force[i3], fy = force[i3 + 1], fz = force[i3 + 2];
        const f2 = fx * fx + fy * fy + fz * fz;
        if (f2 > maxF2) {
          const inv = maxF / Math.sqrt(f2);
          force[i3] = fx * inv;
          force[i3 + 1] = fy * inv;
          force[i3 + 2] = fz * inv;
        }
      }

      this.lastMetrics.totalBeads = N;
      this.lastMetrics.clashes = clashes;
      this.lastMetrics.interContacts = interContacts;
      this.lastMetrics.intraContacts = intraContacts;
      this.lastMetrics.carbonContacts = carbonContacts;
      this.lastMetrics.totalPairs = pairs;
      if (computeEnergy) this.lastMetrics.potentialEnergy = potentialEnergy;

      if (typeof performance !== "undefined") {
        const dtMs = performance.now() - t0;
        this.computeMs = this.computeMs <= 1e-9 ? dtMs : this.computeMs + 0.2 * (dtMs - this.computeMs);
      }
      return potentialEnergy;
    }

    // Exact IUPAC torsion force (Blondel & Karplus 1996) — zero allocations
    _applyTorsion(i3, j3, k3, l3, isImproper, n, phi0, K, computeEnergy) {
      const pos = this.pos;
      const force = this.force;

      const b1x = pos[j3] - pos[i3], b1y = pos[j3 + 1] - pos[i3 + 1], b1z = pos[j3 + 2] - pos[i3 + 2];
      const b2x = pos[k3] - pos[j3], b2y = pos[k3 + 1] - pos[j3 + 1], b2z = pos[k3 + 2] - pos[j3 + 2];
      const b3x = pos[l3] - pos[k3], b3y = pos[l3 + 1] - pos[k3 + 1], b3z = pos[l3 + 2] - pos[k3 + 2];

      const b2Sq = b2x * b2x + b2y * b2y + b2z * b2z;
      if (b2Sq < 1e-14) return 0;
      const b2Len = Math.sqrt(b2Sq);
      const invB2 = 1.0 / b2Len;

      // n1 = b1 x b2, n2 = b2 x b3
      const n1x = b1y * b2z - b1z * b2y;
      const n1y = b1z * b2x - b1x * b2z;
      const n1z = b1x * b2y - b1y * b2x;

      const n2x = b2y * b3z - b2z * b3y;
      const n2y = b2z * b3x - b2x * b3z;
      const n2z = b2x * b3y - b2y * b3x;

      const n1Sq = n1x * n1x + n1y * n1y + n1z * n1z;
      const n2Sq = n2x * n2x + n2y * n2y + n2z * n2z;
      if (n1Sq < 1e-14 || n2Sq < 1e-14) return 0;

      // IUPAC sign: sin(phi) ~ b2_hat . (n1 x n2), cos(phi) ~ n1 . n2
      const n12x = n1y * n2z - n1z * n2y;
      const n12y = n1z * n2x - n1x * n2z;
      const n12z = n1x * n2y - n1y * n2x;

      const y = (b2x * n12x + b2y * n12y + b2z * n12z) * invB2;
      const x = n1x * n2x + n1y * n2y + n1z * n2z;
      const phi = Math.atan2(y, x);

      let energy = 0;
      let dEdPhi;
      if (isImproper) {
        const dPhi = wrapAngle(phi - phi0);
        if (computeEnergy) energy = 0.5 * K * dPhi * dPhi;
        dEdPhi = K * dPhi;
      } else {
        const arg = n * phi - phi0;
        if (computeEnergy) energy = K * (1.0 + Math.cos(arg));
        dEdPhi = -K * n * Math.sin(arg);
      }

      // With IUPAC phi: d(phi)/dr_i = -(|b2|/|n1|^2) * n1, d(phi)/dr_l = +(|b2|/|n2|^2) * n2
      // So F_i = -dE/dphi * d(phi)/dr_i = +dEdPhi * (|b2|/|n1|^2) * n1
      //    F_l = -dE/dphi * d(phi)/dr_l = -dEdPhi * (|b2|/|n2|^2) * n2
      const sI = dEdPhi * b2Len / n1Sq;
      const sL = -dEdPhi * b2Len / n2Sq;

      const fix = sI * n1x, fiy = sI * n1y, fiz = sI * n1z;
      const flx = sL * n2x, fly = sL * n2y, flz = sL * n2z;

      const invB2Sq = 1.0 / b2Sq;
      const dj = (b1x * b2x + b1y * b2y + b1z * b2z) * invB2Sq;
      const dk = (b3x * b2x + b3y * b2y + b3z * b2z) * invB2Sq;

      const fjx = -(1.0 + dj) * fix + dk * flx;
      const fjy = -(1.0 + dj) * fiy + dk * fly;
      const fjz = -(1.0 + dj) * fiz + dk * flz;

      const fkx = dj * fix - (1.0 + dk) * flx;
      const fky = dj * fiy - (1.0 + dk) * fly;
      const fkz = dj * fiz - (1.0 + dk) * flz;

      force[i3] += fix; force[i3 + 1] += fiy; force[i3 + 2] += fiz;
      force[j3] += fjx; force[j3 + 1] += fjy; force[j3 + 2] += fjz;
      force[k3] += fkx; force[k3 + 1] += fky; force[k3 + 2] += fkz;
      force[l3] += flx; force[l3 + 1] += fly; force[l3 + 2] += flz;

      return energy;
    }

    // Force-shifted soft-core LJ + Force-shifted Debye-Huckel Coulomb (zero allocations)
    _applyNonBondedPair(a3, b3, dx, dy, dz, r2, pairIdx, qProd, kappa, computeEnergy) {
      const force = this.force;
      const r = Math.sqrt(r2);
      const invR = r > 1e-10 ? 1.0 / r : 1e10;

      // 1. Force-shifted soft-core Lennard-Jones (or repulsive-only WCA when rCut = 2^(1/6)*sigma)
      let fScalar = 0; // positive = repulsive (pushes A toward -d, B toward +d)
      let energy = 0;

      if (r2 < PAIR_RCUT2[pairIdx]) {
        const sigma = PAIR_SIGMA[pairIdx];
        const eps = PAIR_EPS[pairIdx];
        const rSoft = PAIR_SOFT_R[pairIdx];
        const fCut = PAIR_F_CUT[pairIdx];
        const rCutP = PAIR_RCUT[pairIdx];

        if (r < rSoft) {
          // Strictly repulsive linear ramp as r -> 0: |F(r)| = fSoft * (1 + 2*(1 - r/rSoft))
          const fSoft = PAIR_F_SOFT[pairIdx];
          const drs = rSoft - r;
          fScalar = fSoft * (1.0 + 2.0 * drs / rSoft);
          if (computeEnergy) {
            const srS = sigma / rSoft;
            const srS2 = srS * srS;
            const srS6 = srS2 * srS2 * srS2;
            const uSoft = 4.0 * eps * (srS6 * srS6 - srS6);
            const srC = sigma / rCutP;
            const srC2 = srC * srC;
            const srC6 = srC2 * srC2 * srC2;
            const uCut = 4.0 * eps * (srC6 * srC6 - srC6);
            const uSfAtSoft = (uSoft - uCut) + (rSoft - rCutP) * fCut;
            energy += uSfAtSoft + fSoft * drs + (fSoft / rSoft) * drs * drs;
          }
        } else {
          const sr = sigma * invR;
          const sr2 = sr * sr;
          const sr6 = sr2 * sr2 * sr2;
          const sr12 = sr6 * sr6;
          fScalar = 24.0 * eps * (2.0 * sr12 - sr6) * invR - fCut;
          if (computeEnergy) {
            const srC = sigma / rCutP;
            const srC2 = srC * srC;
            const srC6 = srC2 * srC2 * srC2;
            const uCut = 4.0 * eps * (srC6 * srC6 - srC6);
            energy += (4.0 * eps * (sr12 - sr6) - uCut) + (r - rCutP) * fCut;
          }
        }
      }

      // 2. Force-shifted Debye-Huckel Coulomb (proper 1/r^2 decay!)
      if (qProd !== 0) {
        const pref = COUL_SCALE * qProd;
        if (r < COUL_SOFT_R) {
          fScalar += pref * COUL_F_SOFT_UNIT;
          if (computeEnergy) {
            const uAtSoft = (Math.exp(-kappa * COUL_SOFT_R) / COUL_SOFT_R) -
              (Math.exp(-kappa * COUL_RCUT) / COUL_RCUT) + (COUL_SOFT_R - COUL_RCUT) * COUL_F_CUT_UNIT;
            energy += pref * (uAtSoft + COUL_F_SOFT_UNIT * (COUL_SOFT_R - r));
          }
        } else {
          const expK = Math.exp(-kappa * r);
          const fUnit = expK * (invR * invR + kappa * invR) - COUL_F_CUT_UNIT;
          fScalar += pref * fUnit;
          if (computeEnergy) {
            const uCutC = Math.exp(-kappa * COUL_RCUT) / COUL_RCUT;
            energy += pref * ((expK * invR - uCutC) + (r - COUL_RCUT) * COUL_F_CUT_UNIT);
          }
        }
      }

      // F_A = -fScalar * (d / r), F_B = +fScalar * (d / r)
      const fOverR = fScalar * invR;
      const fx = fOverR * dx;
      const fy = fOverR * dy;
      const fz = fOverR * dz;

      force[a3] -= fx; force[a3 + 1] -= fy; force[a3 + 2] -= fz;
      force[b3] += fx; force[b3 + 1] += fy; force[b3 + 2] += fz;

      return energy;
    }

    // ─── Mass-Weighted SHAKE & RATTLE Bond Constraints ───

    enforcePositionConstraints(iterations) {
      const nCon = this.nConstraints;
      if (nCon === 0) return;
      const pos = this.pos;
      const conI = this.conI, conJ = this.conJ, conR0 = this.conR0;
      const conWA = this.conWA, conWB = this.conWB;

      for (let it = 0; it < iterations; it++) {
        let maxErr = 0;
        for (let k = 0; k < nCon; k++) {
          const i3 = conI[k] * 3;
          const j3 = conJ[k] * 3;
          const dx = pos[j3] - pos[i3];
          const dy = pos[j3 + 1] - pos[i3 + 1];
          const dz = pos[j3 + 2] - pos[i3 + 2];
          const r = Math.sqrt(dx * dx + dy * dy + dz * dz);
          if (r < 1e-10) continue;
          const err = r - conR0[k];
          const absErr = err < 0 ? -err : err;
          if (absErr > maxErr) maxErr = absErr;
          const corr = err / r;
          const wA = conWA[k] * corr;
          const wB = conWB[k] * corr;
          pos[i3] += wA * dx; pos[i3 + 1] += wA * dy; pos[i3 + 2] += wA * dz;
          pos[j3] -= wB * dx; pos[j3 + 1] -= wB * dy; pos[j3 + 2] -= wB * dz;
        }
        if (maxErr < 1e-6) break;
      }
    }

    enforceVelocityConstraints(iterations) {
      const nCon = this.nConstraints;
      if (nCon === 0) return;
      const pos = this.pos;
      const vel = this.vel;
      const conI = this.conI, conJ = this.conJ;
      const conWA = this.conWA, conWB = this.conWB;

      for (let it = 0; it < iterations; it++) {
        let maxProj = 0;
        for (let k = 0; k < nCon; k++) {
          const i3 = conI[k] * 3;
          const j3 = conJ[k] * 3;
          const dx = pos[j3] - pos[i3];
          const dy = pos[j3 + 1] - pos[i3 + 1];
          const dz = pos[j3 + 2] - pos[i3 + 2];
          const r2 = dx * dx + dy * dy + dz * dz;
          if (r2 < 1e-12) continue;

          const dvx = vel[j3] - vel[i3];
          const dvy = vel[j3 + 1] - vel[i3 + 1];
          const dvz = vel[j3 + 2] - vel[i3 + 2];
          const proj = (dvx * dx + dvy * dy + dvz * dz) / r2;
          const absProj = proj < 0 ? -proj : proj;
          if (absProj > maxProj) maxProj = absProj;

          const wA = conWA[k] * proj;
          const wB = conWB[k] * proj;
          vel[i3] += wA * dx; vel[i3 + 1] += wA * dy; vel[i3 + 2] += wA * dz;
          vel[j3] -= wB * dx; vel[j3 + 1] -= wB * dy; vel[j3 + 2] -= wB * dz;
        }
        if (maxProj < 1e-6) break;
      }
    }

    // ─── BAOAB Langevin Integrator (Single Force Evaluation / Substep) ───

    integrateSubstep() {
      const N = this.nBeads;
      const pos = this.pos;
      const vel = this.vel;
      const force = this.force;
      const invMass = this.invMass;
      const dt = SIM.dt;
      const halfDt = 0.5 * dt;
      const temp = this.currentTemp();
      const c = Math.exp(-SIM.gamma * dt);
      const noiseFactor = Math.sqrt(Math.max(0, SIM.kB * temp * (1.0 - c * c)));
      const maxS = SIM.maxSpeed;
      const maxS2 = maxS * maxS;
      const hardR = SIM.hardBoxRadius;

      // B (half kick) + A (half drift)
      for (let i = 0; i < N; i++) {
        const i3 = i * 3;
        const hIm = halfDt * invMass[i];
        const vx = vel[i3] + hIm * force[i3];
        const vy = vel[i3 + 1] + hIm * force[i3 + 1];
        const vz = vel[i3 + 2] + hIm * force[i3 + 2];

        pos[i3] += halfDt * vx;
        pos[i3 + 1] += halfDt * vy;
        pos[i3 + 2] += halfDt * vz;

        // O (exact Ornstein-Uhlenbeck thermostat step)
        const sNoise = noiseFactor * Math.sqrt(invMass[i]);
        let nvx = c * vx + sNoise * this.gauss();
        let nvy = c * vy + sNoise * this.gauss();
        let nvz = c * vz + sNoise * this.gauss();

        const v2 = nvx * nvx + nvy * nvy + nvz * nvz;
        if (v2 > maxS2) {
          const s = maxS / Math.sqrt(v2);
          nvx *= s; nvy *= s; nvz *= s;
        }

        vel[i3] = nvx;
        vel[i3 + 1] = nvy;
        vel[i3 + 2] = nvz;

        // A (second half drift)
        pos[i3] += halfDt * nvx;
        pos[i3 + 1] += halfDt * nvy;
        pos[i3 + 2] += halfDt * nvz;

        // Safety clamp against extreme excursions
        if (pos[i3] > hardR) pos[i3] = hardR; else if (pos[i3] < -hardR) pos[i3] = -hardR;
        if (pos[i3 + 1] > hardR) pos[i3 + 1] = hardR; else if (pos[i3 + 1] < -hardR) pos[i3 + 1] = -hardR;
        if (pos[i3 + 2] > hardR) pos[i3 + 2] = hardR; else if (pos[i3 + 2] < -hardR) pos[i3 + 2] = -hardR;
      }

      // Enforce bond constraints (SHAKE) and apply constraint impulse to velocities
      if (this.nConstraints > 0) {
        // Track pre-constraint positions via direct velocity correction after SHAKE
        // (For small dt, RATTLE after the second B kick enforces exact tangent velocity)
        this.enforcePositionConstraints(SIM.constraintIters);
      }

      // Evaluate forces at updated positions
      this.computeForces(false);

      // B (second half kick)
      let sumKE = 0;
      for (let i = 0; i < N; i++) {
        const i3 = i * 3;
        const im = invMass[i];
        const hIm = halfDt * im;
        const vx = vel[i3] + hIm * force[i3];
        const vy = vel[i3 + 1] + hIm * force[i3 + 1];
        const vz = vel[i3 + 2] + hIm * force[i3 + 2];
        vel[i3] = vx;
        vel[i3 + 1] = vy;
        vel[i3 + 2] = vz;
        sumKE += 0.5 * (vx * vx + vy * vy + vz * vz) / im;
      }

      // RATTLE velocity projection
      if (this.nConstraints > 0) {
        this.enforceVelocityConstraints(SIM.constraintIters);
        // Recompute kinetic energy after velocity projection
        sumKE = 0;
        for (let i = 0; i < N; i++) {
          const i3 = i * 3;
          const vx = vel[i3], vy = vel[i3 + 1], vz = vel[i3 + 2];
          sumKE += 0.5 * (vx * vx + vy * vy + vz * vz) / invMass[i];
        }
      }

      const dof = Math.max(1, 3 * N - this.nConstraints);
      this.lastMetrics.kineticTempK = (2.0 * sumKE) / (dof * SIM.kB);
      this.timePs += dt;
    }

    stepFrame(substeps) {
      const nSub = substeps || SIM.substepsPerFrame;
      for (let s = 0; s < nSub; s++) {
        this.integrateSubstep();
      }
      this.cycle += 1;
    }

    // Compute centered COM (for smooth camera framing without shifting physics coordinates)
    getCenterOfMass(out) {
      const N = this.nBeads;
      const pos = this.pos;
      let sx = 0, sy = 0, sz = 0;
      for (let i = 0; i < N; i++) {
        const i3 = i * 3;
        sx += pos[i3]; sy += pos[i3 + 1]; sz += pos[i3 + 2];
      }
      const invN = N > 0 ? 1.0 / N : 0;
      out[0] = sx * invN;
      out[1] = sy * invN;
      out[2] = sz * invN;
      return out;
    }
  }

  const exported = {
    SIM,
    BEAD_TYPES,
    BEAD_TYPE_INDEX,
    PAIR_EPS,
    PAIR_SIGMA,
    MARTINI_RESIDUES,
    BB_PARAMS,
    MartiniSimulation
  };

  if (typeof module !== "undefined" && module.exports) {
    module.exports = exported;
  } else {
    globalScope.MartiniSim = exported;
  }
})(typeof window !== "undefined" ? window : globalThis);
