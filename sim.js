(function (globalScope) {
  "use strict";

  const DEG = Math.PI / 180;
  const CHAIN_IDS = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789";

  // ─── Simulation Parameters (Dry MARTINI 3 native units) ───
  // Units: length = nm, energy = kJ/mol, time = ps, mass = amu (g/mol), T = K
  // Exact unit identity: 1 kJ / (mol * nm * amu) = 1 nm / ps^2

  const SIM = {
    fragmentCount: 8,
    minResidues: 16,
    maxResidues: 24,
    substepsPerFrame: 8,       // 8 * 0.015 ps = 0.12 ps simulated per 60Hz frame (~7.2 ps/s)
    totalAnnealCycles: 1200,   // ~20s at 60 FPS: 400 K -> 300 K
    initialSpread: 4.8,        // nm
    dt: 0.015,                 // ps (stable for 36 amu Tiny beads & helical dihedrals)
    gamma: 1.5,                // 1/ps Langevin friction (smooth implicit-solvent damping)
    kB: 0.008314462618,        // kJ/(mol*K)
    fCoulomb: 138.935458,      // kJ*nm/(mol*e^2)
    tempStart: 400,            // K
    tempEnd: 300,              // K
    dropletRadius: 6.0,        // nm (soft harmonic spherical confinement)
    dropletK: 18.0,            // kJ/(mol*nm^2)
    carbonAttractionScale: 0.45, // balances denser fullerene lattice for reversible pi-stacking
    hardBoxRadius: 9.5,        // nm (safety clamp only)
    ljCutoff: 1.1,             // nm (standard MARTINI 3 cutoff!)
    dielectric: 25.0,          // effective implicit-solvent dielectric for Dry MARTINI 3
    debyeKappa: 1.0,           // 1/nm (~100 mM physiological ionic strength)
    cellSize: 1.2,             // nm (>= ljCutoff)
    constraintIters: 10,
    minimizationSteps: 120,
    maxForce: 25000,           // kJ/(mol*nm) safety cap
    maxSpeed: 5.0              // nm/ps safety cap
  };

  // ─── MARTINI 3 Bead Types: Regular (R), Small (S), and Tiny (T) ───
  // Based on Souza et al., Nature Methods 18, 382–388 (2021).
  // 21 base chemical classes x 3 sizes (R = 72 amu, S = 54 amu, T = 36 amu) = 63 bead types.
  //
  // Base chemical classes:
  //   0..5   Polar:        P6, P5, P4, P3, P2, P1
  //   6..11  Nonpolar/HB:  N6, N6d, N6a, N4, N3, N1
  //   12..17 Apolar:       C6, C5, C4, C3, C2, C1
  //   18..20 Charged:      Q5n (-1), Q4p (+1), Q3p (+1)  [+ Q5p (+1) mapped via Q4p/Q5p]

  const BASE_TYPES = [
    "P6", "P5", "P4", "P3", "P2", "P1",          // 0..5   Polar (P2 = coil/beta BB)
    "N6", "N6d", "N6a", "N4", "N3", "N1",        // 6..11  Intermediate / H-bonding
    "C6", "C5", "C4", "C3", "C2", "C1",          // 12..17 Apolar / Aromatic (C5,C4) / Aliphatic (C1..C3)
    "Q5n", "Q5p", "Q4p", "Q3p"                   // 18..21 Charged (-1, +1, +1, +1)
  ];
  const NUM_BASE_TYPES = BASE_TYPES.length; // 22

  // Size classes: 0 = Regular (no prefix), 1 = Small ("S"), 2 = Tiny ("T")
  const SIZE_PREFIX = ["", "S", "T"];
  const SIZE_MASS = [72.0, 54.0, 36.0]; // amu (4-to-1, 3-to-1, 2-to-1 mapping)

  const BEAD_TYPES = [];
  const BEAD_TYPE_INDEX = {};
  for (let sc = 0; sc < 3; sc++) {
    for (let b = 0; b < NUM_BASE_TYPES; b++) {
      const name = SIZE_PREFIX[sc] + BASE_TYPES[b];
      BEAD_TYPE_INDEX[name] = BEAD_TYPES.length;
      BEAD_TYPES.push(name);
    }
  }
  const NUM_BEAD_TYPES = BEAD_TYPES.length; // 66

  function beadSizeClassFromTypeIdx(tIdx) {
    return (tIdx / NUM_BASE_TYPES) | 0; // 0 = R, 1 = S, 2 = T
  }

  function beadBaseFromTypeIdx(tIdx) {
    return tIdx % NUM_BASE_TYPES;
  }

  function beadMassFromTypeIdx(tIdx) {
    return SIZE_MASS[(tIdx / NUM_BASE_TYPES) | 0];
  }

  function beadChargeFromTypeIdx(tIdx) {
    const base = tIdx % NUM_BASE_TYPES;
    if (base === 18) return -1.0;                      // Q5n (ASP, GLU, C-term)
    if (base === 19 || base === 20 || base === 21) return 1.0; // Q5p, Q4p, Q3p (N-term, ARG, LYS)
    return 0.0;
  }

  // ─── MARTINI 3 Cross-Size Sigma & Epsilon Scaling (Souza et al. 2021) ───
  // R-R: 0.47 nm (1.00x), R-S: 0.43 nm (0.88x), R-T: 0.395 nm (0.78x)
  // S-S: 0.41 nm (0.82x), S-T: 0.365 nm (0.72x), T-T: 0.34 nm (0.65x)
  const SIZE_PAIR_SIGMA = [
    [0.470, 0.430, 0.395],
    [0.430, 0.410, 0.365],
    [0.395, 0.365, 0.340]
  ];
  const SIZE_PAIR_EPS_SCALE = [
    [1.00, 0.88, 0.78],
    [0.88, 0.82, 0.72],
    [0.78, 0.72, 0.65]
  ];

  // ─── Dry MARTINI 3 Implicit-Solvent Interaction Matrix ───
  // Adapted from MARTINI 3 (Souza et al., 2021) for implicit water:
  // - Hydrated polar/charged pairs (W) and polar-apolar pairs (R, SR) use purely repulsive WCA
  //   (truncated at r_min = 2^(1/6)*sigma, zero attractive tail) to model implicit hydration shells
  //   and eliminate irreversible protein over-aggregation.
  // - Hydrophobic pairs (C1..C5) and aromatic pi-stacking (TC5/TC4) keep calibrated reversible
  //   attractive wells (~0.6-1.15 kT) driving intramolecular hydrophobic cores and transient oligomers.
  // - Directional H-bond pairs (N6d-N6a, P2-P2 beta, N6-N6) receive specific H-bond stabilization.

  const DRY3_EPS = {
    H1: 2.9,   // Strong aliphatic hydrophobic core (C1-C1, C1-C2) ~1.16 kT
    H2: 2.6,   // Aromatic pi-stacking & hydrophobic (C5-C5, C4-C4, C2-C3) ~1.04 kT
    H3: 2.3,   // Moderate hydrophobic / H-bond donor-acceptor (N6d-N6a, C3-C5) ~0.92 kT
    HB: 2.1,   // Directional H-bonding (N6-N6, P1-N6, beta backbone pairing) ~0.84 kT
    M1: 1.5,   // Mild intermediate affinity (N4-N4, N3-C, P1-P1) ~0.60 kT
    M2: 1.0,   // Weak affinity (N1-N1, N3-N3) ~0.40 kT
    W:  2.0,   // Repulsive-only WCA (hydrated polar-polar / P-Q / Q-Q LJ)
    R:  2.0,   // Repulsive-only WCA (polar-apolar)
    SR: 2.0    // Super-repulsive WCA (strong polar/charged vs aliphatic C1-C2, sigma +0.08 nm)
  };
  const WCA_LEVELS = { W: true, R: true, SR: true };
  const TWO_SIXTH = Math.pow(2.0, 1.0 / 6.0);

  // Compute Dry MARTINI 3 chemical interaction level for base pair (a, b) in 0..21
  function basePairLevel(a, b) {
    const lo = a < b ? a : b;
    const hi = a < b ? b : a;

    // Group classification:
    // P: 0..5 (P6=0..P1=5), N: 6..11 (N6=6, N6d=7, N6a=8, N4=9, N3=10, N1=11),
    // C: 12..17 (C6=12, C5=13, C4=14, C3=15, C2=16, C1=17), Q: 18..21
    const isP = (x) => x <= 5;
    const isN = (x) => x >= 6 && x <= 11;
    const isC = (x) => x >= 12 && x <= 17;
    const isQ = (x) => x >= 18;

    // 1. Charged pairs: LJ is purely repulsive WCA (electrostatics handled via Debye-Huckel!)
    if (isQ(lo) || isQ(hi)) {
      if (isC(lo) || isC(hi)) {
        const c = isC(lo) ? lo : hi;
        return c >= 15 ? "SR" : "R"; // super-repulsive against C3..C1
      }
      if (isN(lo) || isN(hi)) {
        const n = isN(lo) ? lo : hi;
        // Mild ion-dipole affinity for strong H-bonding N6/N6d/N6a with opposite polarity
        if (n <= 8) return "M2";
      }
      return "W";
    }

    // 2. Polar-Polar (P-P): hydrated in implicit water -> WCA except mild P1-P1 / P2-P2 H-bonding
    if (isP(lo) && isP(hi)) {
      if (lo === 5 && hi === 5) return "M1"; // P1-P1 (weakly polar SER/THR/helix BB)
      if (lo === 4 && hi === 4) return "M2"; // P2-P2 (backbone amide mild H-bond)
      return "W";
    }

    // 3. Polar-Apolar (P-C): repulsive hydrophobic/hydrophilic demixing
    if (isP(lo) && isC(hi)) {
      if (lo <= 3 && hi >= 15) return "SR"; // P6..P3 vs C3..C1 super-repulsive!
      if (lo === 5 && hi <= 13) return "M2"; // P1 vs aromatic C6/C5 mild
      return "R";
    }

    // 4. Polar-Intermediate (P-N)
    if (isP(lo) && isN(hi)) {
      if (hi <= 8 && lo >= 4) return "M1"; // P2/P1 with H-bonding N6/N6d/N6a
      return "W";
    }

    // 5. Intermediate-Intermediate (N-N): directional donor/acceptor H-bonding!
    if (isN(lo) && isN(hi)) {
      if ((lo === 7 && hi === 8)) return "H3"; // N6d - N6a complementary H-bond!
      if (lo === 6 && hi <= 8) return "HB";    // N6 with N6/N6d/N6a
      if ((lo === 7 && hi === 7) || (lo === 8 && hi === 8)) return "W"; // donor-donor / acceptor-acceptor
      if (lo <= 9 && hi <= 9) return "M1";
      return "M2";
    }

    // 6. Intermediate-Apolar (N-C)
    if (isN(lo) && isC(hi)) {
      if (lo >= 10 && hi <= 14) return "M1"; // N3/N1 with aromatic C6..C4
      if (lo === 11 && hi >= 15) return "M1"; // N1 with aliphatic
      if (lo <= 8 && hi >= 16) return "R";    // H-bonding N6 vs C2/C1 repulsive
      return "M2";
    }

    // 7. Apolar-Apolar (C-C): hydrophobic core & aromatic pi-stacking!
    if (isC(lo) && isC(hi)) {
      if (lo >= 16 && hi >= 16) return "H1"; // C1-C1, C1-C2, C2-C2 strong aliphatic core
      if (lo >= 15 && hi >= 15) return "H2"; // C3 with C1..C3
      if (lo <= 14 && hi <= 14) return "H2"; // C6/C5/C4 aromatic pi-stacking (PHE/TYR/TRP/HIS/graphene!)
      return "H3";                           // aliphatic-aromatic packing
    }

    return "W";
  }

  // Precomputed 66x66 flat lookup tables (zero regex/string work in force loop!)
  const PAIR_EPS = new Float64Array(NUM_BEAD_TYPES * NUM_BEAD_TYPES);
  const PAIR_SIGMA = new Float64Array(NUM_BEAD_TYPES * NUM_BEAD_TYPES);
  const PAIR_RCUT = new Float64Array(NUM_BEAD_TYPES * NUM_BEAD_TYPES);
  const PAIR_RCUT2 = new Float64Array(NUM_BEAD_TYPES * NUM_BEAD_TYPES);
  const PAIR_SOFT_R = new Float64Array(NUM_BEAD_TYPES * NUM_BEAD_TYPES);
  const PAIR_F_SOFT = new Float64Array(NUM_BEAD_TYPES * NUM_BEAD_TYPES);
  const PAIR_F_CUT = new Float64Array(NUM_BEAD_TYPES * NUM_BEAD_TYPES);

  // Peptide-vs-dense-carbon-nanostructure tables
  const CARBON_EPS = new Float64Array(NUM_BEAD_TYPES * NUM_BEAD_TYPES);
  const CARBON_F_SOFT = new Float64Array(NUM_BEAD_TYPES * NUM_BEAD_TYPES);
  const CARBON_F_CUT = new Float64Array(NUM_BEAD_TYPES * NUM_BEAD_TYPES);

  (function buildPairTables() {
    for (let i = 0; i < NUM_BEAD_TYPES; i++) {
      const si = beadSizeClassFromTypeIdx(i);
      const bi = beadBaseFromTypeIdx(i);
      for (let j = 0; j < NUM_BEAD_TYPES; j++) {
        const sj = beadSizeClassFromTypeIdx(j);
        const bj = beadBaseFromTypeIdx(j);

        const level = basePairLevel(bi, bj);
        const isWca = !!WCA_LEVELS[level];
        let sigma = SIZE_PAIR_SIGMA[si][sj];
        if (level === "SR") sigma += 0.08; // MARTINI 3 super-repulsive polar-apolar bump

        // Apply authentic MARTINI 3 cross-size epsilon scaling for attractive pairs
        const eps = isWca ? DRY3_EPS[level] : DRY3_EPS[level] * SIZE_PAIR_EPS_SCALE[si][sj];

        // Purely repulsive WCA for hydrated polar/polar-apolar pairs: cutoff at r_min = 2^(1/6)*sigma
        const rCut = isWca ? sigma * TWO_SIXTH : SIM.ljCutoff;
        const invRCut = 1.0 / rCut;
        let fCut = 0.0;
        if (!isWca) {
          const srC = sigma * invRCut;
          const srC2 = srC * srC;
          const srC6 = srC2 * srC2 * srC2;
          fCut = 24.0 * eps * (2.0 * srC6 * srC6 - srC6) * invRCut;
        }

        // Soft-core onset at rSoft = 0.65 * sigma (continuous strictly repulsive ramp below rSoft)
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

        const cScale = isWca ? 1.0 : SIM.carbonAttractionScale;
        CARBON_EPS[idx] = eps * cScale;
        CARBON_F_CUT[idx] = fCut * cScale;
        CARBON_F_SOFT[idx] = fSoft * cScale;
      }
    }
  })();

  // Precomputed Debye-Huckel Coulomb cutoff shift constants
  const COUL_SCALE = SIM.fCoulomb / SIM.dielectric;
  const COUL_RCUT = SIM.ljCutoff;
  const COUL_F_CUT_UNIT = Math.exp(-SIM.debyeKappa * COUL_RCUT) *
    (1.0 / (COUL_RCUT * COUL_RCUT) + SIM.debyeKappa / COUL_RCUT);
  const COUL_SOFT_R = 0.30; // nm
  const COUL_F_SOFT_UNIT = Math.exp(-SIM.debyeKappa * COUL_SOFT_R) *
    (1.0 / (COUL_SOFT_R * COUL_SOFT_R) + SIM.debyeKappa / COUL_SOFT_R) - COUL_F_CUT_UNIT;

  // ─── MARTINI 3 Amino Acid Topologies (Souza et al. 2021) ───
  // Uses Regular (R), Small (S), and Tiny (T) beads with refined bond lengths,
  // 4-bead TYR phenol, 5-bead TRP indole, and Tiny-bead PHE/HIS rings!
  // Angles use G96 cosine-harmonic: V = 0.5 * K * (cos(theta) - cos(theta0))^2

  const MARTINI_RESIDUES = {
    GLY: {
      bbSizeOverride: "S", // MARTINI 3: GLY backbone is Small (SP2/SN4)
      beads: [{ name: "BB", type: null }],
      bonds: [], angles: [], impropers: []
    },
    ALA: {
      beads: [{ name: "BB", type: null }],
      bonds: [], angles: [], impropers: []
    },
    VAL: {
      beads: [{ name: "BB", type: null }, { name: "SC1", type: "SC2" }],
      bonds: [{ a: 0, b: 1, r0: 0.285, K: 6500 }],
      angles: [], impropers: []
    },
    LEU: {
      beads: [{ name: "BB", type: null }, { name: "SC1", type: "C1" }],
      bonds: [{ a: 0, b: 1, r0: 0.335, K: 6500 }],
      angles: [], impropers: []
    },
    ILE: {
      beads: [{ name: "BB", type: null }, { name: "SC1", type: "C1" }],
      bonds: [{ a: 0, b: 1, r0: 0.315, K: 6500 }],
      angles: [], impropers: []
    },
    PRO: {
      bbSizeOverride: "S", // MARTINI 3: PRO backbone is Small
      beads: [{ name: "BB", type: null }, { name: "SC1", type: "SC3" }],
      bonds: [{ a: 0, b: 1, r0: 0.295, K: 6500 }],
      angles: [], impropers: []
    },
    PHE: {
      // MARTINI 3: 3 Tiny TC5 beads in compact 0.240 nm benzene triangle
      beads: [
        { name: "BB", type: null },
        { name: "SC1", type: "TC5" },
        { name: "SC2", type: "TC5" },
        { name: "SC3", type: "TC5" }
      ],
      bonds: [
        { a: 0, b: 1, r0: 0.310, K: 6500 },
        { a: 1, b: 2, r0: 0.240, K: 0, constraint: true },
        { a: 1, b: 3, r0: 0.240, K: 0, constraint: true },
        { a: 2, b: 3, r0: 0.240, K: 0, constraint: true }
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
      // MARTINI 3: 3 Tiny TC4 ring beads + 1 Tiny TN6 phenolic hydroxyl bead!
      beads: [
        { name: "BB", type: null },
        { name: "SC1", type: "TC4" },
        { name: "SC2", type: "TC4" },
        { name: "SC3", type: "TC4" },
        { name: "SC4", type: "TN6" }
      ],
      bonds: [
        { a: 0, b: 1, r0: 0.310, K: 6000 },
        { a: 1, b: 2, r0: 0.240, K: 0, constraint: true },
        { a: 1, b: 3, r0: 0.240, K: 0, constraint: true },
        { a: 2, b: 3, r0: 0.240, K: 0, constraint: true },
        { a: 2, b: 4, r0: 0.220, K: 0, constraint: true },
        { a: 3, b: 4, r0: 0.220, K: 0, constraint: true }
      ],
      angles: [
        { a: 0, b: 1, c: 2, theta0: 150 * DEG, K: 50 },
        { a: 0, b: 1, c: 3, theta0: 150 * DEG, K: 50 }
      ],
      impropers: [
        { a: 0, b: 2, c: 3, d: 1, xi0: 0, K: 50 },
        { a: 1, b: 2, c: 3, d: 4, xi0: 0, K: 180 }
      ]
    },
    TRP: {
      // MARTINI 3: 5-bead Tiny bicyclic indole ring (TC5 + TN6d + TC5 + TC5 + TC5)
      beads: [
        { name: "BB", type: null },
        { name: "SC1", type: "TC5" },
        { name: "SC2", type: "TN6d" },
        { name: "SC3", type: "TC5" },
        { name: "SC4", type: "TC5" },
        { name: "SC5", type: "TC5" }
      ],
      bonds: [
        { a: 0, b: 1, r0: 0.300, K: 5500 },
        // 5-membered pyrrole triangle (1-2-3)
        { a: 1, b: 2, r0: 0.235, K: 0, constraint: true },
        { a: 1, b: 3, r0: 0.235, K: 0, constraint: true },
        { a: 2, b: 3, r0: 0.235, K: 0, constraint: true },
        // Fused 6-membered benzene wing (2-3-4-5)
        { a: 2, b: 4, r0: 0.240, K: 0, constraint: true },
        { a: 3, b: 4, r0: 0.240, K: 0, constraint: true },
        { a: 3, b: 5, r0: 0.240, K: 0, constraint: true },
        { a: 4, b: 5, r0: 0.240, K: 0, constraint: true }
      ],
      angles: [
        { a: 0, b: 1, c: 2, theta0: 145 * DEG, K: 50 },
        { a: 0, b: 1, c: 3, theta0: 95 * DEG, K: 50 }
      ],
      impropers: [
        { a: 1, b: 2, c: 3, d: 4, xi0: 0, K: 180 },
        { a: 2, b: 3, c: 4, d: 5, xi0: 0, K: 180 },
        { a: 0, b: 2, c: 3, d: 1, xi0: 0, K: 50 }
      ]
    },
    SER: {
      beads: [{ name: "BB", type: null }, { name: "SC1", type: "SP1" }],
      bonds: [{ a: 0, b: 1, r0: 0.255, K: 6500 }],
      angles: [], impropers: []
    },
    THR: {
      beads: [{ name: "BB", type: null }, { name: "SC1", type: "SP1" }],
      bonds: [{ a: 0, b: 1, r0: 0.265, K: 6500 }],
      angles: [], impropers: []
    },
    CYS: {
      beads: [{ name: "BB", type: null }, { name: "SC1", type: "SC6" }],
      bonds: [{ a: 0, b: 1, r0: 0.295, K: 6500 }],
      angles: [], impropers: []
    },
    MET: {
      beads: [{ name: "BB", type: null }, { name: "SC1", type: "C5" }],
      bonds: [{ a: 0, b: 1, r0: 0.370, K: 3000 }],
      angles: [], impropers: []
    },
    ASP: {
      beads: [{ name: "BB", type: null }, { name: "SC1", type: "SQ5n" }],
      bonds: [{ a: 0, b: 1, r0: 0.305, K: 6500 }],
      angles: [], impropers: []
    },
    GLU: {
      beads: [{ name: "BB", type: null }, { name: "SC1", type: "Q5n" }],
      bonds: [{ a: 0, b: 1, r0: 0.380, K: 5000 }],
      angles: [], impropers: []
    },
    ASN: {
      beads: [{ name: "BB", type: null }, { name: "SC1", type: "SP4" }],
      bonds: [{ a: 0, b: 1, r0: 0.310, K: 5500 }],
      angles: [], impropers: []
    },
    GLN: {
      beads: [{ name: "BB", type: null }, { name: "SC1", type: "P4" }],
      bonds: [{ a: 0, b: 1, r0: 0.380, K: 5000 }],
      angles: [], impropers: []
    },
    LYS: {
      // MARTINI 3: SC3 + SQ3p (compact 3-to-1 beads)
      beads: [
        { name: "BB", type: null },
        { name: "SC1", type: "SC3" },
        { name: "SC2", type: "SQ3p" }
      ],
      bonds: [
        { a: 0, b: 1, r0: 0.320, K: 5000 },
        { a: 1, b: 2, r0: 0.275, K: 5000 }
      ],
      angles: [
        { a: 0, b: 1, c: 2, theta0: 150 * DEG, K: 25 }
      ],
      impropers: []
    },
    ARG: {
      // MARTINI 3: SC3 + SQ4p (guanidinium)
      beads: [
        { name: "BB", type: null },
        { name: "SC1", type: "SC3" },
        { name: "SC2", type: "SQ4p" }
      ],
      bonds: [
        { a: 0, b: 1, r0: 0.320, K: 5000 },
        { a: 1, b: 2, r0: 0.330, K: 5000 }
      ],
      angles: [
        { a: 0, b: 1, c: 2, theta0: 150 * DEG, K: 25 }
      ],
      impropers: []
    },
    HIS: {
      // MARTINI 3: 3 Tiny imidazole beads with distinct H-bond donor/acceptor (TN6d, TN6a)
      beads: [
        { name: "BB", type: null },
        { name: "SC1", type: "TC4" },
        { name: "SC2", type: "TN6d" },
        { name: "SC3", type: "TN6a" }
      ],
      bonds: [
        { a: 0, b: 1, r0: 0.310, K: 6500 },
        { a: 1, b: 2, r0: 0.220, K: 0, constraint: true },
        { a: 1, b: 3, r0: 0.220, K: 0, constraint: true },
        { a: 2, b: 3, r0: 0.220, K: 0, constraint: true }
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

  // MARTINI 3 secondary-structure backbone parameters:
  //   helix: self-satisfied backbone H-bonds -> N3 (R) / SN3 (GLY/PRO), constraint 0.310 nm, 96 deg, +60 deg RH
  //   beta:  H-bond-capable backbone -> N6 (R) / SN6 (GLY/PRO), 0.350 nm, 134 deg, extended
  //   coil:  solvated polar backbone -> P2 (R) / SP2 (GLY/PRO), 0.350 nm, 127 deg
  const BB_PARAMS = {
    helix: {
      bbType: "N3",
      bond: { r0: 0.310, K: 0, constraint: true },
      angle: { theta0: 96 * DEG, K: 700 },
      dihedral: { n: 1, phi0: -120 * DEG, K: 400 },
      initDih: 60 * DEG
    },
    beta: {
      bbType: "N6",
      bond: { r0: 0.350, K: 1250, constraint: false },
      angle: { theta0: 134 * DEG, K: 25 },
      dihedral: { n: 1, phi0: 0 * DEG, K: 15 },
      initDih: 165 * DEG
    },
    coil: {
      bbType: "P2",
      bond: { r0: 0.350, K: 1250, constraint: false },
      angle: { theta0: 127 * DEG, K: 25 },
      dihedral: null,
      initDih: null
    }
  };

  // Sequence-propensity pools (rich aromatic & amphipathic representation to showcase MARTINI 3 T-bead rings!)
  const HYDROPHOBIC_HELIX = ["LEU", "ILE", "ALA", "VAL", "MET", "PHE", "TRP", "TYR"];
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

  function pick(rng, arr) { return arr[Math.floor(rng() * arr.length)]; }
  function randRange(rng, lo, hi) { return lo + rng() * (hi - lo); }
  function randInt(rng, lo, hi) { return Math.floor(randRange(rng, lo, hi + 1)); }

  function randomUnitVec(rng) {
    const u = rng();
    const z = 2 * rng() - 1;
    const r = Math.sqrt(Math.max(0, 1 - z * z));
    const phi = 2 * Math.PI * u;
    return [r * Math.cos(phi), r * Math.sin(phi), z];
  }

  function clamp(x, lo, hi) { return x < lo ? lo : x > hi ? hi : x; }
  function smoothstep(t) { const x = clamp(t, 0, 1); return x * x * (3 - 2 * x); }
  function wrapAngle(a) {
    while (a > Math.PI) a -= 2 * Math.PI;
    while (a < -Math.PI) a += 2 * Math.PI;
    return a;
  }

  // ─── Peptide Architecture Generator ───

  function generatePeptideMotif(rng, fragIdx) {
    const nRes = randInt(rng, SIM.minResidues, SIM.maxResidues);
    const ss = new Array(nRes);
    const resTypes = new Array(nRes);

    const archRoll = (fragIdx % 3 === 0) ? 0 : (fragIdx % 3 === 1) ? 1 : (rng() < 0.55 ? 0 : 2);

    if (archRoll === 0) {
      if (nRes >= 20 && rng() < 0.55) {
        const turnStart = Math.floor(nRes / 2) - 1;
        const turnEnd = turnStart + 3;
        for (let r = 0; r < nRes; r++) {
          if (r === 0 || r === nRes - 1 || (r >= turnStart && r < turnEnd)) {
            ss[r] = "coil";
            resTypes[r] = pick(rng, TURN_COIL);
          } else {
            ss[r] = "helix";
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
      const mid = Math.floor(nRes / 2);
      const turnStart = mid - 1;
      const turnEnd = mid + 2;
      for (let r = 0; r < nRes; r++) {
        if (r === 0 || r === nRes - 1 || (r >= turnStart && r < turnEnd)) {
          ss[r] = "coil";
          resTypes[r] = pick(rng, TURN_COIL);
        } else {
          ss[r] = "beta";
          const isHydro = (r % 2 === 0);
          resTypes[r] = pick(rng, isHydro ? HYDROPHOBIC_BETA : POLAR_BETA);
        }
      }
    } else {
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

  // ─── Core Dry MARTINI 3 MD Engine (Flat SoA TypedArrays) ───

  class MartiniSimulation {
    constructor(seed, nanostructure) {
      this.seed = (seed >>> 0) || 1;
      this.nanostructure = nanostructure || null;
      this.rng = createRng(this.seed);
      this.cycle = 0;
      this.timePs = 0;

      // Per-bead SoA arrays
      this.nBeads = 0;
      this.pos = new Float64Array(0);
      this.vel = new Float64Array(0);
      this.force = new Float64Array(0);
      this.invMass = new Float64Array(0);
      this.charge = new Float64Array(0);
      this.typeIdx = new Uint8Array(0);
      this.sizeClass = new Uint8Array(0);   // 0 = Regular, 1 = Small, 2 = Tiny (MARTINI 3!)
      this.chainIdx = new Uint16Array(0);
      this.resIdx = new Uint16Array(0);
      this.isBB = new Uint8Array(0);
      this.isSmall = new Uint8Array(0);     // legacy convenience (sizeClass >= 1)
      this.gradT = new Float32Array(0);

      this.chains = [];

      // Bonded SoA arrays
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

      // Visual bond topology
      this.nVisBonds = 0;
      this.visBondI = new Int32Array(0);
      this.visBondJ = new Int32Array(0);
      this.visBondIsBB = new Uint8Array(0);

      // Flat O(1) exclusion matrix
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

      this._hasSpareGauss = false;
      this._spareGauss = 0;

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
          const resName = resTypes[r];
          const resDef = MARTINI_RESIDUES[resName];

          // Resolve MARTINI 3 backbone bead type (zwitterionic Q5p/Q5n termini; Small BB for GLY/PRO)
          let bbTypeStr;
          if (r === 0) bbTypeStr = resDef.bbSizeOverride === "S" ? "SQ5p" : "Q5p";
          else if (r === nRes - 1) bbTypeStr = resDef.bbSizeOverride === "S" ? "SQ5n" : "Q5n";
          else {
            const baseBB = BB_PARAMS[ss[r]].bbType;
            bbTypeStr = resDef.bbSizeOverride === "S" ? ("S" + baseBB) : baseBB;
          }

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

          // Intra-residue exclusions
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
            // Visual bonds: omit redundant internal cross-diagonal on TRP (3-4) to show crisp bicyclic ring
            const isInternalDiag = (resName === "TRP" && bd.a === 3 && bd.b === 4);
            if (!isInternalDiag) {
              visBondsTmp.push({ i: gi, j: gj, isBB: 0 });
            }
          }

          // Intra-residue angles
          for (let k = 0; k < resDef.angles.length; k++) {
            const an = resDef.angles[k];
            anglesTmp.push({
              i: bbIdx + an.a, j: bbIdx + an.b, k: bbIdx + an.c,
              cos0: Math.cos(an.theta0), K: an.K
            });
          }

          // Intra-residue improper dihedrals (aromatic planarity)
          for (let k = 0; k < resDef.impropers.length; k++) {
            const im = resDef.impropers[k];
            impsTmp.push({
              i: bbIdx + im.a, j: bbIdx + im.b, k: bbIdx + im.c, l: bbIdx + im.d,
              xi0: im.xi0, K: im.K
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
            cos0: Math.cos(bbp.angle.theta0), K: bbp.angle.K
          });
          exclPairs.push([gi, gk]);
        }

        for (let r = 0; r < nRes - 3; r++) {
          const bbp = BB_PARAMS[ss[r + 1]];
          if (bbp.dihedral) {
            dihsTmp.push({
              i: bbGlobalIdx[r], j: bbGlobalIdx[r + 1], k: bbGlobalIdx[r + 2], l: bbGlobalIdx[r + 3],
              n: bbp.dihedral.n, phi0: bbp.dihedral.phi0, K: bbp.dihedral.K
            });
          }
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

        // 4. Place sidechain coordinates cleanly outward from backbone (including 4-bead TYR & 5-bead TRP!)
        this._placeChainSidechains(beadsTmp, bbGlobalIdx, nRes, resTypes);

        // 5. Place chain into a strictly clash-free 3D rigid pose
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
      this.sizeClass = new Uint8Array(N);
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
        const sc = beadSizeClassFromTypeIdx(b.typeIdx);
        this.sizeClass[i] = sc;
        this.invMass[i] = 1.0 / beadMassFromTypeIdx(b.typeIdx);
        this.charge[i] = beadChargeFromTypeIdx(b.typeIdx);
        this.chainIdx[i] = b.chainIdx;
        this.resIdx[i] = b.resIdx;
        this.isBB[i] = b.isBB;
        this.isSmall[i] = sc >= 1 ? 1 : 0;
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

      // Flat O(1) exclusion matrix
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

      if (!this.nanostructure) this._recenterCOM();

      this.minimize(SIM.minimizationSteps);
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

      for (let r = 3; r < nRes; r++) {
        const prev3 = beadsTmp[bbGlobalIdx[r - 3]].pos;
        const prev2 = beadsTmp[bbGlobalIdx[r - 2]].pos;
        const prev1 = beadsTmp[bbGlobalIdx[r - 1]].pos;
        const bbpPrev = BB_PARAMS[ss[r - 1]];
        const bbpDih = BB_PARAMS[ss[r - 2]];

        const bondLen = bbpPrev.bond.r0;
        const theta = bbpPrev.angle.theta0;

        const b1x = prev2[0] - prev3[0], b1y = prev2[1] - prev3[1], b1z = prev2[2] - prev3[2];
        const b2x = prev1[0] - prev2[0], b2y = prev1[1] - prev2[1], b2z = prev1[2] - prev2[2];
        const b2L = Math.hypot(b2x, b2y, b2z) || 1;
        const ux = b2x / b2L, uy = b2y / b2L, uz = b2z / b2L;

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

        const mx = ny * uz - nz * uy;
        const my = nz * ux - nx * uz;
        const mz = nx * uy - ny * ux;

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
        pos[0] = bestX; pos[1] = bestY; pos[2] = bestZ;
      }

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
      for (let r = 0; r < nRes; r++) {
        const resName = resTypes[r];
        const resDef = MARTINI_RESIDUES[resName];
        if (resDef.beads.length <= 1) continue;

        const bbIdx = bbGlobalIdx[r];
        const bbPos = beadsTmp[bbIdx].pos;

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

        let bx = oy * tz - oz * ty;
        let by = oz * tx - ox * tz;
        let bz = ox * ty - oy * tx;
        const bL = Math.hypot(bx, by, bz) || 1;
        bx /= bL; by /= bL; bz /= bL;

        // Place SC1
        const d1 = resDef.bonds[0] ? resDef.bonds[0].r0 : 0.30;
        const sc1Pos = beadsTmp[bbIdx + 1].pos;
        sc1Pos[0] = bbPos[0] + ox * d1;
        sc1Pos[1] = bbPos[1] + oy * d1;
        sc1Pos[2] = bbPos[2] + oz * d1;

        const nB = resDef.beads.length;
        if (nB === 3) {
          // Linear 2-bead sidechain (LYS, ARG)
          const d2 = resDef.bonds[1] ? resDef.bonds[1].r0 : 0.28;
          const sc2Pos = beadsTmp[bbIdx + 2].pos;
          sc2Pos[0] = sc1Pos[0] + (ox * 0.866 + bx * 0.5) * d2;
          sc2Pos[1] = sc1Pos[1] + (oy * 0.866 + by * 0.5) * d2;
          sc2Pos[2] = sc1Pos[2] + (oz * 0.866 + bz * 0.5) * d2;
        } else if (nB === 4) {
          // Planar equilateral Tiny-bead triangle (PHE = 0.240 nm, HIS = 0.220 nm)
          const s = resDef.bonds[1] ? resDef.bonds[1].r0 : 0.240;
          const c30 = Math.cos(30 * DEG), s30 = Math.sin(30 * DEG);
          const sc2Pos = beadsTmp[bbIdx + 2].pos;
          const sc3Pos = beadsTmp[bbIdx + 3].pos;
          sc2Pos[0] = sc1Pos[0] + (ox * c30 + bx * s30) * s;
          sc2Pos[1] = sc1Pos[1] + (oy * c30 + by * s30) * s;
          sc2Pos[2] = sc1Pos[2] + (oz * c30 + bz * s30) * s;
          sc3Pos[0] = sc1Pos[0] + (ox * c30 - bx * s30) * s;
          sc3Pos[1] = sc1Pos[1] + (oy * c30 - by * s30) * s;
          sc3Pos[2] = sc1Pos[2] + (oz * c30 - bz * s30) * s;
        } else if (nB === 5 && resName === "TYR") {
          // MARTINI 3 TYR: 3-bead TC4 triangle (0.240 nm) + para TN6 hydroxyl tip (0.220 nm from SC2 & SC3)
          const s = 0.240;
          const c30 = Math.cos(30 * DEG), s30 = Math.sin(30 * DEG);
          const sc2Pos = beadsTmp[bbIdx + 2].pos;
          const sc3Pos = beadsTmp[bbIdx + 3].pos;
          const sc4Pos = beadsTmp[bbIdx + 4].pos;
          sc2Pos[0] = sc1Pos[0] + (ox * c30 + bx * s30) * s;
          sc2Pos[1] = sc1Pos[1] + (oy * c30 + by * s30) * s;
          sc2Pos[2] = sc1Pos[2] + (oz * c30 + bz * s30) * s;
          sc3Pos[0] = sc1Pos[0] + (ox * c30 - bx * s30) * s;
          sc3Pos[1] = sc1Pos[1] + (oy * c30 - by * s30) * s;
          sc3Pos[2] = sc1Pos[2] + (oz * c30 - bz * s30) * s;
          // Exact height from midpoint of SC2-SC3 (width s=0.240, sides hSide=0.220 => h = sqrt(0.22^2 - 0.12^2) = 0.1844)
          const hOh = Math.sqrt(0.220 * 0.220 - (0.5 * s) * (0.5 * s));
          const midX = 0.5 * (sc2Pos[0] + sc3Pos[0]);
          const midY = 0.5 * (sc2Pos[1] + sc3Pos[1]);
          const midZ = 0.5 * (sc2Pos[2] + sc3Pos[2]);
          sc4Pos[0] = midX + ox * hOh;
          sc4Pos[1] = midY + oy * hOh;
          sc4Pos[2] = midZ + oz * hOh;
        } else if (nB === 6 && resName === "TRP") {
          // MARTINI 3 TRP: 5-bead planar bicyclic indole (3-triangle chain in plane (o, b))
          const s1 = 0.235;
          const s2 = 0.240;
          const sc2Pos = beadsTmp[bbIdx + 2].pos;
          const sc3Pos = beadsTmp[bbIdx + 3].pos;
          const sc4Pos = beadsTmp[bbIdx + 4].pos;
          const sc5Pos = beadsTmp[bbIdx + 5].pos;
          // Place SC2 at +35 deg from +o (BB-SC1-SC2 = 145 deg), SC3 at +95 deg (BB-SC1-SC3 = 85..95 deg, 60 deg from SC2)
          const a2 = 35 * DEG, a3 = 95 * DEG;
          sc2Pos[0] = sc1Pos[0] + (ox * Math.cos(a2) + bx * Math.sin(a2)) * s1;
          sc2Pos[1] = sc1Pos[1] + (oy * Math.cos(a2) + by * Math.sin(a2)) * s1;
          sc2Pos[2] = sc1Pos[2] + (oz * Math.cos(a2) + bz * Math.sin(a2)) * s1;
          sc3Pos[0] = sc1Pos[0] + (ox * Math.cos(a3) + bx * Math.sin(a3)) * s1;
          sc3Pos[1] = sc1Pos[1] + (oy * Math.cos(a3) + by * Math.sin(a3)) * s1;
          sc3Pos[2] = sc1Pos[2] + (oz * Math.cos(a3) + bz * Math.sin(a3)) * s1;
          // SC4 across SC2-SC3 opposite SC1 (equilateral side s2 = 0.240)
          sc4Pos[0] = sc2Pos[0] + sc3Pos[0] - sc1Pos[0];
          sc4Pos[1] = sc2Pos[1] + sc3Pos[1] - sc1Pos[1];
          sc4Pos[2] = sc2Pos[2] + sc3Pos[2] - sc1Pos[2];
          // SC5 across SC3-SC4 opposite SC2 (completes fused 6-membered benzene ring)
          sc5Pos[0] = sc3Pos[0] + sc4Pos[0] - sc2Pos[0];
          sc5Pos[1] = sc3Pos[1] + sc4Pos[1] - sc2Pos[1];
          sc5Pos[2] = sc3Pos[2] + sc4Pos[2] - sc2Pos[2];
        }
      }
    }

    // Place a newly built local chain into a strictly clash-free 3D rigid pose
    _placeChainClashFree(beadsTmp, chainStart, chainEnd, existingCenters) {
      const rng = this.rng;
      const count = chainEnd - chainStart;
      if (count <= 0) return [0, 0, 0];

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
      const minRad = hasNs ? Math.max(3.3, this.staticBoundR + 1.05) : 0.6;
      const maxRad = hasNs ? Math.max(minRad + 1.4, SIM.dropletRadius - 0.35) : SIM.initialSpread;

      let bestMargin = -1e9;
      const bestCoords = new Float64Array(count * 3);
      const bestCenter = [0, 0, 0];
      const trialCoords = new Float64Array(count * 3);

      for (let attempt = 0; attempt < 160; attempt++) {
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

        const dir = randomUnitVec(rng);
        const expand = attempt > 80 ? 0.6 : 0.0;
        const rad = randRange(rng, minRad, maxRad + expand);
        const tx = dir[0] * rad, ty = dir[1] * rad, tz = dir[2] * rad;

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

          if (nsSdf) {
            const sd = nsSdf(px, py, pz) - minSdfClear;
            if (sd < minMargin) minMargin = sd;
            if (sd < bestMargin) { failedFast = true; break; }
          }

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
          if (bestMargin >= 0) break;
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
      let stepSize = 0.008;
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

      // 1. Harmonic springs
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

      // 2. G96 Cosine-harmonic angles
      const nAng = this.nAngles;
      const angI = this.angI, angJ = this.angJ, angKIdx = this.angKIdx;
      const angCos0 = this.angCos0, angK = this.angK;
      for (let a = 0; a < nAng; a++) {
        const i3 = angI[a] * 3;
        const j3 = angJ[a] * 3;
        const k3 = angKIdx[a] * 3;

        const ux = pos[i3] - pos[j3], uy = pos[i3 + 1] - pos[j3 + 1], uz = pos[i3 + 2] - pos[j3 + 2];
        const vx = pos[k3] - pos[j3], vy = pos[k3 + 1] - pos[j3 + 1], vz = pos[k3 + 2] - pos[j3 + 2];
        const uLen = Math.sqrt(ux * ux + uy * uy + uz * uz);
        const vLen = Math.sqrt(vx * vx + vy * vy + vz * vz);
        if (uLen < 1e-10 || vLen < 1e-10) continue;

        const invU = 1.0 / uLen, invV = 1.0 / vLen;
        const uhx = ux * invU, uhy = uy * invU, uhz = uz * invU;
        const vhx = vx * invV, vhy = vy * invV, vhz = vz * invV;

        const cosT = uhx * vhx + uhy * vhy + uhz * vhz;
        const dCos = cosT - angCos0[a];
        const K = angK[a];
        if (computeEnergy) potentialEnergy += 0.5 * K * dCos * dCos;

        const coeff = -K * dCos;
        const cI = coeff * invU, cK = coeff * invV;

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

      // 3. Proper dihedrals (IUPAC right-handed)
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

      // 4. Improper dihedrals (aromatic ring planarity)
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
      const clashCut2 = 0.25 * 0.25; // MARTINI 3 Tiny beads have sigma = 0.34 nm
      const contactCut2 = 0.62 * 0.62;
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

      const nbOffsets = [
        1,
        gDim - 1, gDim, gDim + 1,
        gDim2 - gDim - 1, gDim2 - gDim, gDim2 - gDim + 1,
        gDim2 - 1, gDim2, gDim2 + 1,
        gDim2 + gDim - 1, gDim2 + gDim, gDim2 + gDim + 1
      ];

      for (let oi = 0; oi < nOcc; oi++) {
        const cid = occupiedCells[oi];

        // 5a. Same-cell pairs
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

        // 5b. 13 forward neighbor cells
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

      for (let oi = 0; oi < nOcc; oi++) {
        cellVisited[occupiedCells[oi]] = 0;
      }

      // 5c. Peptide interactions with anchored carbon nanostructure (precomputed static grid)
      let carbonContacts = 0;
      const ns = this.nanostructure;
      if (ns && ns.nBeads > 0) {
        const sPos = ns.pos;
        const sType = ns.typeIdx;
        const sHead = this.staticCellHead;
        const sNext = this.staticBeadNext;
        const boundCut = this.staticBoundR + SIM.ljCutoff;
        const boundCut2 = boundCut * boundCut;
        const cContact2 = 0.60 * 0.60;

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

      // 6. Soft spherical harmonic droplet boundary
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

      // 7. Safety force cap
      const maxF = SIM.maxForce;
      const maxF2 = maxF * maxF;
      for (let i = 0; i < N; i++) {
        const i3 = i * 3;
        const fx = force[i3], fy = force[i3 + 1], fz = force[i3 + 2];
        const f2 = fx * fx + fy * fy + fz * fz;
        if (f2 > maxF2) {
          const inv = maxF / Math.sqrt(f2);
          force[i3] = fx * inv; force[i3 + 1] = fy * inv; force[i3 + 2] = fz * inv;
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

      const n1x = b1y * b2z - b1z * b2y;
      const n1y = b1z * b2x - b1x * b2z;
      const n1z = b1x * b2y - b1y * b2x;

      const n2x = b2y * b3z - b2z * b3y;
      const n2y = b2z * b3x - b2x * b3z;
      const n2z = b2x * b3y - b2y * b3x;

      const n1Sq = n1x * n1x + n1y * n1y + n1z * n1z;
      const n2Sq = n2x * n2x + n2y * n2y + n2z * n2z;
      if (n1Sq < 1e-14 || n2Sq < 1e-14) return 0;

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

    _applyNonBondedPair(a3, b3, dx, dy, dz, r2, pairIdx, qProd, kappa, computeEnergy) {
      const force = this.force;
      const r = Math.sqrt(r2);
      const invR = r > 1e-10 ? 1.0 / r : 1e10;

      let fScalar = 0;
      let energy = 0;

      if (r2 < PAIR_RCUT2[pairIdx]) {
        const sigma = PAIR_SIGMA[pairIdx];
        const eps = PAIR_EPS[pairIdx];
        const rSoft = PAIR_SOFT_R[pairIdx];
        const fCut = PAIR_F_CUT[pairIdx];
        const rCutP = PAIR_RCUT[pairIdx];

        if (r < rSoft) {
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

      const fOverR = fScalar * invR;
      const fx = fOverR * dx, fy = fOverR * dy, fz = fOverR * dz;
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

    // ─── BAOAB Langevin Integrator ───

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

      for (let i = 0; i < N; i++) {
        const i3 = i * 3;
        const hIm = halfDt * invMass[i];
        const vx = vel[i3] + hIm * force[i3];
        const vy = vel[i3 + 1] + hIm * force[i3 + 1];
        const vz = vel[i3 + 2] + hIm * force[i3 + 2];

        pos[i3] += halfDt * vx;
        pos[i3 + 1] += halfDt * vy;
        pos[i3 + 2] += halfDt * vz;

        const sNoise = noiseFactor * Math.sqrt(invMass[i]);
        let nvx = c * vx + sNoise * this.gauss();
        let nvy = c * vy + sNoise * this.gauss();
        let nvz = c * vz + sNoise * this.gauss();

        const v2 = nvx * nvx + nvy * nvy + nvz * nvz;
        if (v2 > maxS2) {
          const s = maxS / Math.sqrt(v2);
          nvx *= s; nvy *= s; nvz *= s;
        }

        vel[i3] = nvx; vel[i3 + 1] = nvy; vel[i3 + 2] = nvz;

        pos[i3] += halfDt * nvx;
        pos[i3 + 1] += halfDt * nvy;
        pos[i3 + 2] += halfDt * nvz;

        if (pos[i3] > hardR) pos[i3] = hardR; else if (pos[i3] < -hardR) pos[i3] = -hardR;
        if (pos[i3 + 1] > hardR) pos[i3 + 1] = hardR; else if (pos[i3 + 1] < -hardR) pos[i3 + 1] = -hardR;
        if (pos[i3 + 2] > hardR) pos[i3 + 2] = hardR; else if (pos[i3 + 2] < -hardR) pos[i3 + 2] = -hardR;
      }

      if (this.nConstraints > 0) {
        this.enforcePositionConstraints(SIM.constraintIters);
      }

      this.computeForces(false);

      let sumKE = 0;
      for (let i = 0; i < N; i++) {
        const i3 = i * 3;
        const im = invMass[i];
        const hIm = halfDt * im;
        const vx = vel[i3] + hIm * force[i3];
        const vy = vel[i3 + 1] + hIm * force[i3 + 1];
        const vz = vel[i3 + 2] + hIm * force[i3 + 2];
        vel[i3] = vx; vel[i3 + 1] = vy; vel[i3 + 2] = vz;
        sumKE += 0.5 * (vx * vx + vy * vy + vz * vz) / im;
      }

      if (this.nConstraints > 0) {
        this.enforceVelocityConstraints(SIM.constraintIters);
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

    getCenterOfMass(out) {
      const N = this.nBeads;
      const pos = this.pos;
      let sx = 0, sy = 0, sz = 0;
      for (let i = 0; i < N; i++) {
        const i3 = i * 3;
        sx += pos[i3]; sy += pos[i3 + 1]; sz += pos[i3 + 2];
      }
      const invN = N > 0 ? 1.0 / N : 0;
      out[0] = sx * invN; out[1] = sy * invN; out[2] = sz * invN;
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
