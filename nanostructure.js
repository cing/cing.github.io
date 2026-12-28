(function (globalScope) {
  "use strict";

  // ─── 3D Fullerene-Style Carbon Skull with Polygonal Green Glasses ───
  // Anchored at the origin (0, 0, 0) in MARTINI nm coordinates.
  // Designed with strict non-overlapping VDW spacing (~0.35-0.46 nm bond lengths
  // vs ~0.24-0.27 nm visual bead diameters) and zero floating/orphan beads.

  function clamp(x, lo, hi) { return x < lo ? lo : x > hi ? hi : x; }
  function mix(a, b, t) { return a + (b - a) * t; }

  function smoothMin(a, b, k) {
    const h = clamp(0.5 + 0.5 * (b - a) / k, 0.0, 1.0);
    return mix(b, a, h) - k * h * (1.0 - h);
  }

  function smoothMax(a, b, k) {
    return -smoothMin(-a, -b, k);
  }

  function sdEllipsoid(x, y, z, cx, cy, cz, rx, ry, rz) {
    const px = (x - cx) / rx;
    const py = (y - cy) / ry;
    const pz = (z - cz) / rz;
    const k0 = Math.hypot(px, py, pz);
    if (k0 < 1e-6) return -Math.min(rx, ry, rz);
    const k1 = Math.hypot(px / rx, py / ry, pz / rz);
    return k0 * (k0 - 1.0) / k1;
  }

  function sdCapsule(px, py, pz, ax, ay, az, bx, by, bz, r) {
    const pax = px - ax, pay = py - ay, paz = pz - az;
    const bax = bx - ax, bay = by - ay, baz = bz - az;
    const h = clamp(
      (pax * bax + pay * bay + paz * baz) / (bax * bax + bay * bay + baz * baz + 1e-12),
      0, 1
    );
    return Math.hypot(pax - bax * h, pay - bay * h, paz - baz * h) - r;
  }

  // Scale factor (1.42x): gives room for crisp non-overlapping fullerene spacing across
  // cranium, orbits, nose, maxilla, teeth, jaw, and octagonal green glasses.
  const SKULL_SCALE = 1.42;

  // Upper cranium + cheekbones + zygomatic arches (front maxilla & mandible are explicitly sculpted below)
  function sdfCranium(x, y, z) {
    const ax = Math.abs(x);

    // Rounded cranial vault
    let d = sdEllipsoid(x, y, z, 0, 0.60, -0.24, 1.44, 1.36, 1.54);

    // Brow ridge & prominent cheekbones (zygomatic arches)
    const brow = sdCapsule(x, y, z, -0.88, 0.54, 1.04, 0.88, 0.54, 1.04, 0.24);
    const cheek = sdEllipsoid(ax, y, z, 0.96, -0.14, 0.82, 0.35, 0.26, 0.34);
    const zygo = sdCapsule(ax, y, z, 1.02, -0.15, 0.68, 1.24, -0.10, -0.22, 0.15);
    d = smoothMin(d, brow, 0.22);
    d = smoothMin(d, smoothMin(cheek, zygo, 0.14), 0.18);

    // Back/side maxilla contour (kept recessed behind explicit front maxilla/gum arch so nothing pokes out!)
    const maxilla = sdEllipsoid(x, y, z, 0, -0.48, 0.72, 0.78, 0.36, 0.48);
    d = smoothMin(d, maxilla, 0.14);

    // Sub-zygomatic hollow for classic hourglass skull cheek contour
    const pinch = sdEllipsoid(ax, y, z, 1.08, -0.58, 0.34, 0.42, 0.34, 0.48);
    d = smoothMax(d, -pinch, 0.08);

    // Trim cleanly above the explicitly sculpted upper maxilla/teeth zone
    const trimPlane = -0.68 - y;
    d = smoothMax(d, trimPlane, 0.06);
    return d;
  }

  // Full skull SDF in world nm coordinates (used by sim.js for clash-free initial peptide placement)
  function sdfFullSkull(wx, wy, wz) {
    const x = wx / SKULL_SCALE, y = wy / SKULL_SCALE, z = wz / SKULL_SCALE;
    const ax = Math.abs(x);
    let d = sdfCranium(x, y, z);
    const frontMax = sdEllipsoid(x, y, z, 0, -0.65, 0.88, 0.78, 0.30, 0.48);
    const chin = sdEllipsoid(x, y, z, 0, -1.42, 0.92, 0.64, 0.34, 0.46);
    const jawBody = sdCapsule(ax, y, z, 0.46, -1.38, 0.86, 0.94, -1.08, 0.10, 0.24);
    const jawRamus = sdCapsule(ax, y, z, 0.94, -1.08, 0.10, 1.04, -0.24, -0.12, 0.22);
    const mandible = smoothMin(chin, smoothMin(jawBody, jawRamus, 0.16), 0.18);
    return Math.min(d, frontMax, mandible) * SKULL_SCALE;
  }

  function isCraniumCutout(x, y, z) {
    const ax = Math.abs(x);
    if (z > 0.30) {
      // Hollow orbital eye sockets
      const ex = (ax - 0.54) / 0.43;
      const ey = (y - 0.12) / 0.36;
      if (ex * ex + ey * ey < 1.0) return true;

      // Piriform nasal cavity
      if (y < -0.08 && y > -0.56 && z > 0.65) {
        const t = (-0.08 - y) / 0.48;
        const halfW = 0.07 + 0.20 * Math.sin(t * Math.PI * 0.86);
        if (ax < halfW) return true;
      }

      // Reserve the lower front face cleanly for explicit maxilla/nasal/teeth sculpting (prevents lip artifacts!)
      if (y < -0.44 && ax < 0.88 && z > 0.72) return true;
    }
    if (y < -0.64 && z > 0.18 && z < 1.02) return true;
    return false;
  }

  function sdfGrad(sdf, x, y, z) {
    const e = 0.015;
    const gx = sdf(x + e, y, z) - sdf(x - e, y, z);
    const gy = sdf(x, y + e, z) - sdf(x, y - e, z);
    const gz = sdf(x, y, z + e) - sdf(x, y, z - e);
    const l = Math.hypot(gx, gy, gz) || 1;
    return [gx / l, gy / l, gz / l];
  }

  function createRng(seed) {
    let t = seed >>> 0;
    return function () {
      t = (t + 0x6D2B79F5) >>> 0;
      let x = Math.imul(t ^ (t >>> 15), t | 1);
      x ^= x + Math.imul(x ^ (x >>> 7), x | 61);
      return ((x ^ (x >>> 14)) >>> 0) / 4294967296;
    };
  }

  function sampleCarbonSurface(sdf, cutoutFn, targetCount, spacing, seed) {
    const rng = createRng(seed);
    const pts = [];
    const minInitDist2 = (spacing * 0.82) * (spacing * 0.82);
    const goldenAngle = Math.PI * (3.0 - Math.sqrt(5.0));

    const nSeeds = Math.floor(targetCount * 2.4);
    for (let s = 0; s < nSeeds && pts.length < targetCount; s++) {
      const u = 1.0 - (2.0 * (s + 0.5)) / nSeeds;
      const rHoriz = Math.sqrt(Math.max(0, 1.0 - u * u));
      const theta = s * goldenAngle + (rng() - 0.5) * 0.08;
      let x = rHoriz * Math.cos(theta) * 1.46;
      let y = u * 1.45 + 0.35;
      let z = rHoriz * Math.sin(theta) * 1.54 - 0.12;

      for (let it = 0; it < 7; it++) {
        const d = sdf(x, y, z);
        if (Math.abs(d) < 2e-4) break;
        const g = sdfGrad(sdf, x, y, z);
        x -= d * g[0]; y -= d * g[1]; z -= d * g[2];
      }
      if (Math.abs(sdf(x, y, z)) > 0.05) continue;
      if (cutoutFn && cutoutFn(x, y, z)) continue;

      let ok = true;
      for (let i = 0; i < pts.length; i++) {
        const dx = pts[i][0] - x, dy = pts[i][1] - y, dz = pts[i][2] - z;
        if (dx * dx + dy * dy + dz * dz < minInitDist2) { ok = false; break; }
      }
      if (ok) pts.push([x, y, z]);
    }

    // Tangential repulsive relaxation on isosurface for uniform non-overlapping fullerene spacing
    const rRep = spacing * 1.15;
    const rRep2 = rRep * rRep;
    for (let iter = 0; iter < 18; iter++) {
      const n = pts.length;
      const disp = new Float64Array(n * 3);
      for (let i = 0; i < n; i++) {
        const pi = pts[i];
        for (let j = i + 1; j < n; j++) {
          const pj = pts[j];
          const dx = pj[0] - pi[0], dy = pj[1] - pi[1], dz = pj[2] - pi[2];
          const r2 = dx * dx + dy * dy + dz * dz;
          if (r2 < rRep2 && r2 > 1e-8) {
            const r = Math.sqrt(r2);
            const push = (rRep - r) * 0.24 / r;
            disp[i * 3] -= dx * push; disp[i * 3 + 1] -= dy * push; disp[i * 3 + 2] -= dz * push;
            disp[j * 3] += dx * push; disp[j * 3 + 1] += dy * push; disp[j * 3 + 2] += dz * push;
          }
        }
      }
      for (let i = 0; i < n; i++) {
        let x = pts[i][0] + disp[i * 3];
        let y = pts[i][1] + disp[i * 3 + 1];
        let z = pts[i][2] + disp[i * 3 + 2];
        for (let k = 0; k < 2; k++) {
          const d = sdf(x, y, z);
          const g = sdfGrad(sdf, x, y, z);
          x -= d * g[0]; y -= d * g[1]; z -= d * g[2];
        }
        if (cutoutFn && cutoutFn(x, y, z)) continue;
        pts[i][0] = x; pts[i][1] = y; pts[i][2] = z;
      }
    }

    return pts;
  }

  function buildCageBonds(pts, cutoutFn, maxBondLen, maxDeg) {
    const n = pts.length;
    const maxLen2 = maxBondLen * maxBondLen;
    const deg = new Uint8Array(n);
    const pairs = [];
    for (let i = 0; i < n; i++) {
      const cands = [];
      for (let j = i + 1; j < n; j++) {
        const dx = pts[j][0] - pts[i][0];
        const dy = pts[j][1] - pts[i][1];
        const dz = pts[j][2] - pts[i][2];
        const r2 = dx * dx + dy * dy + dz * dz;
        if (r2 <= maxLen2) {
          if (
            cutoutFn &&
            cutoutFn(
              0.5 * (pts[i][0] + pts[j][0]),
              0.5 * (pts[i][1] + pts[j][1]),
              0.5 * (pts[i][2] + pts[j][2])
            )
          ) continue;
          cands.push([r2, j]);
        }
      }
      cands.sort((a, b) => a[0] - b[0]);
      for (let c = 0; c < cands.length; c++) {
        const j = cands[c][1];
        if (deg[i] >= maxDeg || deg[j] >= maxDeg) continue;
        deg[i]++; deg[j]++;
        pairs.push([i, j]);
      }
    }
    return pairs;
  }

  // Build ALL explicit anatomical skull landmarks (orbits, nasal rim, maxilla, teeth, 2-rail mandible)
  // with guaranteed non-overlapping VDW spacing (~0.25-0.31 unscaled = ~0.35-0.44 nm world)!
  function buildExplicitSkullFeatures(sc5Idx) {
    const beads = [];
    const bonds = [];

    function addBead(x, y, z, radius, shade) {
      const idx = beads.length;
      beads.push({
        x, y, z, radius,
        r: shade * 0.94, g: shade * 0.97, b: shade * 1.03,
        id: 0.05,
        typeIdx: sc5Idx
      });
      return idx;
    }

    function addBond(i, j, radius, shade) {
      bonds.push({
        i, j, radius,
        r: shade * 0.93, g: shade * 0.96, b: shade * 1.04,
        tag: 0.05
      });
    }

    // 1. Orbital rim rings (10 evenly spaced beads per orbit -> spacing ~0.26 unscaled = 0.37 nm world!)
    for (const side of [-1, 1]) {
      const rStart = beads.length;
      const nRim = 10;
      for (let k = 0; k < nRim; k++) {
        const ang = (k / nRim) * Math.PI * 2;
        const rx = side * 0.54 + Math.cos(ang) * 0.42;
        const ry = 0.12 + Math.sin(ang) * 0.36;
        const rz = 1.24 - 0.18 * (rx * rx * 0.5 + (ry - 0.12) * (ry - 0.12));
        addBead(rx, ry, rz, 0.086, 0.53);
      }
      for (let k = 0; k < nRim; k++) {
        addBond(rStart + k, rStart + ((k + 1) % nRim), 0.032, 0.40);
      }
    }

    // 2. Piriform nasal rim (6 crisp non-overlapping beads forming an inverted teardrop hole!)
    const nasalPts = [
      [ 0.00, -0.10, 1.28], // nasal bridge top
      [ 0.14, -0.27, 1.26], // upper-right nasal wall
      [ 0.21, -0.43, 1.26], // lower-right alar rim
      [ 0.00, -0.57, 1.28], // anterior nasal spine (philtrum top)
      [-0.21, -0.43, 1.26], // lower-left alar rim
      [-0.14, -0.27, 1.26]  // upper-left nasal wall
    ];
    const nasalIds = [];
    for (let i = 0; i < nasalPts.length; i++) {
      const [nx, ny, nz] = nasalPts[i];
      nasalIds.push(addBead(nx, ny, nz, 0.080, 0.52));
    }
    for (let i = 0; i < nasalIds.length; i++) {
      addBond(nasalIds[i], nasalIds[(i + 1) % nasalIds.length], 0.030, 0.38);
    }

    // 3. Solid Maxilla / Philtrum wall + Upper Alveolar Arch + Upper Teeth (7 stations -> ~0.27 unscaled = 0.38 nm spacing!)
    const upperGum = [];
    const subNasalRow = [];
    const nArch = 7;
    for (let k = 0; k < nArch; k++) {
      const u = (k / (nArch - 1)) * 2 - 1; // -1..+1
      const ang = u * 1.15;
      const x = Math.sin(ang) * 0.78;
      const z = 0.62 + Math.cos(ang) * 0.65;
      const ySub = -0.60 + 0.05 * u * u;
      const yGum = -0.82 + 0.04 * u * u;
      const yTip = -1.01 + 0.03 * u * u;

      // Skip center k=3 for subNasalRow because nasalIds[3] IS the center philtrum node at (0, -0.57, 1.28)!
      const subIdx = (k === 3) ? nasalIds[3] : addBead(x * 1.04, ySub, z - 0.01, 0.092, 0.47);
      subNasalRow.push(subIdx);

      const gumIdx = addBead(x, yGum, z, 0.092, 0.46);
      upperGum.push(gumIdx);
      addBond(subIdx, gumIdx, 0.032, 0.33);

      // 5 crisp distinct upper teeth along front arch (k = 1..5 -> spacing ~0.28 unscaled = 0.40 nm world!)
      if (k >= 1 && k <= nArch - 2) {
        const tipIdx = addBead(x * 0.98, yTip, z + 0.01, 0.074, 0.65);
        addBond(gumIdx, tipIdx, 0.028, 0.52);
      }
    }
    for (let k = 0; k < nArch - 1; k++) {
      addBond(upperGum[k], upperGum[k + 1], 0.033, 0.33);
      addBond(subNasalRow[k], subNasalRow[k + 1], 0.033, 0.34);
      if (k % 2 === 0) addBond(subNasalRow[k], upperGum[k + 1], 0.028, 0.28);
      else addBond(upperGum[k], subNasalRow[k + 1], 0.028, 0.28);
    }

    // Cheek-to-nose infraorbital bridge beads (cleanly spaced between nasal walls, orbits, and maxilla)
    for (const side of [-1, 1]) {
      const cheekMid = addBead(side * 0.56, -0.40, 1.18, 0.092, 0.46);
      const nasalWallIdx = side > 0 ? 2 : 4;
      const subOuterIdx = side > 0 ? 5 : 1;
      const subInnerIdx = side > 0 ? 4 : 2;
      addBond(cheekMid, nasalIds[nasalWallIdx], 0.030, 0.32);
      addBond(cheekMid, subNasalRow[subOuterIdx], 0.030, 0.32);
      addBond(cheekMid, subNasalRow[subInnerIdx], 0.030, 0.32);
    }

    // 4. Crisp 2-Rail Fullerene Mandible (top alveolar rail + bottom jawline/chin rail,
    //    ~0.28-0.32 unscaled spacing everywhere = ~0.40-0.45 nm world -> ZERO VDW overlap!)
    const halfStations = [
      // [x, yTop, zTop, yBot, zBot]
      [0.00, -1.40, 1.24, -1.72, 1.16], // Chin symphysis
      [0.29, -1.38, 1.18, -1.69, 1.09],
      [0.56, -1.34, 1.00, -1.63, 0.91],
      [0.78, -1.25, 0.72, -1.53, 0.63],
      [0.92, -1.14, 0.38, -1.40, 0.28],
      // Crisp gonial jaw corner
      [0.98, -0.98, 0.08, -1.20, -0.08],
      // Ascending mandibular ramus up to TMJ
      [1.02, -0.64, 0.02, -0.78, -0.20],
      [1.04, -0.30, -0.06, -0.38, -0.28]
    ];

    const fullStations = [];
    for (let i = halfStations.length - 1; i >= 1; i--) {
      const s = halfStations[i];
      fullStations.push([-s[0], s[1], s[2], s[3], s[4]]);
    }
    for (let i = 0; i < halfStations.length; i++) {
      fullStations.push(halfStations[i]);
    }

    const topRail = [];
    const botRail = [];
    const nSt = fullStations.length;
    for (let i = 0; i < nSt; i++) {
      const [x, yT, zT, yB, zB] = fullStations[i];
      const frontFactor = clamp((zT + 0.2) / 1.45, 0, 1);
      const shadeT = 0.38 + 0.12 * frontFactor;
      const shadeB = 0.35 + 0.13 * frontFactor;
      const ti = addBead(x, yT, zT, 0.092, shadeT);
      const bi = addBead(x * 0.97, yB, zB, 0.096, shadeB);
      topRail.push(ti);
      botRail.push(bi);
      addBond(ti, bi, 0.032, 0.30);
    }

    for (let i = 0; i < nSt - 1; i++) {
      addBond(topRail[i], topRail[i + 1], 0.034, 0.32);
      addBond(botRail[i], botRail[i + 1], 0.036, 0.30);
      if (i % 2 === 0) addBond(topRail[i], botRail[i + 1], 0.029, 0.26);
      else addBond(botRail[i], topRail[i + 1], 0.029, 0.26);
    }

    // 5 lower teeth aligned cleanly beneath the 5 upper teeth (center index = 7 -> indices 5..9)
    const cIdx = halfStations.length - 1;
    for (let d = -2; d <= 2; d++) {
      const si = cIdx + d;
      const [x, yT, zT] = fullStations[si];
      // Check clear vertical separation from upper tooth tip (yTip ~ -1.03, yLowerTooth ~ -1.14? Keep gap!)
      // Wait: yT = -1.28, yLowerTooth = yT + 0.17 = -1.11 vs yUpperTip = -1.03 -> 0.08 is too close!
      // Instead place lower tooth at yT + 0.16 = -1.12 and shift upper teeth slightly higher (-0.98) — or
      // use a crisp parted grin: yGum = -0.80, yUpperTip = -0.98, yLowerTooth = -1.15, yTopJaw = -1.32!
      const toothIdx = addBead(x * 0.97, yT + 0.18, zT + 0.01, 0.072, 0.62);
      addBond(topRail[si], toothIdx, 0.028, 0.50);
    }

    return { beads, bonds, upperGum, subNasalRow, topRail, botRail };
  }

  // Crown-panto octagonal green glasses with clean fullerene bond spacing (~0.27 unscaled = 0.38 nm world!)
  // Uses the 10 true octagonal vertices per rim (no dense subdivision overlap) + smooth temples + ear hooks.
  function buildPolygonalGlasses(yCenter, zFront, templeZBack, earX, skullBeads, glassRadius) {
    const beads = [];
    const bonds = [];

    // 10 evenly spaced crown-panto octagonal vertices (~0.26-0.29 unscaled edge lengths = 0.37-0.41 nm world!)
    const rimTemplate = [
      [-0.17,  0.37], // top-left crown
      [ 0.17,  0.37], // top-right crown
      [ 0.42,  0.22], // upper-right bevel (bridge anchor)
      [ 0.46, -0.05], // mid-right
      [ 0.34, -0.29], // lower-right
      [ 0.14, -0.41], // bottom-right
      [-0.14, -0.41], // bottom-left
      [-0.34, -0.29], // lower-left
      [-0.46, -0.05], // mid-left
      [-0.42,  0.22]  // upper-left bevel (temple anchor)
    ];

    const addPolyRing = (cx, flipX) => {
      const startIdx = beads.length;
      for (let i = 0; i < rimTemplate.length; i++) {
        const rx = rimTemplate[i][0] * flipX;
        const ry = rimTemplate[i][1];
        const zCurve = zFront - 0.07 * (rx * rx + (cx + rx) * (cx + rx) * 0.12);
        beads.push([cx + rx, yCenter + ry, zCurve]);
      }
      const n = rimTemplate.length;
      for (let i = 0; i < n; i++) {
        bonds.push([startIdx + i, startIdx + ((i + 1) % n)]);
      }
      return { startIdx };
    };

    const left = addPolyRing(-0.62, 1);
    const right = addPolyRing(0.62, -1);

    // Nose bridge connecting inner upper bevels (index 2 of left & right; x = +-0.20 => bridgeMid at 0 is 0.24+ apart!)
    // Actually x = -0.62 + 0.42 = -0.20, x = +0.62 - 0.42 = +0.20 -> distance between them is 0.40 unscaled (0.57 nm)!
    // One single bridge bead at (0, yCenter + 0.24, zFront + 0.04) has distance ~0.21 unscaled (0.30 nm) to each bevel -> zero overlap!
    const bridgeMid = beads.length;
    beads.push([0, yCenter + 0.24, zFront + 0.05]);
    bonds.push([left.startIdx + 2, bridgeMid], [bridgeMid, right.startIdx + 2]);

    // Temple arms: evenly spaced (~0.27 unscaled = 0.38 nm world) flaring outside cranium + downward ear hook
    for (const side of [-1, 1]) {
      const anchor = side < 0 ? left.startIdx + 9 : right.startIdx + 9;
      const p0 = beads[anchor];
      const hinge = [p0[0] + side * 0.27, p0[1], p0[2] - 0.05];
      let prev = anchor;
      const hIdx = beads.length;
      beads.push(hinge);
      bonds.push([prev, hIdx]);
      prev = hIdx;

      const pEarTop = [side * earX, yCenter + 0.14, templeZBack];
      const steps = 6;
      for (let s = 1; s <= steps; s++) {
        const t = s / steps;
        const bow = 0.10 * Math.sin(t * Math.PI);
        const idx = beads.length;
        beads.push([
          mix(hinge[0], pEarTop[0], Math.pow(t, 0.55)) + side * bow,
          mix(hinge[1], pEarTop[1], t),
          mix(hinge[2], pEarTop[2], t)
        ]);
        bonds.push([prev, idx]);
        prev = idx;
      }

      // Clean downward ear hook (2 beads spaced ~0.27 unscaled = 0.38 nm world)
      const hookPts = [
        [side * (earX - 0.04), yCenter - 0.08, templeZBack - 0.22],
        [side * (earX - 0.09), yCenter - 0.32, templeZBack - 0.34]
      ];
      for (let h = 0; h < hookPts.length; h++) {
        const idx = beads.length;
        beads.push(hookPts[h]);
        bonds.push([prev, idx]);
        prev = idx;
      }
    }

    // Guarantee zero visual overlap against every skull bead
    if (skullBeads && skullBeads.length) {
      const minPad = 0.04;
      for (let pass = 0; pass < 5; pass++) {
        for (let i = 0; i < beads.length; i++) {
          const g = beads[i];
          for (let j = 0; j < skullBeads.length; j++) {
            const sb = skullBeads[j];
            const minD = sb.radius + glassRadius + minPad;
            const dx = g[0] - sb.x, dy = g[1] - sb.y, dz = g[2] - sb.z;
            const d2 = dx * dx + dy * dy + dz * dz;
            if (d2 < minD * minD && d2 > 1e-10) {
              const d = Math.sqrt(d2);
              const push = minD - d;
              const rx = g[0], ry = g[1] - 0.15, rz = g[2] + 0.15;
              const rL = Math.hypot(rx, ry, rz) || 1;
              g[0] += (dx / d * 0.5 + rx / rL * 0.5) * push;
              g[1] += (dy / d * 0.5 + ry / rL * 0.5) * push;
              g[2] += (dz / d * 0.5 + rz / rL * 0.5) * push;
            }
          }
        }
      }
    }

    return { beads, bonds };
  }

  function buildCarbonSkullWithGreenGlasses(beadTypeIndex) {
    // MARTINI 3 aromatic carbon bead types: SC5 for skull cage, TC5 for green glasses frames
    const sc5Idx = beadTypeIndex ? (beadTypeIndex["SC5"] ?? beadTypeIndex["SC4"]) : 35;
    const tc5Idx = beadTypeIndex ? (beadTypeIndex["TC5"] ?? beadTypeIndex["SC5"]) : 57;

    // 1. Build explicit sculpted features first (orbits, nasal rim, maxilla, teeth, mandible)
    const feat = buildExplicitSkullFeatures(sc5Idx);

    // 2. Sample cranium fullerene surface & prune any cranium point too close to explicit features
    const rawCraniumPts = sampleCarbonSurface(sdfCranium, isCraniumCutout, 420, 0.30, 2026);
    const craniumRad = 0.098;
    const minFeatureClearPad = 0.055; // unscaled (~0.08 nm extra gap beyond VDW sum -> zero overlap!)

    const craniumPts = [];
    for (let i = 0; i < rawCraniumPts.length; i++) {
      const [x, y, z] = rawCraniumPts[i];
      let clear = true;
      for (let f = 0; f < feat.beads.length; f++) {
        const fb = feat.beads[f];
        const minD = craniumRad + fb.radius + minFeatureClearPad;
        const dx = x - fb.x, dy = y - fb.y, dz = z - fb.z;
        if (dx * dx + dy * dy + dz * dz < minD * minD) {
          clear = false;
          break;
        }
      }
      if (clear) craniumPts.push([x, y, z]);
    }

    const craniumBonds = buildCageBonds(craniumPts, isCraniumCutout, 0.46, 4);

    // Combine cranium + explicit features, then stitch explicit features into adjacent cranium beads
    const beadsTmp = [];
    const bondsTmp = [];

    for (let i = 0; i < craniumPts.length; i++) {
      const [x, y, z] = craniumPts[i];
      const c = z > 0.2 ? 0.46 : 0.37;
      beadsTmp.push({
        x, y, z,
        radius: craniumRad,
        r: c * 0.94, g: c * 0.97, b: c * 1.03,
        id: 0.05,
        typeIdx: sc5Idx
      });
    }
    for (let k = 0; k < craniumBonds.length; k++) {
      bondsTmp.push({
        i: craniumBonds[k][0], j: craniumBonds[k][1],
        radius: 0.030,
        r: 0.27, g: 0.30, b: 0.35,
        tag: 0.05
      });
    }

    const featOffset = beadsTmp.length;
    for (let i = 0; i < feat.beads.length; i++) beadsTmp.push(feat.beads[i]);
    for (let k = 0; k < feat.bonds.length; k++) {
      const bd = feat.bonds[k];
      bondsTmp.push({
        i: featOffset + bd.i, j: featOffset + bd.j,
        radius: bd.radius, r: bd.r, g: bd.g, b: bd.b, tag: bd.tag
      });
    }

    // Stitch boundary feature beads (orbits, nasal top, maxilla sides, TMJ jaw ends) to nearest cranium nodes
    const stitchMax2 = 0.44 * 0.44;
    for (let f = 0; f < feat.beads.length; f++) {
      const fb = feat.beads[f];
      // Don't stitch teeth (bright shade > 0.58) or lower mandible body to cranium
      if (fb.r > 0.56 || (fb.y < -0.78 && fb.z > 0.30)) continue;
      let bestC = -1, bestD2 = stitchMax2;
      for (let c = 0; c < featOffset; c++) {
        const cb = beadsTmp[c];
        const dx = fb.x - cb.x, dy = fb.y - cb.y, dz = fb.z - cb.z;
        const d2 = dx * dx + dy * dy + dz * dz;
        if (d2 < bestD2) {
          if (isCraniumCutout(0.5 * (fb.x + cb.x), 0.5 * (fb.y + cb.y), 0.5 * (fb.z + cb.z))) continue;
          bestD2 = d2;
          bestC = c;
        }
      }
      if (bestC !== -1) {
        bondsTmp.push({
          i: featOffset + f, j: bestC,
          radius: 0.028, r: 0.27, g: 0.30, b: 0.35, tag: 0.05
        });
      }
    }

    // Prune any orphaned/floating skull beads (degree === 0) so floating atoms are impossible!
    const deg = new Uint16Array(beadsTmp.length);
    for (let k = 0; k < bondsTmp.length; k++) {
      deg[bondsTmp[k].i]++;
      deg[bondsTmp[k].j]++;
    }
    const remap = new Int32Array(beadsTmp.length).fill(-1);
    const cleanBeads = [];
    for (let i = 0; i < beadsTmp.length; i++) {
      if (deg[i] === 0) continue;
      remap[i] = cleanBeads.length;
      cleanBeads.push(beadsTmp[i]);
    }
    const cleanBonds = [];
    for (let k = 0; k < bondsTmp.length; k++) {
      const bd = bondsTmp[k];
      const ni = remap[bd.i], nj = remap[bd.j];
      if (ni >= 0 && nj >= 0) {
        cleanBonds.push({ i: ni, j: nj, radius: bd.radius, r: bd.r, g: bd.g, b: bd.b, tag: bd.tag });
      }
    }

    // 3. Polygonal green glasses (10-vertex non-overlapping fullerene rings + smooth temples + ear hooks)
    const gOffset = cleanBeads.length;
    const glassRadius = 0.086;
    const glasses = buildPolygonalGlasses(0.14, 1.56, -0.45, 1.66, cleanBeads, glassRadius);
    for (let k = 0; k < glasses.beads.length; k++) {
      const [x, y, z] = glasses.beads[k];
      cleanBeads.push({
        x, y, z,
        radius: glassRadius,
        r: 0.19, g: 0.84, b: 0.66, // vibrant emerald-mint green (#30d6a8)
        id: 0.14,
        typeIdx: tc5Idx
      });
    }
    for (let k = 0; k < glasses.bonds.length; k++) {
      cleanBonds.push({
        i: gOffset + glasses.bonds[k][0],
        j: gOffset + glasses.bonds[k][1],
        radius: 0.036,
        r: 0.14, g: 0.72, b: 0.56,
        tag: 0.14
      });
    }

    // Pack into flat TypedArrays scaled to world nm by SKULL_SCALE
    const nBeads = cleanBeads.length;
    const nBonds = cleanBonds.length;
    const pos = new Float64Array(nBeads * 3);
    const radii = new Float32Array(nBeads);
    const colors = new Float32Array(nBeads * 3);
    const ids = new Float32Array(nBeads);
    const typeIdx = new Uint8Array(nBeads);

    let maxR = 0;
    for (let i = 0; i < nBeads; i++) {
      const b = cleanBeads[i];
      const wx = b.x * SKULL_SCALE;
      const wy = b.y * SKULL_SCALE;
      const wz = b.z * SKULL_SCALE;
      pos[i * 3] = wx; pos[i * 3 + 1] = wy; pos[i * 3 + 2] = wz;
      radii[i] = b.radius * SKULL_SCALE;
      colors[i * 3] = b.r; colors[i * 3 + 1] = b.g; colors[i * 3 + 2] = b.b;
      ids[i] = b.id;
      typeIdx[i] = b.typeIdx;
      const r = Math.hypot(wx, wy, wz);
      if (r > maxR) maxR = r;
    }

    const bondI = new Int32Array(nBonds);
    const bondJ = new Int32Array(nBonds);
    const bondRadii = new Float32Array(nBonds);
    const bondColors = new Float32Array(nBonds * 3);
    const bondTags = new Float32Array(nBonds);

    for (let k = 0; k < nBonds; k++) {
      const bd = cleanBonds[k];
      bondI[k] = bd.i;
      bondJ[k] = bd.j;
      bondRadii[k] = bd.radius * SKULL_SCALE;
      bondColors[k * 3] = bd.r;
      bondColors[k * 3 + 1] = bd.g;
      bondColors[k * 3 + 2] = bd.b;
      bondTags[k] = bd.tag;
    }

    return {
      name: "carbon-skull-green-glasses",
      nBeads,
      nBonds,
      boundingRadius: maxR,
      pos,
      radii,
      colors,
      ids,
      typeIdx,
      bondI,
      bondJ,
      bondRadii,
      bondColors,
      bondTags,
      sdf: sdfFullSkull
    };
  }

  const exported = { buildCarbonSkullWithGreenGlasses };
  if (typeof module !== "undefined" && module.exports) {
    module.exports = exported;
  } else {
    globalScope.NanostructureModule = exported;
  }
})(typeof window !== "undefined" ? window : globalThis);
