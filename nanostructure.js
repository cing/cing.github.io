(function (globalScope) {
  "use strict";

  // ─── 3D Fullerene-Style Carbon Skull with Polygonal Green Glasses ───
  // Anchored at the origin (0, 0, 0) in MARTINI nm coordinates.
  // Combines:
  //  - Cranium + cheekbones + zygomatic arches via SDF surface relaxation with hollow orbits & nasal cavity
  //  - Explicit symmetric 3D carbon-cage mandible (chin, jaw body, gonial angles, ascending rami)
  //  - Symmetric upper & lower teeth arches along the alveolar horseshoe
  //  - Signature crown-panto octagonal green glasses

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

  // Upper cranium + cheekbones + maxilla (mandible is sculpted explicitly below for crispness!)
  function sdfCranium(x, y, z) {
    const ax = Math.abs(x);

    // Rounded cranial vault
    let d = sdEllipsoid(x, y, z, 0, 0.60, -0.24, 1.44, 1.36, 1.56);

    // Brow ridge & prominent cheekbones (zygomatic arches)
    const brow = sdCapsule(x, y, z, -0.88, 0.54, 1.08, 0.88, 0.54, 1.08, 0.25);
    const cheek = sdEllipsoid(ax, y, z, 0.96, -0.14, 0.86, 0.36, 0.27, 0.35);
    const zygo = sdCapsule(ax, y, z, 1.02, -0.15, 0.72, 1.24, -0.10, -0.22, 0.15);
    d = smoothMin(d, brow, 0.22);
    d = smoothMin(d, smoothMin(cheek, zygo, 0.14), 0.18);

    // Upper jaw / maxilla (full sculpted face down to upper teeth arch at y = -0.80)
    const maxilla = sdEllipsoid(x, y, z, 0, -0.56, 0.88, 0.82, 0.42, 0.68);
    d = smoothMin(d, maxilla, 0.16);

    // Sub-zygomatic hollow for classic hourglass skull cheek contour
    const pinch = sdEllipsoid(ax, y, z, 1.08, -0.60, 0.34, 0.42, 0.34, 0.48);
    d = smoothMax(d, -pinch, 0.08);

    // Trim cleanly right along the upper alveolar line (y = -0.82)
    const trimPlane = -0.82 - y;
    d = smoothMax(d, trimPlane, 0.06);
    return d;
  }

  // Scale factor (1.24x) so MARTINI-scale SC5 carbon beads (~0.146 nm) resolve fine nasal & maxilla detail
  const SKULL_SCALE = 1.24;

  // Full skull SDF (cranium + mandible) in world nm coordinates (used by sim.js for clash-free initial placement)
  function sdfFullSkull(wx, wy, wz) {
    const x = wx / SKULL_SCALE, y = wy / SKULL_SCALE, z = wz / SKULL_SCALE;
    const ax = Math.abs(x);
    let d = sdfCranium(x, y, z);
    const chin = sdEllipsoid(x, y, z, 0, -1.38, 0.92, 0.62, 0.34, 0.44);
    const jawBody = sdCapsule(ax, y, z, 0.46, -1.36, 0.86, 0.94, -1.08, 0.10, 0.24);
    const jawRamus = sdCapsule(ax, y, z, 0.94, -1.08, 0.10, 1.04, -0.26, -0.12, 0.22);
    const mandible = smoothMin(chin, smoothMin(jawBody, jawRamus, 0.16), 0.18);
    return Math.min(d, mandible) * SKULL_SCALE;
  }

  function isCraniumCutout(x, y, z) {
    const ax = Math.abs(x);
    if (z > 0.32) {
      // Hollow orbital eye sockets
      const ex = (ax - 0.54) / 0.41;
      const ey = (y - 0.12) / 0.34;
      if (ex * ex + ey * ey < 1.0) return true;

      // Crisp anatomical piriform nasal cavity (clear inverted-teardrop opening below glasses bridge,
      // leaving solid maxilla/philtrum bone above upper teeth!)
      if (y < -0.12 && y > -0.55 && z > 0.72) {
        const t = (-0.12 - y) / 0.43;
        const halfW = 0.06 + 0.185 * Math.sin(t * Math.PI * 0.86);
        if (ax < halfW) return true;
      }
    }
    // Keep front maxilla wall solid right down to the upper teeth; only open the interior palate floor
    if (y < -0.78 && z > 0.20 && z < 0.96) return true;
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
    const minInitDist2 = (spacing * 0.72) * (spacing * 0.72);
    const goldenAngle = Math.PI * (3.0 - Math.sqrt(5.0));

    const nSeeds = Math.floor(targetCount * 2.2);
    for (let s = 0; s < nSeeds && pts.length < targetCount; s++) {
      const u = 1.0 - (2.0 * (s + 0.5)) / nSeeds;
      const rHoriz = Math.sqrt(Math.max(0, 1.0 - u * u));
      const theta = s * goldenAngle + (rng() - 0.5) * 0.08;
      let x = rHoriz * Math.cos(theta) * 1.46;
      let y = u * 1.45 + 0.35;
      let z = rHoriz * Math.sin(theta) * 1.56 - 0.12;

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

    const rRep = spacing * 1.15;
    const rRep2 = rRep * rRep;
    for (let iter = 0; iter < 14; iter++) {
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
            const push = (rRep - r) * 0.22 / r;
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

  // Explicit symmetric 3D carbon-truss mandible + alveolar teeth arches
  // Looks crisp, solid, and anatomical from front, 3/4, and side profile!
  function appendSculptedJawAndTeeth(beadsTmp, bondsTmp, sc4Idx) {
    // Helper: add bead & return index
    function addBead(x, y, z, radius, shade) {
      const idx = beadsTmp.length;
      beadsTmp.push({
        x, y, z, radius,
        r: shade * 0.94, g: shade * 0.97, b: shade * 1.03,
        id: 0.05,
        typeIdx: sc4Idx
      });
      return idx;
    }
    function addBond(i, j, radius, shade) {
      bondsTmp.push({
        i, j, radius,
        r: shade * 0.93, g: shade * 0.96, b: shade * 1.04,
        tag: 0.05
      });
    }

    // 1. Upper alveolar arch + solid sub-nasal maxilla wall + piriform nasal rim + upper teeth
    const upperGum = [];
    const subNasalRow = [];
    const upperToothTip = [];
    const nArch = 9;
    for (let k = 0; k < nArch; k++) {
      const u = (k / (nArch - 1)) * 2 - 1; // -1..+1
      const ang = u * 1.18;                // horseshoe angle
      const x = Math.sin(ang) * 0.74;
      const z = 0.64 + Math.cos(ang) * 0.64;
      const yGum = -0.80 + 0.04 * u * u;
      const ySub = -0.62 + 0.05 * u * u;
      const yTip = -0.97 + 0.03 * u * u;

      const gumIdx = addBead(x, yGum, z, 0.112, 0.47);
      upperGum.push(gumIdx);

      // Solid maxilla / philtrum bone row sitting directly between nasal aperture & upper teeth!
      const subIdx = addBead(x * 1.04, ySub, z - 0.02 + 0.03 * (1 - u * u), 0.114, 0.48);
      subNasalRow.push(subIdx);
      addBond(subIdx, gumIdx, 0.038, 0.34);

      // Teeth on the front 7 positions
      if (k >= 1 && k <= nArch - 2) {
        const tipIdx = addBead(x * 0.98, yTip, z + 0.01, 0.090, 0.64);
        upperToothTip.push({ k, idx: tipIdx });
        addBond(gumIdx, tipIdx, 0.035, 0.54);
      }
    }
    for (let k = 0; k < nArch - 1; k++) {
      addBond(upperGum[k], upperGum[k + 1], 0.040, 0.34);
      addBond(subNasalRow[k], subNasalRow[k + 1], 0.040, 0.35);
      // Cross-brace sub-nasal maxilla wall for dense fullerene continuity
      if (k % 2 === 0) addBond(subNasalRow[k], upperGum[k + 1], 0.033, 0.30);
      else addBond(upperGum[k], subNasalRow[k + 1], 0.033, 0.30);
    }

    // Crisp inverted-teardrop piriform nasal aperture rim + nasal bridge connecting into sub-nasal maxilla!
    const nasalPts = [
      [ 0.00, -0.09, 1.29], // nasal bridge top
      [ 0.14, -0.23, 1.28], // upper-right nasal wall
      [ 0.23, -0.42, 1.26], // lower-right alar rim
      [ 0.13, -0.55, 1.27], // bottom-right nasal base
      [ 0.00, -0.57, 1.29], // anterior nasal spine (connects into philtrum!)
      [-0.13, -0.55, 1.27], // bottom-left nasal base
      [-0.23, -0.42, 1.26], // lower-left alar rim
      [-0.14, -0.23, 1.28]  // upper-left nasal wall
    ];
    const nasalIds = [];
    for (let i = 0; i < nasalPts.length; i++) {
      const [nx, ny, nz] = nasalPts[i];
      nasalIds.push(addBead(nx, ny, nz, 0.080, 0.54));
    }
    for (let i = 0; i < nasalIds.length; i++) {
      addBond(nasalIds[i], nasalIds[(i + 1) % nasalIds.length], 0.036, 0.40);
    }
    // Stitch nasal base smoothly into center of the sub-nasal maxilla row (indices 3, 4, 5)
    addBond(nasalIds[4], subNasalRow[4], 0.036, 0.36);
    addBond(nasalIds[3], subNasalRow[5], 0.036, 0.36);
    addBond(nasalIds[5], subNasalRow[3], 0.036, 0.36);
    // Cheek-to-nasal-wall maxilla bridge beads filling left/right infraorbital bone cleanly
    for (const side of [-1, 1]) {
      const cheekMid = addBead(side * 0.46, -0.35, 1.20, 0.114, 0.47);
      const nasalSideIdx = side > 0 ? 2 : 6;
      const subSideIdx = side > 0 ? 6 : 2;
      const subInnerIdx = side > 0 ? 5 : 3;
      addBond(cheekMid, nasalIds[nasalSideIdx], 0.036, 0.34);
      addBond(cheekMid, subNasalRow[subSideIdx], 0.036, 0.34);
      addBond(cheekMid, subNasalRow[subInnerIdx], 0.036, 0.34);
    }

    // 2. Sculpted Mandible: 3 parallel 3D carbon rails (upper alveolar rim, outer cheek/chin crest, lower chin/jaw border)
    // Sweeps continuously: left ramus top -> left jaw angle -> chin -> right jaw angle -> right ramus top
    // Define half-profile control stations (mirrored cleanly for perfect bilateral symmetry!)
    // Station format: [x, yTop, zTop, yBot, zBot, widthOffset]
    const halfStations = [
      // Chin symphysis (centerline x = 0)
      [0.00, -1.16, 1.19, -1.52, 1.12],
      [0.24, -1.15, 1.15, -1.50, 1.07],
      [0.48, -1.13, 1.02, -1.44, 0.94],
      [0.68, -1.09, 0.80, -1.36, 0.72],
      [0.83, -1.04, 0.52, -1.27, 0.45],
      // Crisp gonial jaw angle (classic strong skull corner!)
      [0.92, -0.96, 0.22, -1.16, 0.14],
      // Ascending mandibular ramus rising cleanly to TMJ behind zygomatic arch
      [0.97, -0.70, 0.14, -0.82, -0.06],
      [1.01, -0.44, 0.06, -0.50, -0.14],
      [1.03, -0.22, -0.04, -0.24, -0.18]
    ];

    // Assemble full left-to-right station sequence
    const fullStations = [];
    for (let i = halfStations.length - 1; i >= 1; i--) {
      const s = halfStations[i];
      fullStations.push([-s[0], s[1], s[2], s[3], s[4]]);
    }
    for (let i = 0; i < halfStations.length; i++) {
      fullStations.push(halfStations[i]);
    }

    const topRail = [];
    const midRail = [];
    const botRail = [];
    const nSt = fullStations.length;

    for (let i = 0; i < nSt; i++) {
      const [x, yT, zT, yB, zB] = fullStations[i];
      // Slight shading gradient (brighter on prominent chin & jaw ridge, darker toward back ramus)
      const frontFactor = clamp((zT + 0.2) / 1.4, 0, 1);
      const shadeT = 0.37 + 0.12 * frontFactor;
      const shadeB = 0.34 + 0.13 * frontFactor;

      const ti = addBead(x, yT, zT, 0.118, shadeT);
      const bi = addBead(x * 0.97, yB, zB, 0.122, shadeB);
      topRail.push(ti);
      botRail.push(bi);

      // Middle sculpted jaw-body rail gives solid 3D fullness along the chin and body
      const mx = x * 1.03;
      const my = 0.5 * (yT + yB);
      const mz = 0.5 * (zT + zB) + 0.05 * frontFactor;
      const mi = addBead(mx, my, mz, 0.118, shadeT * 0.98);
      midRail.push(mi);

      // Vertical truss struts connecting top -> mid -> bottom rails
      addBond(ti, mi, 0.036, 0.30);
      addBond(mi, bi, 0.036, 0.30);
    }

    // Longitudinal & diagonal carbon-cage cross-bracing along the entire jawbone
    for (let i = 0; i < nSt - 1; i++) {
      addBond(topRail[i], topRail[i + 1], 0.038, 0.32);
      addBond(midRail[i], midRail[i + 1], 0.038, 0.30);
      addBond(botRail[i], botRail[i + 1], 0.040, 0.30);
      // Alternating fullerene-style diagonal braces
      if (i % 2 === 0) {
        addBond(topRail[i], midRail[i + 1], 0.032, 0.26);
        addBond(midRail[i], botRail[i + 1], 0.032, 0.26);
      } else {
        addBond(midRail[i], topRail[i + 1], 0.032, 0.26);
        addBond(botRail[i], midRail[i + 1], 0.032, 0.26);
      }
    }

    // 3. Lower teeth row rising cleanly from the front 7 jaw stations (center index = halfStations.length - 1 = 8)
    const centerIdx = halfStations.length - 1;
    for (let d = -3; d <= 3; d++) {
      const si = centerIdx + d;
      const [x, yT, zT] = fullStations[si];
      const toothIdx = addBead(x * 0.97, yT + 0.13, zT + 0.01, 0.090, 0.61);
      addBond(topRail[si], toothIdx, 0.032, 0.50);
    }
  }

  // Crown-panto octagonal glasses frames matching portrait geometry, cleanly clearing skull & parietal temples
  function buildPolygonalGlasses(yCenter, zFront, templeZBack, earX, skullBeads, glassRadius) {
    const beads = [];
    const bonds = [];
    const rimTemplate = [
      [-0.25,  0.34], [ 0.25,  0.34], [ 0.45,  0.16], [ 0.45, -0.10], [ 0.30, -0.32],
      [ 0.08, -0.40], [-0.08, -0.40], [-0.30, -0.32], [-0.45, -0.10], [-0.45,  0.16]
    ];

    const addPolyRing = (cx, flipX) => {
      const startIdx = beads.length;
      const ringIndices = [];
      for (let i = 0; i < rimTemplate.length; i++) {
        const rx = rimTemplate[i][0] * flipX;
        const ry = rimTemplate[i][1];
        const zCurve = zFront - 0.075 * (rx * rx + (cx + rx) * (cx + rx) * 0.14);
        ringIndices.push(beads.length);
        beads.push([cx + rx, yCenter + ry, zCurve]);
      }
      const dense = [];
      for (let i = 0; i < ringIndices.length; i++) {
        const a = ringIndices[i];
        const b = ringIndices[(i + 1) % ringIndices.length];
        dense.push(a);
        dense.push(beads.length);
        beads.push([
          0.5 * (beads[a][0] + beads[b][0]),
          0.5 * (beads[a][1] + beads[b][1]),
          0.5 * (beads[a][2] + beads[b][2])
        ]);
      }
      for (let i = 0; i < dense.length; i++) {
        bonds.push([dense[i], dense[(i + 1) % dense.length]]);
      }
      return { startIdx };
    };

    const left = addPolyRing(-0.58, 1);
    const right = addPolyRing(0.58, -1);

    // Nose bridge
    const bridgeMid = beads.length;
    beads.push([0, yCenter + 0.18, zFront + 0.04]);
    bonds.push([left.startIdx + 2, bridgeMid], [bridgeMid, right.startIdx + 2]);

    // Temple arms: flare smoothly outside the cranium wall + subtle classic downward ear hook
    for (const side of [-1, 1]) {
      const anchor = side < 0 ? left.startIdx + 9 : right.startIdx + 9;
      const p0 = beads[anchor];
      // Outward endpiece hinge step so arm immediately clears brow/cheekbone
      const hinge = [p0[0] + side * 0.24, p0[1], p0[2] - 0.04];
      let prev = anchor;
      const hIdx = beads.length;
      beads.push(hinge);
      bonds.push([prev, hIdx]);
      prev = hIdx;

      const pEarTop = [side * earX, yCenter + 0.12, templeZBack];
      const steps = 7;
      for (let s = 1; s <= steps; s++) {
        const t = s / steps;
        // Bow gently outward around the widest parietal bulge around z ~ -0.1
        const bow = 0.09 * Math.sin(t * Math.PI);
        const idx = beads.length;
        beads.push([
          mix(hinge[0], pEarTop[0], Math.pow(t, 0.55)) + side * bow,
          mix(hinge[1], pEarTop[1], t),
          mix(hinge[2], pEarTop[2], t)
        ]);
        bonds.push([prev, idx]);
        prev = idx;
      }

      // Subtle downward ear hook behind the temple
      const hookPts = [
        [side * (earX - 0.04), yCenter - 0.06, templeZBack - 0.22],
        [side * (earX - 0.10), yCenter - 0.26, templeZBack - 0.34]
      ];
      for (let h = 0; h < hookPts.length; h++) {
        const idx = beads.length;
        beads.push(hookPts[h]);
        bonds.push([prev, idx]);
        prev = idx;
      }
    }

    // Guarantee zero visual bead-to-bead overlap against every skull bead (rims, bridge & temple arms)
    if (skullBeads && skullBeads.length) {
      const minPad = 0.035;
      for (let pass = 0; pass < 4; pass++) {
        for (let i = 0; i < beads.length; i++) {
          const g = beads[i];
          for (let j = 0; j < skullBeads.length; j++) {
            const sb = skullBeads[j];
            const minD = sb.radius + glassRadius + minPad;
            const dx = g[0] - sb.x, dy = g[1] - sb.y, dz = g[2] - sb.z;
            const d2 = dx * dx + dy * dy + dz * dz;
            if (d2 < minD * minD && d2 > 1e-10) {
              const d = Math.sqrt(d2);
              const push = (minD - d);
              // Push outward primarily along radial/SDF direction away from skull center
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
    // MARTINI 3 aromatic carbon bead types: SC5 for fullerene skull shell, TC5 for green glasses frames
    const sc4Idx = beadTypeIndex ? (beadTypeIndex["SC5"] ?? beadTypeIndex["SC4"]) : 35;
    const sc5Idx = beadTypeIndex ? (beadTypeIndex["TC5"] ?? beadTypeIndex["SC5"]) : 57;

    const beadsTmp = [];
    const bondsTmp = [];

    // 1. Cranium + cheekbones + maxilla carbon fullerene cage
    const pts = sampleCarbonSurface(sdfCranium, isCraniumCutout, 420, 0.31, 2026);
    const cageBonds = buildCageBonds(pts, isCraniumCutout, 0.44, 4);
    for (let i = 0; i < pts.length; i++) {
      const [x, y, z] = pts[i];
      const c = z > 0.2 ? 0.45 : 0.36;
      beadsTmp.push({
        x, y, z,
        radius: 0.118,
        r: c * 0.94, g: c * 0.97, b: c * 1.03,
        id: 0.05,
        typeIdx: sc4Idx
      });
    }
    for (let k = 0; k < cageBonds.length; k++) {
      bondsTmp.push({
        i: cageBonds[k][0], j: cageBonds[k][1],
        radius: 0.035,
        r: 0.27, g: 0.30, b: 0.35,
        tag: 0.05
      });
    }

    // 2. Crisp orbital rim rings
    for (const side of [-1, 1]) {
      const rStart = beadsTmp.length;
      const nRim = 12;
      for (let k = 0; k < nRim; k++) {
        const ang = (k / nRim) * Math.PI * 2;
        const rx = side * 0.54 + Math.cos(ang) * 0.41;
        const ry = 0.12 + Math.sin(ang) * 0.35;
        const rz = 1.24 - 0.20 * (rx * rx * 0.5 + (ry - 0.12) * (ry - 0.12));
        beadsTmp.push({
          x: rx, y: ry, z: rz,
          radius: 0.104,
          r: 0.54, g: 0.57, b: 0.62,
          id: 0.05,
          typeIdx: sc4Idx
        });
      }
      for (let k = 0; k < nRim; k++) {
        bondsTmp.push({
          i: rStart + k, j: rStart + ((k + 1) % nRim),
          radius: 0.040,
          r: 0.42, g: 0.45, b: 0.50,
          tag: 0.05
        });
      }
    }

    // 3. Explicit sculpted symmetric mandible + upper/lower teeth arches
    appendSculptedJawAndTeeth(beadsTmp, bondsTmp, sc4Idx);

    // 4. Polygonal green glasses (emerald/mint sp2 aromatic carbon frames, clash-free around skull & temples)
    const gOffset = beadsTmp.length;
    const glassRadius = 0.100;
    const glasses = buildPolygonalGlasses(0.14, 1.58, -0.45, 1.64, beadsTmp, glassRadius);
    for (let k = 0; k < glasses.beads.length; k++) {
      const [x, y, z] = glasses.beads[k];
      beadsTmp.push({
        x, y, z,
        radius: glassRadius,
        r: 0.19, g: 0.84, b: 0.66, // vibrant emerald-mint green (#30d6a8)
        id: 0.14,
        typeIdx: sc5Idx
      });
    }
    for (let k = 0; k < glasses.bonds.length; k++) {
      bondsTmp.push({
        i: gOffset + glasses.bonds[k][0],
        j: gOffset + glasses.bonds[k][1],
        radius: 0.050,
        r: 0.14, g: 0.72, b: 0.56,
        tag: 0.14
      });
    }

    // Pack into flat TypedArrays for zero-overhead physics & rendering
    const nBeads = beadsTmp.length;
    const nBonds = bondsTmp.length;
    const pos = new Float64Array(nBeads * 3);
    const radii = new Float32Array(nBeads);
    const colors = new Float32Array(nBeads * 3);
    const ids = new Float32Array(nBeads);
    const typeIdx = new Uint8Array(nBeads);

    let maxR = 0;
    for (let i = 0; i < nBeads; i++) {
      const b = beadsTmp[i];
      const wx = b.x * SKULL_SCALE;
      const wy = b.y * SKULL_SCALE;
      const wz = b.z * SKULL_SCALE;
      pos[i * 3] = wx; pos[i * 3 + 1] = wy; pos[i * 3 + 2] = wz;
      radii[i] = b.radius * SKULL_SCALE; // ~0.148 nm cranium/jaw, ~0.125 nm glasses (matches MARTINI S-beads!)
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
      const bd = bondsTmp[k];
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
