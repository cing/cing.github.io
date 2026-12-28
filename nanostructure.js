(function (globalScope) {
  "use strict";

  // ─── 3D Fullerene-Style Carbon Skull with Polygonal Green Glasses ───
  // Anchored at the origin (0, 0, 0) in MARTINI nm coordinates.
  // Built via analytical SDF + hollow orbital/nasal/mouth cutouts +
  // tangential surface relaxation + covalent sp2 cage bonds.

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

  function sdfSkullShell(x, y, z) {
    const ax = Math.abs(x);

    // Rounded cranial vault
    let d = sdEllipsoid(x, y, z, 0, 0.58, -0.22, 1.44, 1.38, 1.58);

    // Brow ridge & cheekbones (zygomatic arches)
    const brow = sdCapsule(x, y, z, -0.90, 0.52, 1.08, 0.90, 0.52, 1.08, 0.25);
    const cheek = sdEllipsoid(ax, y, z, 0.96, -0.16, 0.86, 0.36, 0.28, 0.36);
    const zygo = sdCapsule(ax, y, z, 1.02, -0.16, 0.72, 1.24, -0.12, -0.22, 0.15);
    d = smoothMin(d, brow, 0.22);
    d = smoothMin(d, smoothMin(cheek, zygo, 0.14), 0.18);

    // Maxilla (upper jaw)
    const maxilla = sdEllipsoid(x, y, z, 0, -0.70, 0.88, 0.76, 0.40, 0.64);
    d = smoothMin(d, maxilla, 0.14);

    // Mandible (lower jaw + chin + ramus)
    const chin = sdEllipsoid(x, y, z, 0, -1.46, 0.94, 0.54, 0.28, 0.40);
    const jawArm = sdCapsule(ax, y, z, 0.48, -1.40, 0.84, 1.04, -0.96, 0.10, 0.18);
    const jawRamus = sdCapsule(ax, y, z, 1.04, -0.96, 0.10, 1.08, -0.24, -0.12, 0.16);
    const mandible = smoothMin(chin, smoothMin(jawArm, jawRamus, 0.14), 0.16);
    d = smoothMin(d, mandible, 0.10);

    // Temporal / sub-zygomatic pinch for unmistakable skull hourglass profile
    const pinch = sdEllipsoid(ax, y, z, 1.05, -0.68, 0.35, 0.42, 0.36, 0.48);
    d = smoothMax(d, -pinch, 0.08);
    return d;
  }

  function isSkullCutout(x, y, z) {
    const ax = Math.abs(x);
    if (z > 0.35) {
      // Hollow orbital eye sockets
      const ex = (ax - 0.54) / 0.40;
      const ey = (y - 0.10) / 0.34;
      if (ex * ex + ey * ey < 1.0) return true;

      // Inverted-triangle piriform nasal cavity
      if (y < -0.12 && y > -0.64 && z > 0.75) {
        const t = (-0.12 - y) / 0.52;
        const halfW = 0.07 + 0.21 * Math.sin(t * Math.PI * 0.82);
        if (ax < halfW) return true;
      }

      // Open mouth slot between upper & lower teeth
      if (y < -0.95 && y > -1.18 && ax < 0.60 && z > 0.72) return true;
    }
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

    // Fast deterministic Fibonacci-sphere seeding projected directly onto SDF = 0 (~25 ms vs 1000 ms!)
    const nSeeds = Math.floor(targetCount * 2.1);
    for (let s = 0; s < nSeeds && pts.length < targetCount; s++) {
      const u = 1.0 - (2.0 * (s + 0.5)) / nSeeds;
      const rHoriz = Math.sqrt(Math.max(0, 1.0 - u * u));
      const theta = s * goldenAngle + (rng() - 0.5) * 0.08;
      // Start near approximate ellipsoidal bounding shell of the skull
      let x = rHoriz * Math.cos(theta) * 1.45;
      let y = u * 1.65 + 0.05;
      let z = rHoriz * Math.sin(theta) * 1.55 - 0.05;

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

    // Light tangential repulsive relaxation on isosurface for uniform fullerene-like spacing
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

  // Crown-panto octagonal glasses frames matching portrait geometry
  function buildPolygonalGlasses(yCenter, zFront, templeZBack, earX) {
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
        const zCurve = zFront - 0.14 * (rx * rx + (cx + rx) * (cx + rx) * 0.16);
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
    beads.push([0, yCenter + 0.18, zFront + 0.03]);
    bonds.push([left.startIdx + 2, bridgeMid], [bridgeMid, right.startIdx + 2]);

    // Temple arms
    for (const side of [-1, 1]) {
      const anchor = side < 0 ? left.startIdx + 9 : right.startIdx + 9;
      const p0 = beads[anchor];
      const pEnd = [side * earX, yCenter + 0.08, templeZBack];
      let prev = anchor;
      for (let s = 1; s <= 6; s++) {
        const t = s / 6;
        const idx = beads.length;
        beads.push([
          mix(p0[0], pEnd[0], Math.pow(t, 0.72)) + side * 0.08 * Math.sin(t * Math.PI),
          mix(p0[1], pEnd[1], t),
          mix(p0[2], pEnd[2], t)
        ]);
        bonds.push([prev, idx]);
        prev = idx;
      }
    }

    return { beads, bonds };
  }

  function buildCarbonSkullWithGreenGlasses(beadTypeIndex) {
    const sc4Idx = beadTypeIndex ? beadTypeIndex["SC4"] : 28;
    const sc5Idx = beadTypeIndex ? beadTypeIndex["SC5"] : 27;

    const beadsTmp = [];
    const bondsTmp = [];

    // 1. Carbon fullerene skull shell
    const pts = sampleCarbonSurface(sdfSkullShell, isSkullCutout, 470, 0.33, 2026);
    const cageBonds = buildCageBonds(pts, isSkullCutout, 0.45, 4);
    for (let i = 0; i < pts.length; i++) {
      const [x, y, z] = pts[i];
      const c = z > 0.2 ? 0.45 : 0.36;
      beadsTmp.push({
        x, y, z,
        radius: 0.112,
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
        const ry = 0.10 + Math.sin(ang) * 0.35;
        const rz = 1.24 - 0.20 * (rx * rx * 0.5 + (ry - 0.10) * (ry - 0.10));
        beadsTmp.push({
          x: rx, y: ry, z: rz,
          radius: 0.088,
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

    // 3. Carbon teeth columns across mouth slot
    for (let tx = -0.45; tx <= 0.46; tx += 0.18) {
      const tz = 1.22 - 0.52 * tx * tx;
      const topIdx = beadsTmp.length;
      beadsTmp.push({
        x: tx, y: -0.94, z: tz,
        radius: 0.078,
        r: 0.58, g: 0.61, b: 0.66,
        id: 0.05,
        typeIdx: sc4Idx
      });
      const botIdx = beadsTmp.length;
      beadsTmp.push({
        x: tx, y: -1.18, z: tz - 0.02,
        radius: 0.078,
        r: 0.54, g: 0.57, b: 0.62,
        id: 0.05,
        typeIdx: sc4Idx
      });
      bondsTmp.push({
        i: topIdx, j: botIdx,
        radius: 0.032,
        r: 0.46, g: 0.49, b: 0.54,
        tag: 0.05
      });
    }

    // 4. Polygonal green glasses (emerald/mint sp2 aromatic carbon frames)
    const gOffset = beadsTmp.length;
    const glasses = buildPolygonalGlasses(0.12, 1.50, -0.18, 1.38);
    for (let k = 0; k < glasses.beads.length; k++) {
      const [x, y, z] = glasses.beads[k];
      beadsTmp.push({
        x, y, z,
        radius: 0.088,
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
      pos[i * 3] = b.x; pos[i * 3 + 1] = b.y; pos[i * 3 + 2] = b.z;
      radii[i] = b.radius;
      colors[i * 3] = b.r; colors[i * 3 + 1] = b.g; colors[i * 3 + 2] = b.b;
      ids[i] = b.id;
      typeIdx[i] = b.typeIdx;
      const r = Math.hypot(b.x, b.y, b.z);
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
      bondRadii[k] = bd.radius;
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
      sdf: sdfSkullShell
    };
  }

  const exported = { buildCarbonSkullWithGreenGlasses };
  if (typeof module !== "undefined" && module.exports) {
    module.exports = exported;
  } else {
    globalScope.NanostructureModule = exported;
  }
})(typeof window !== "undefined" ? window : globalThis);
