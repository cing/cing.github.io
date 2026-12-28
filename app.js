(function () {
  "use strict";

  const { MartiniSimulation, SIM, BEAD_TYPE_INDEX } = window.MartiniSim;
  const { MolRenderer, CHAIN_PALETTE } = window.MolRendererModule;
  const { buildCarbonSkullWithGreenGlasses } = window.NanostructureModule;

  const el = {
    canvas: document.getElementById("viewport"),
    status: document.getElementById("status"),
    toggle: document.getElementById("toggle"),
    reset: document.getElementById("reset")
  };

  function setStatus(message) {
    if (el.status) el.status.textContent = message;
  }

  function pickAccentColor() {
    const color = CHAIN_PALETTE[Math.floor(Math.random() * 8)];
    const r = (color >> 16) & 0xff;
    const g = (color >> 8) & 0xff;
    const b = color & 0xff;
    const hex = "#" + color.toString(16).padStart(6, "0");
    document.documentElement.style.setProperty("--accent", hex);
    document.documentElement.style.setProperty("--accent-rgb", `${r}, ${g}, ${b}`);
  }

  const state = {
    sim: null,
    renderer: null,
    running: true,
    lastFrameTime: 0,
    accumulatorSec: 0,
    fps: 0,
    fpsFrames: 0,
    fpsWindowStart: 0,
    renderMs: 0,
    statusLastUpdate: 0
  };

  // Fixed physics step rate: 60 ticks/sec (6 substeps * 0.020 ps = 0.12 ps/tick -> ~7.2 ps/s)
  const FIXED_STEP_SEC = 1 / 60;

  function reseed(seedOverride) {
    pickAccentColor();
    state.sim.reseed(seedOverride);
    state.renderer.syncTopology(state.sim);
    state.renderer.autoOrbit = true;
    state.accumulatorSec = 0;
  }

  function runMetrics(options) {
    const opts = options || {};
    const seeds = Array.isArray(opts.seeds) && opts.seeds.length ? opts.seeds : [11, 17, 23, 29, 37];
    const warmupCycles = Math.max(0, opts.warmupCycles | 0);
    const measureCycles = Math.max(1, opts.measureCycles | 0);
    const wasRunning = state.running;
    state.running = false;

    const aggregate = {
      seeds: seeds.length,
      warmupCycles,
      measureCycles,
      meanClashes: 0,
      meanPairs: 0,
      meanInterContacts: 0,
      meanIntraContacts: 0,
      meanTotalBeads: 0,
      meanTempK: 0,
      perSeed: []
    };

    try {
      for (let s = 0; s < seeds.length; s++) {
        const seed = seeds[s] | 0;
        const testSim = new MartiniSimulation(seed);
        for (let i = 0; i < warmupCycles; i++) testSim.stepFrame();

        let clashesSum = 0, pairsSum = 0, interSum = 0, intraSum = 0, beadsSum = 0, tempSum = 0;
        for (let i = 0; i < measureCycles; i++) {
          testSim.stepFrame();
          const m = testSim.lastMetrics;
          clashesSum += m.clashes;
          pairsSum += m.totalPairs;
          interSum += m.interContacts;
          intraSum += m.intraContacts;
          beadsSum += m.totalBeads;
          tempSum += m.kineticTempK;
        }

        const res = {
          seed,
          meanClashes: clashesSum / measureCycles,
          meanPairs: pairsSum / measureCycles,
          meanInterContacts: interSum / measureCycles,
          meanIntraContacts: intraSum / measureCycles,
          meanTotalBeads: beadsSum / measureCycles,
          meanTempK: tempSum / measureCycles
        };
        aggregate.perSeed.push(res);
        aggregate.meanClashes += res.meanClashes;
        aggregate.meanPairs += res.meanPairs;
        aggregate.meanInterContacts += res.meanInterContacts;
        aggregate.meanIntraContacts += res.meanIntraContacts;
        aggregate.meanTotalBeads += res.meanTotalBeads;
        aggregate.meanTempK += res.meanTempK;
      }

      const inv = 1 / seeds.length;
      aggregate.meanClashes *= inv;
      aggregate.meanPairs *= inv;
      aggregate.meanInterContacts *= inv;
      aggregate.meanIntraContacts *= inv;
      aggregate.meanTotalBeads *= inv;
      aggregate.meanTempK *= inv;
      return aggregate;
    } finally {
      state.running = wasRunning;
    }
  }

  function installDebugInterface() {
    window.__simDebug = {
      runMetrics,
      sim: () => state.sim,
      renderer: () => state.renderer,
      snapshot: function () {
        const sim = state.sim;
        return {
          cycle: sim.cycle,
          timePs: sim.timePs,
          seed: sim.seed,
          running: state.running,
          totalBeads: sim.nBeads,
          metrics: { ...sim.lastMetrics },
          perf: {
            renderMs: state.renderMs,
            computeMs: sim.computeMs,
            renderFps: state.fps
          }
        };
      }
    };
  }

  function frame(now) {
    requestAnimationFrame(frame);

    if (state.lastFrameTime <= 0) {
      state.lastFrameTime = now;
      state.fpsWindowStart = now;
      return;
    }

    const dtSec = Math.min(0.05, Math.max(0, (now - state.lastFrameTime) / 1000));
    state.lastFrameTime = now;

    if (state.running) {
      state.accumulatorSec += dtSec;
      let steps = 0;
      while (state.accumulatorSec >= FIXED_STEP_SEC && steps < 3) {
        state.sim.stepFrame(SIM.substepsPerFrame);
        state.accumulatorSec -= FIXED_STEP_SEC;
        steps++;
      }
      if (steps === 3) state.accumulatorSec = 0;
    }

    const r0 = performance.now();
    state.renderer.render(state.sim, dtSec);
    const rMs = performance.now() - r0;
    state.renderMs = state.renderMs <= 1e-9 ? rMs : state.renderMs + 0.15 * (rMs - state.renderMs);

    // FPS tracking over 400ms rolling window
    state.fpsFrames += 1;
    const winMs = now - state.fpsWindowStart;
    if (winMs >= 400) {
      const measured = (state.fpsFrames * 1000) / winMs;
      state.fps = state.fps <= 1e-6 ? measured : state.fps + 0.4 * (measured - state.fps);
      state.fpsFrames = 0;
      state.fpsWindowStart = now;
    }

    if (now - state.statusLastUpdate >= 250) {
      state.statusLastUpdate = now;
      const fpsInt = Math.round(state.fps);
      const tempInt = Math.round(state.sim.lastMetrics.kineticTempK);
      if (state.running) {
        setStatus(
          fpsInt > 0
            ? `Dry MARTINI 2.2 · ${fpsInt} FPS · ${tempInt} K`
            : "Simulating protein dynamics..."
        );
      }
    }
  }

  function init() {
    if (!el.canvas) {
      setStatus("Missing WebGL2 canvas element.");
      return;
    }

    pickAccentColor();
    const initialSeed = (Math.floor(Math.random() * 0x7fffffff) + 1) >>> 0;
    const skullNanostructure = buildCarbonSkullWithGreenGlasses(BEAD_TYPE_INDEX);
    state.sim = new MartiniSimulation(initialSeed, skullNanostructure);
    state.renderer = new MolRenderer(el.canvas);
    state.renderer.syncTopology(state.sim);

    installDebugInterface();

    window.addEventListener("resize", () => state.renderer.resize());

    if (el.toggle) {
      el.toggle.addEventListener("click", () => {
        state.running = !state.running;
        el.toggle.textContent = state.running ? "Pause" : "Resume";
        if (!state.running) setStatus("Paused. (Drag to orbit, scroll to zoom)");
      });
    }

    if (el.reset) {
      el.reset.addEventListener("click", () => {
        reseed();
        setStatus("Reseeded.");
      });
    }

    window.addEventListener("keydown", (evt) => {
      if (evt.target && (evt.target.tagName === "INPUT" || evt.target.tagName === "TEXTAREA")) return;
      if (evt.code === "Space") {
        evt.preventDefault();
        if (el.toggle) el.toggle.click();
      } else if (evt.key.toLowerCase() === "r") {
        evt.preventDefault();
        if (el.reset) el.reset.click();
      }
    });

    setStatus("Simulating protein dynamics...");
    requestAnimationFrame(frame);
  }

  try {
    init();
  } catch (err) {
    console.error("Simulation init failed:", err);
    setStatus(`Initialization error: ${err && err.message ? err.message : "WebGL2 unavailable"}`);
  }
})();
