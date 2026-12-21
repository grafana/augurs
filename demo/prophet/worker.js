// Fits and predicts one Prophet model per message, off the main thread.
import init, { Prophet, initLogging } from "../dist/@bsull/augurs/prophet.js";

// augurs logs through the console: keep each line to send back with the result.
const logs = [];
for (const level of ["debug", "log", "info", "warn", "error"]) {
  const original = console[level].bind(console);
  console[level] = (...args) => {
    logs.push(args.join(" ").replace(/;\n/g, ", ").replace(/;$/, "").replace(/ {2,}/g, " "));
    original(...args);
  };
}

const ready = init().then(() => initLogging({ maxLevel: "debug", color: false, showDetailedFields: true }));

// A job is { opts, train, fitOpts, future, grids }; `grids` maps a
// seasonality's name to the dates to show one cycle of it on.
self.onmessage = async ({ data: job }) => {
  let model;
  try {
    await ready;
    logs.length = 0;
    model = new Prophet(job.opts);
    // Say when the fit starts and ends, so the page's timer counts the fit alone.
    self.postMessage({ phase: "fit" });
    let start = performance.now();
    model.fit(job.train, job.fitOpts);
    const fitMs = performance.now() - start;
    self.postMessage({ phase: "predict", fitMs });
    start = performance.now();
    const forecast = model.predict(job.future);
    const predictMs = performance.now() - start;
    const profiles = {};
    for (const [name, grid] of Object.entries(job.grids)) {
      if (forecast.seasonalities.has(name)) {
        profiles[name] = model.predict(grid).seasonalities.get(name);
      }
    }
    self.postMessage({ ok: true, fitMs, predictMs, forecast, profiles, logs });
  } catch (e) {
    self.postMessage({ ok: false, error: e?.message ?? String(e), logs });
  } finally {
    model?.free();
  }
};
