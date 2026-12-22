import {
  DATASETS,
  DAY,
  describeFreq,
  describeSpan,
  futureDates,
  inferFreq,
  parseCsv,
  synthetic,
} from "./data.js";
import { clearChart, drawChart, drawTable, theme, toCsv } from "./charts.js";

const $ = (id) => document.getElementById(id);
const form = $("controls");
const els = form.elements;

// Formatting. Dates are UTC throughout, as the CSVs have no time zone.
const UTC = { timeZone: "UTC" };
const dateFormat = (opts) => {
  const f = new Intl.DateTimeFormat(undefined, { ...UTC, ...opts });
  return (seconds) => f.format(seconds * 1000);
};
const fmt = {
  month: dateFormat({ month: "short", year: "numeric" }),
  day: dateFormat({ weekday: "short", day: "numeric", month: "short", year: "numeric" }),
  time: dateFormat({
    day: "numeric",
    month: "short",
    year: "numeric",
    hour: "2-digit",
    minute: "2-digit",
    hourCycle: "h23",
  }),
  monthName: dateFormat({ month: "short" }),
  dayMonth: dateFormat({ day: "numeric", month: "long" }),
  weekday: dateFormat({ weekday: "short" }),
  weekdayLong: dateFormat({ weekday: "long" }),
  weekdayTime: dateFormat({ weekday: "short", hour: "2-digit", minute: "2-digit", hourCycle: "h23" }),
  clock: dateFormat({ hour: "2-digit", minute: "2-digit", hourCycle: "h23" }),
};
const numberFormat = new Intl.NumberFormat(undefined, { maximumSignificantDigits: 4 });
const percentFormat = new Intl.NumberFormat(undefined, { style: "percent", maximumSignificantDigits: 3 });
const num = (v) => numberFormat.format(v);
const pct = (v) => percentFormat.format(v);
const ms = (v) => (v < 1000 ? `${Math.round(v)} ms` : `${(v / 1000).toFixed(v < 10000 ? 2 : 1)} s`);

// Theme: auto follows the system; a choice is remembered.
function setTheme(choice) {
  if (choice === "auto") delete document.documentElement.dataset.theme;
  else document.documentElement.dataset.theme = choice;
  try {
    localStorage.setItem("augurs-theme", choice);
  } catch {}
  for (const b of document.querySelectorAll("[data-theme-choice]")) {
    b.setAttribute("aria-pressed", String(b.dataset.themeChoice === choice));
  }
  render();
}
for (const b of document.querySelectorAll("[data-theme-choice]")) {
  b.addEventListener("click", () => setTheme(b.dataset.themeChoice));
}
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => render());

// Dataset cards, each with a sparkline once its data has loaded.
for (const d of DATASETS) {
  const card = document.createElement("label");
  card.className = "dataset";
  card.innerHTML = `<input type="radio" name="dataset" value="${d.id}" /><span class="dataset-name"></span><span class="dataset-blurb"></span><svg class="spark" viewBox="0 0 100 26" preserveAspectRatio="none" aria-hidden="true"><path /></svg>`;
  card.querySelector(".dataset-name").textContent = d.name;
  card.querySelector(".dataset-blurb").textContent = d.blurb;
  $("datasets").append(card);
}

function sparkline(id, y) {
  const path = form.querySelector(`input[value="${id}"]`).closest(".dataset").querySelector("path");
  const n = Math.min(60, y.length);
  const means = [];
  for (let i = 0; i < n; i++) {
    const a = Math.floor((i * y.length) / n);
    const b = Math.max(a + 1, Math.floor(((i + 1) * y.length) / n));
    let sum = 0;
    for (let j = a; j < b; j++) sum += y[j];
    means.push(sum / (b - a));
  }
  const lo = Math.min(...means);
  const span = Math.max(...means) - lo || 1;
  const d = means.map(
    (v, i) =>
      `${i ? "L" : "M"}${((i / (n - 1)) * 100).toFixed(1)},${(25 - ((v - lo) / span) * 24).toFixed(1)}`,
  );
  path.setAttribute("d", d.join(""));
}

const files = new Map();
function loadFile(d) {
  if (!files.has(d.id)) {
    const loading = fetch(d.file)
      .then((r) => {
        if (!r.ok) throw new Error(`Couldn't load ${d.file}: HTTP ${r.status}.`);
        return r.text();
      })
      .then(parseCsv);
    loading.catch(() => files.delete(d.id));
    files.set(d.id, loading);
  }
  return files.get(d.id);
}
for (const d of DATASETS)
  if (d.file)
    loadFile(d).then(
      (data) => sparkline(d.id, data.y),
      () => {},
    );

let seed = 1;
const syntheticData = () =>
  synthetic({
    seed,
    noise: +els.noise.value,
    seasonality: +els.seasonality.value,
    changes: +els.changes.value,
    outliers: +els.outliers.value,
    years: +els.years.value,
  });
sparkline("synthetic", syntheticData().y);
let pasted = null;

// The series being forecast: { def, data, freq, version }.
let current = null;
let loadError = null;
let selecting = 0;

const BASE = {
  growth: "linear",
  cap: "",
  floor: "",
  changepointPriorScale: 0.05,
  nChangepoints: 25,
  changepointRange: 0.8,
  seasonalityMode: "additive",
};

async function selectDataset(id) {
  const def = DATASETS.find((d) => d.id === id);
  const v = { ...BASE, ...def.defaults };
  els.growth.value = v.growth;
  els.cap.value = v.cap;
  els.floor.value = v.floor;
  els.cps.value = Math.log10(v.changepointPriorScale);
  els.ncp.value = v.nChangepoints;
  els.cpr.value = v.changepointRange;
  els.seasonalityMode.value = v.seasonalityMode;
  for (const name of ["yearly", "weekly", "daily"]) els[name].value = "auto";
  els.holidays.checked = true;
  $("synthetic-controls").hidden = id !== "synthetic";
  $("paste-controls").hidden = id !== "paste";
  const token = ++selecting;
  let data;
  try {
    data = def.file ? await loadFile(def) : id === "synthetic" ? syntheticData() : pasted;
  } catch (e) {
    if (token !== selecting) return;
    current = null;
    loadError = e.message;
    return run();
  }
  if (token === selecting) setData(def, data, v.horizon);
}

function setData(def, data, horizon) {
  // A new synthetic series keeps the old forecast, faded, until the new one is in.
  const keep = current?.def === def && def.id === "synthetic";
  current = data && { def, data, freq: inferFreq(data.ds), version: (current?.version ?? 0) + 1 };
  loadError = null;
  if (!keep)
    for (const kind of KINDS) Object.assign(state[kind], { result: null, status: null, key: null, logs: [] });
  if (current) {
    const max = Math.max(2 * def.defaults.horizon, Math.ceil(data.ds.length / 2), 10);
    els.horizon.max = max;
    els.horizon.value = Math.min(horizon ?? +els.horizon.value, max);
  }
  run();
}

function settings() {
  const opt = (el) => (el.value.trim() === "" ? null : Number(el.value));
  return {
    mode: els.mode.value,
    algorithm: els.algorithm.value,
    mcmcSamples: +els.mcmcSamples.value,
    growth: els.growth.value,
    cap: opt(els.cap),
    floor: opt(els.floor),
    cps: +(10 ** +els.cps.value).toPrecision(2),
    ncp: +els.ncp.value,
    cpr: +els.cpr.value,
    seasonalityMode: els.seasonalityMode.value,
    yearly: els.yearly.value,
    weekly: els.weekly.value,
    daily: els.daily.value,
    holidays: Boolean(current?.def.holidays) && els.holidays.checked,
    horizon: +els.horizon.value,
    intervalWidth: +els.intervalWidth.value,
  };
}

const horizonLabel = (h) => {
  if (!current) return String(h);
  if (!current.freq.months) return describeSpan(h * current.freq.step);
  return h >= 24 ? `${h} months (${(h / 12).toFixed(1)} years)` : `${h} month${h === 1 ? "" : "s"}`;
};

function syncControls() {
  const s = settings();
  const shown = {
    map: s.mode !== "mcmc",
    mcmc: s.mode !== "map",
    logistic: s.growth === "logistic",
    changepoints: s.growth !== "flat",
    holidays: Boolean(current?.def.holidays),
  };
  for (const el of form.querySelectorAll("[data-show]")) el.hidden = !shown[el.dataset.show];
  $("tile-map").hidden = !shown.map;
  $("tile-mcmc").hidden = !shown.mcmc;
  els.noiseOut.value = (+els.noise.value).toFixed(1);
  els.seasonalityOut.value = (+els.seasonality.value).toFixed(1);
  els.changesOut.value = els.changes.value;
  els.outliersOut.value = els.outliers.value;
  els.yearsOut.value = `${els.years.value} year${els.years.value === "1" ? "" : "s"}`;
  els.mcmcSamplesOut.value = s.mcmcSamples;
  els.cpsOut.value = s.cps;
  els.ncpOut.value = s.ncp;
  els.cprOut.value = `first ${Math.round(s.cpr * 100)}%`;
  els.horizonOut.value = horizonLabel(s.horizon);
  els.intervalWidthOut.value = `${Math.round(s.intervalWidth * 100)}%`;
}

// Fitting happens in one worker per kind of run, so MAP and MCMC run side by side.
class Runner {
  #worker = null;
  #pending = null;

  // `onPhase` hears when the fit starts and when it ends, before the result.
  run(job, onPhase) {
    this.cancel();
    this.#worker ??= this.#spawn();
    return new Promise((resolve) => {
      this.#pending = { resolve, onPhase };
      this.#worker.postMessage(job);
    });
  }

  // A fit can't be interrupted, so a busy worker is replaced; its promise never settles.
  cancel() {
    if (!this.#pending) return;
    this.#worker.terminate();
    this.#worker = null;
    this.#pending = null;
  }

  #spawn() {
    const worker = new Worker(new URL("./worker.js", import.meta.url), { type: "module" });
    const settle = (result) => {
      const pending = this.#pending;
      this.#pending = null;
      pending?.resolve(result);
    };
    worker.onmessage = (e) => (e.data.phase ? this.#pending?.onPhase(e.data) : settle(e.data));
    worker.onerror = (e) => {
      e.preventDefault();
      worker.terminate();
      this.#worker = null;
      settle({ ok: false, error: e.message || "The worker failed to start.", logs: [] });
    };
    return worker;
  }
}

const KINDS = ["map", "mcmc"];
// Per kind: the latest result, whether a run is going or failed, and its key and logs.
const state = Object.fromEntries(
  KINDS.map((kind) => [kind, { runner: new Runner(), result: null, status: null, key: null, logs: [] }]),
);
let resamples = 0;

const seasonalityOption = (v) => (v === "auto" ? { type: "auto" } : { type: "manual", enabled: v === "on" });
const range = (start, n, step) => Array.from({ length: n }, (_, i) => start + i * step);

function buildJob(s) {
  const { data, freq, def } = current;
  const bounds = (ds) => {
    const out = { ds };
    if (s.growth === "logistic") {
      out.cap = ds.map(() => s.cap);
      if (s.floor !== null) out.floor = ds.map(() => s.floor);
    }
    return out;
  };
  // One cycle of each seasonality near the start of the data, as Prophet's
  // component plots show them: a year from 1 January, a week from Sunday, a day.
  const first = new Date(data.ds[0] * 1000);
  const jan1 =
    Date.UTC(first.getUTCFullYear() + (first.getUTCMonth() || first.getUTCDate() > 1 ? 1 : 0), 0, 1) / 1000;
  const midnight = Math.floor(data.ds[0] / DAY) * DAY;
  const sunday = midnight + ((7 - new Date(midnight * 1000).getUTCDay()) % 7) * DAY;
  return {
    train: { ...bounds(data.ds), y: data.y },
    future: bounds(data.ds.concat(futureDates(data.ds.at(-1), freq, s.horizon))),
    grids: {
      yearly: bounds(range(jan1, 365, DAY)),
      weekly: bounds(freq.step < DAY ? range(sunday, 7 * 24, 3600) : range(sunday, 7, DAY)),
      daily: bounds(range(midnight + DAY, 24 * 12, 300)),
    },
    opts: {
      growth: s.growth,
      changepointPriorScale: s.cps,
      nChangepoints: s.ncp,
      changepointRange: s.cpr,
      seasonalityMode: s.seasonalityMode,
      yearlySeasonality: seasonalityOption(s.yearly),
      weeklySeasonality: seasonalityOption(s.weekly),
      dailySeasonality: seasonalityOption(s.daily),
      intervalWidth: s.intervalWidth,
      uncertaintySamples: 1000,
      ...(s.holidays && { holidays: def.holidays }),
    },
  };
}

function run() {
  syncControls();
  if (!current) return render();
  const s = settings();
  const invalid =
    s.growth === "logistic" && s.cap === null
      ? "Logistic growth needs a cap."
      : s.growth === "logistic" && s.floor !== null && s.floor >= s.cap
        ? "The cap must be above the floor."
        : null;
  const job = invalid ? null : buildJob(s);
  const common = [current.def.id, current.version, s.growth, s.cap, s.floor, s.cps, s.ncp, s.cpr];
  common.push(s.seasonalityMode, s.yearly, s.weekly, s.daily, s.holidays, s.horizon, s.intervalWidth);
  for (const kind of KINDS) {
    const st = state[kind];
    if (s.mode !== "compare" && s.mode !== kind) {
      st.runner.cancel();
      Object.assign(st, { result: null, status: null, key: null, logs: [] });
      continue;
    }
    // Only rerun what the change affects: a new optimizer doesn't resample MCMC.
    const key = JSON.stringify([...common, kind === "map" ? s.algorithm : [s.mcmcSamples, resamples]]);
    if (key === st.key) continue;
    st.key = key;
    if (st.result) st.result.stale = true;
    if (invalid) {
      st.runner.cancel();
      st.result = null;
      st.logs = [];
      st.status = { error: invalid };
      continue;
    }
    st.status = { running: true };
    const onPhase = ({ phase, fitMs }) => {
      if (st.key !== key) return;
      st.status = phase === "fit" ? { running: true, fitStart: performance.now() } : { running: true, fitMs };
      renderTiles(settings());
    };
    st.runner
      .run(
        {
          ...job,
          opts: kind === "mcmc" ? { ...job.opts, mcmcSamples: s.mcmcSamples } : job.opts,
          fitOpts: kind === "map" ? { algorithm: s.algorithm } : undefined,
        },
        onPhase,
      )
      .then((res) => {
        if (st.key !== key) return;
        st.logs = res.logs;
        st.result = res.ok ? { ...res, grids: job.grids, settings: s } : null;
        st.status = res.ok ? null : { error: res.error };
        render();
      });
  }
  render();
}

// Rendering.

function render() {
  const s = settings();
  renderTiles(s);
  renderLog();
  if (!current) {
    const card = $("forecast-card");
    card.classList.remove("as-table");
    card.querySelector("[data-table-toggle]").setAttribute("aria-pressed", "false");
    card.spec = null;
    const prompt =
      els.dataset.value === "paste" ? "Paste a CSV, then press “Use this data”." : "Loading data…";
    clearChart($("forecast-chart"), loadError ?? prompt);
    for (const card of document.querySelectorAll(".components .chart-card")) card.hidden = true;
    $("forecast-legend").replaceChildren();
    $("components-legend").replaceChildren();
    $("forecast-sub").textContent = "";
    return;
  }
  const t = theme();
  const runs = [
    ["map", "MAP", t.series[0]],
    ["mcmc", "MCMC", t.series[1]],
  ]
    .filter(([kind]) => state[kind].result)
    .map(([kind, label, color]) => ({ kind, label, color, r: state[kind].result }));
  const { data, freq } = current;
  const x = data.ds.concat(futureDates(data.ds.at(-1), freq, s.horizon));
  const ctx = {
    s,
    t,
    runs,
    x,
    n: data.ds.length,
    zoomKey: `${current.def.id}:${current.version}:${s.horizon}`,
    formatX: freq.months ? fmt.month : freq.step >= DAY ? fmt.day : fmt.time,
    bounds:
      s.growth === "logistic" && s.cap !== null
        ? [{ y: s.cap, label: "Cap" }, ...(s.floor !== null ? [{ y: s.floor, label: "Floor" }] : [])]
        : [],
  };
  // Changepoints, from the first run with a linear trend: MAP's if there is one.
  ctx.cpRun =
    $("show-changepoints").checked && runs.find((run) => !run.r.stale && run.r.settings.growth === "linear");
  ctx.marks = ctx.cpRun ? changepoints(ctx.cpRun.r.forecast, ctx.n, data.y) : [];
  renderForecast(ctx);
  renderComponents(ctx);
}

function renderTiles(s) {
  const data = $("tile-data");
  if (current) {
    const { ds } = current.data;
    setTile(
      data,
      ds.length.toLocaleString(),
      "points",
      `${describeFreq(current.freq)}, over ${describeSpan(ds.at(-1) - ds[0])}`,
    );
  } else {
    setTile(data, "–", "", "");
  }
  for (const kind of KINDS) {
    const tile = $(`tile-${kind}`);
    const { status, result } = state[kind];
    tile.querySelector("[data-label]").textContent =
      kind === "map"
        ? `MAP · ${s.algorithm === "newton" ? "Newton" : "L-BFGS"}`
        : `MCMC · ${s.mcmcSamples} samples`;
    tile.classList.toggle("is-running", Boolean(status?.running));
    tile.classList.toggle("is-error", Boolean(status?.error));
    if (status?.running) {
      // The worker says when the fit starts and ends. The count shows only after
      // a second: a shorter fit ends before it means anything, and the end
      // reaches this thread a little late when it's busy drawing.
      const { fitStart, fitMs } = status;
      const elapsed = fitStart === undefined ? 0 : performance.now() - fitStart;
      const [value, unit] =
        fitMs !== undefined
          ? [ms(fitMs), "to fit"]
          : [
              elapsed >= 1000 ? ms(elapsed) : "–",
              fitStart === undefined ? "starting…" : kind === "map" ? "fitting…" : "sampling…",
            ];
      const notes = [fitMs !== undefined && "Predicting…", result && "The faded lines are the last fit."];
      setTile(tile, value, unit, notes.filter(Boolean).join(" "));
    } else if (status?.error) {
      setTile(tile, "–", "", status.error);
    } else if (result) {
      const half = meanHalfWidth(result);
      const interval = Number.isNaN(half) ? "" : ` · interval ±${num(half)}`;
      setTile(tile, ms(result.fitMs), "to fit", `predict ${ms(result.predictMs)}${interval}`);
    } else {
      setTile(tile, "–", "", "");
    }
  }
}

function setTile(tile, value, unit, sub) {
  const v = tile.querySelector("[data-value]");
  v.textContent = value;
  if (unit) {
    const small = document.createElement("small");
    small.textContent = unit;
    v.append(small);
  }
  tile.querySelector("[data-sub]").textContent = sub;
}

// The forecast interval's mean half-width over the horizon.
function meanHalfWidth(r) {
  const iv = r.forecast.yhat.intervals;
  const n = current?.data.ds.length ?? 0;
  if (!iv || iv.lower.length <= n) return NaN;
  let sum = 0;
  for (let i = n; i < iv.lower.length; i++) sum += iv.upper[i] - iv.lower[i];
  return sum / (2 * (iv.lower.length - n));
}

setInterval(() => {
  if (KINDS.some((kind) => state[kind].status?.running)) renderTiles(settings());
}, 100);

// Values predicted at `ds`, placed on the chart's x values (an older forecast
// may have a different horizon).
function align(x, ds, values) {
  if (ds.length === x.length && ds[0] === x[0] && ds.at(-1) === x.at(-1)) return values;
  const at = new Map(ds.map((d, i) => [d, i]));
  return x.map((d) => (at.has(d) ? values[at.get(d)] : null));
}

// A run's line, and its band if the component has intervals.
function line(run, x, ds, f) {
  const out = { label: run.label, color: run.color, faded: run.r.stale };
  const place = (v) => (ds ? align(x, ds, v) : v);
  out.values = place(f.point);
  if (f.intervals) {
    out.lower = place(f.intervals.lower);
    out.upper = place(f.intervals.upper);
  }
  return out;
}

// Where the trend's slope changes by at least 0.01 in Prophet's scaled units:
// the threshold of Prophet's add_changepoints_to_plot.
function changepoints(f, n, y) {
  let yScale = 0;
  for (const v of y) yScale = Math.max(yScale, Math.abs(v));
  const { ds } = f;
  const tr = f.trend.point;
  const tScale = ds[n - 1] - ds[0];
  const out = [];
  let prev = null;
  for (let i = 1; i < n; i++) {
    const dt = ds[i] - ds[i - 1];
    if (dt <= 0) continue;
    const slope = (tr[i] - tr[i - 1]) / dt;
    if (prev !== null && (Math.abs(slope - prev) * tScale) / (yScale || 1) > 0.01) out.push(ds[i - 1]);
    prev = slope;
  }
  return out;
}

function renderLegend(el, items) {
  el.replaceChildren(
    ...items.map(({ label, color, key }) => {
      const item = document.createElement("span");
      item.className = "legend-item";
      const swatch = document.createElement("span");
      swatch.className = `key key-${key}`;
      swatch.style.setProperty("--key", color);
      item.append(swatch, label);
      return item;
    }),
  );
}

function runLegend({ runs, t, s }) {
  const items = runs.map((run) => ({
    label: run.r.stale ? `${run.label} (updating)` : run.label,
    color: run.color,
    key: "line",
  }));
  if (runs.length)
    items.push({ label: `${Math.round(s.intervalWidth * 100)}% interval`, color: t.ink2, key: "band" });
  return items;
}

function showChart(card, spec, tableOpts) {
  card.hidden = false;
  const chart = card.querySelector(".chart");
  const title = card.querySelector("h2, figcaption span").textContent;
  chart.setAttribute("role", "img");
  chart.setAttribute("aria-label", `${title} chart. The Table button shows its data.`);
  card.spec = spec;
  card.tableOpts = tableOpts;
  if (card.classList.contains("as-table")) drawTable(card.querySelector(".table-wrap"), spec, tableOpts);
  else drawChart(chart, spec);
}

function renderForecast(ctx) {
  const { s, t, runs, x, n } = ctx;
  const series = [
    {
      label: "Observed",
      color: t.ink2,
      points: true,
      values: current.data.y.concat(new Array(x.length - n).fill(null)),
    },
    ...runs.map((run) => line(run, x, run.r.forecast.ds, run.r.forecast.yhat)),
  ];
  const { cpRun, marks } = ctx;
  // Long series open on the latest stretch of history and the forecast.
  const hist = x[n - 1] - x[0];
  const ahead = x.at(-1) - x[n - 1];
  const initialZoom =
    hist > 3 * ahead ? { min: x[n - 1] - Math.max(2 * ahead, hist / 5), max: x.at(-1) } : undefined;
  showChart(
    $("forecast-card"),
    {
      x,
      series,
      height: 360,
      sync: "time",
      zoomKey: ctx.zoomKey,
      formatX: ctx.formatX,
      formatY: num,
      vlines: [{ x: x[n - 1], label: `Forecast: ${horizonLabel(s.horizon)}` }],
      hlines: ctx.bounds,
      marks,
      marksColor: cpRun?.color,
      shadeFrom: x[n - 1],
      initialZoom,
    },
    { from: n },
  );
  const items = [{ label: "Observed", color: t.ink2, key: "dot" }, ...runLegend(ctx)];
  if (marks.length)
    items.push({ label: `${marks.length} changepoints (${cpRun.label})`, color: cpRun.color, key: "tick" });
  renderLegend($("forecast-legend"), items);
  $("forecast-sub").textContent = `${current.def.name}, ${horizonLabel(s.horizon)} ahead`;
}

function renderComponents(ctx) {
  const { s, runs, x } = ctx;
  // Seasonalities and holidays are fractions of the trend in multiplicative
  // mode, so an older fit in the other mode is left off their charts.
  const sameMode = runs.filter((run) => run.r.settings.seasonalityMode === s.seasonalityMode);
  const formatY = s.seasonalityMode === "multiplicative" ? pct : num;

  $("c-trend").hidden = !runs.length;
  if (runs.length)
    showChart(
      $("c-trend"),
      {
        x,
        height: 220,
        sync: "time",
        zoomKey: ctx.zoomKey,
        formatX: ctx.formatX,
        formatY: num,
        series: runs.map((run) => line(run, x, run.r.forecast.ds, run.r.forecast.trend)),
        vlines: [{ x: x[ctx.n - 1], label: "Forecast" }],
        hlines: ctx.bounds,
        marks: ctx.marks,
        marksColor: ctx.cpRun?.color,
      },
      { from: ctx.n },
    );

  const subDaily = current.freq.step < DAY;
  const profiles = {
    yearly: { axisX: fmt.monthName, formatX: fmt.dayMonth },
    weekly: { axisX: fmt.weekday, formatX: subDaily ? fmt.weekdayTime : fmt.weekdayLong },
    daily: { axisX: fmt.clock, formatX: fmt.clock },
  };
  for (const [name, formats] of Object.entries(profiles)) {
    const card = $(`c-${name}`);
    const withProfile = sameMode.filter((run) => run.r.profiles[name]);
    card.hidden = !withProfile.length;
    if (!withProfile.length) continue;
    const gx = withProfile[0].r.grids[name].ds;
    showChart(card, {
      x: gx,
      height: 200,
      zero: true,
      ...formats,
      formatY,
      series: withProfile.map((run) => line(run, gx, null, run.r.profiles[name])),
    });
  }

  // All holidays together, as in Prophet's component plots.
  const withHolidays = sameMode.filter((run) => run.r.forecast.holidays.size);
  $("c-holidays").hidden = !withHolidays.length;
  if (withHolidays.length) {
    showChart($("c-holidays"), {
      x,
      height: 200,
      zero: true,
      sync: "time",
      zoomKey: ctx.zoomKey,
      formatX: ctx.formatX,
      formatY,
      series: withHolidays.map((run) => {
        const parts = [...run.r.forecast.holidays.values()];
        const total = run.r.forecast.ds.map((_, i) => parts.reduce((sum, p) => sum + p.point[i], 0));
        return {
          label: run.label,
          color: run.color,
          faded: run.r.stale,
          values: align(x, run.r.forecast.ds, total),
        };
      }),
    });
  }
  renderLegend($("components-legend"), runLegend(ctx));
}

function renderLog() {
  const lines = [];
  for (const kind of KINDS) {
    const label = kind.toUpperCase();
    for (const l of state[kind].logs) lines.push([label, l]);
    if (state[kind].status?.error) lines.push([label, `ERROR ${state[kind].status.error}`]);
  }
  const log = $("log");
  if (!lines.length) {
    log.textContent = "Nothing logged yet.";
  } else {
    log.replaceChildren(
      ...lines.map(([label, l]) => {
        const div = document.createElement("div");
        if (/^WARN/.test(l)) div.className = "warn";
        if (/^ERROR/.test(l)) div.className = "error";
        div.textContent = `[${label}] ${l}`;
        return div;
      }),
    );
  }
  const warnings = lines.filter(([, l]) => /^(WARN|ERROR)/.test(l)).length;
  $("log-count").textContent = warnings
    ? `${warnings} warning${warnings === 1 ? "" : "s"}`
    : String(lines.length);
}

// Events.

const defaultCap = () => {
  let lo = Infinity;
  let hi = -Infinity;
  for (const v of current?.data.y ?? [1]) [lo, hi] = [Math.min(lo, v), Math.max(hi, v)];
  return +(hi + 0.2 * (hi - lo || Math.abs(hi) || 1)).toPrecision(3);
};

let debounce;
let regenerate = false;
form.addEventListener("input", (e) => {
  const { name, type } = e.target;
  if (name === "dataset") {
    // A synthetic slider's pending change mustn't land on the new dataset.
    clearTimeout(debounce);
    regenerate = false;
    return selectDataset(e.target.value);
  }
  if (e.target.id === "show-changepoints") return render();
  if (name === "paste") return;
  if (name === "growth" && e.target.value === "logistic" && els.cap.value === "")
    els.cap.value = defaultCap();
  if (["noise", "seasonality", "changes", "outliers", "years"].includes(name)) regenerate = true;
  syncControls();
  clearTimeout(debounce);
  // Sliders and typing wait for a pause; buttons and boxes apply at once.
  debounce = setTimeout(
    () => {
      if (!regenerate) return run();
      regenerate = false;
      setData(current.def, syntheticData());
    },
    type === "range" || type === "number" ? 250 : 0,
  );
});
form.addEventListener("submit", (e) => e.preventDefault());

$("new-series").addEventListener("click", () => {
  seed += 1;
  const data = syntheticData();
  sparkline("synthetic", data.y);
  setData(current.def, data);
});

$("use-paste").addEventListener("click", () => {
  const error = $("paste-error");
  try {
    pasted = parseCsv(els.paste.value);
  } catch (e) {
    error.textContent = e.message;
    error.hidden = false;
    return;
  }
  error.hidden = true;
  sparkline("paste", pasted.y);
  setData(
    DATASETS.find((d) => d.id === "paste"),
    pasted,
  );
});

$("resample").addEventListener("click", () => {
  resamples += 1;
  run();
});

$("download").addEventListener("click", () => {
  const { spec } = $("forecast-card");
  if (!spec || !current) return;
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([toCsv(spec)], { type: "text/csv" }));
  a.download = `${current.def.id}-forecast.csv`;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
});

document.addEventListener("click", (e) => {
  const button = e.target.closest("[data-table-toggle]");
  if (!button) return;
  const card = button.closest(".chart-card");
  const asTable = card.classList.toggle("as-table");
  button.setAttribute("aria-pressed", String(asTable));
  if (card.spec) showChart(card, card.spec, card.tableOpts);
});

// Start: ?dataset=<id> picks the first dataset.
const wanted = new URLSearchParams(location.search).get("dataset");
els.dataset.value = DATASETS.some((d) => d.id === wanted) ? wanted : "peyton";
setTheme(document.documentElement.dataset.theme ?? "auto");
selectDataset(els.dataset.value);
