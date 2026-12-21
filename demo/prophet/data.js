// Datasets for the demo, and the date handling they need.
// The CSVs are the examples from Prophet's documentation: see data/README.md.

export const DAY = 86400;

const day = (s) => Date.parse(`${s}T00:00:00Z`) / 1000;

// Peyton Manning's playoff games and Super Bowls, from Prophet's holidays docs.
// Each effect also covers the day after the game.
const PLAYOFFS = [
  "2008-01-13",
  "2009-01-03",
  "2010-01-16",
  "2010-01-24",
  "2010-02-07",
  "2011-01-08",
  "2013-01-12",
  "2014-01-12",
  "2014-01-19",
  "2014-02-02",
  "2015-01-11",
  "2016-01-17",
  "2016-01-24",
  "2016-02-07",
];
const SUPERBOWLS = ["2010-02-07", "2014-02-02", "2016-02-07"];
const occurrences = (dates) =>
  dates.map((d) => ({ start: day(d), end: day(d) + DAY, lowerWindow: 0, upperWindow: 1 }));

// `defaults` are applied to the controls when the dataset is picked.
export const DATASETS = [
  {
    id: "peyton",
    name: "Peyton Manning",
    blurb: "Daily log views of his Wikipedia page, with playoff games as holidays",
    file: "data/example_wp_log_peyton_manning.csv",
    holidays: new Map([
      ["playoff", { occurrences: occurrences(PLAYOFFS) }],
      ["superbowl", { occurrences: occurrences(SUPERBOWLS) }],
    ]),
    defaults: { horizon: 365 },
  },
  {
    id: "air",
    name: "Air passengers",
    blurb: "Monthly airline passengers, 1949–60: seasonality grows with the trend",
    file: "data/example_air_passengers.csv",
    defaults: { horizon: 50, seasonalityMode: "multiplicative" },
  },
  {
    id: "retail",
    name: "Retail sales",
    blurb: "Monthly US retail sales, 1992–2016",
    file: "data/example_retail_sales.csv",
    defaults: { horizon: 60 },
  },
  {
    id: "r",
    name: "R language",
    blurb: "Daily log views of the R Wikipedia page, saturating at a cap",
    file: "data/example_wp_log_R.csv",
    defaults: { horizon: 1826, growth: "logistic", cap: 8.5 },
  },
  {
    id: "yosemite",
    name: "Yosemite temps",
    blurb: "Temperature every 5 minutes for two months: 18,700 points",
    file: "data/example_yosemite_temps.csv",
    defaults: { horizon: 864, changepointPriorScale: 0.01 },
  },
  {
    id: "synthetic",
    name: "Synthetic",
    blurb: "Trend changes, seasonality and noise, from sliders you control",
    defaults: { horizon: 180 },
  },
  {
    id: "paste",
    name: "Your data",
    blurb: "Paste a CSV with ds and y columns",
    defaults: { horizon: 30 },
  },
];

const splitRow = (line) => line.split(",").map((c) => c.trim().replace(/^"(.*)"$/, "$1"));

// Dates are read as UTC: "2017-05-01", "2017-05-01 00:05:00", an ISO 8601
// time with a zone, or Unix seconds.
export function parseDate(s) {
  if (/^\d{4}-\d{2}-\d{2}$/.test(s)) return day(s);
  const m = /^(\d{4}-\d{2}-\d{2})[ T](\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?)(Z|[+-]\d{2}:\d{2})?$/.exec(s);
  if (m) return Date.parse(`${m[1]}T${m[2]}${m[3] ?? "Z"}`) / 1000;
  if (/^\d{9,10}(\.\d+)?$/.test(s)) return Number(s);
  return null;
}

const num = (s) => (s === undefined || s.trim() === "" ? NaN : Number(s));

// Rows with a missing or non-numeric y are dropped, as Prophet does;
// the rest are sorted by date.
export function parseCsv(text) {
  const lines = text.split(/\r\n|\r|\n/).filter((l) => l.trim() !== "");
  if (lines.length < 3) throw new Error("Need a header row and at least two rows of data.");
  const header = splitRow(lines[0]).map((h) => h.toLowerCase());
  const [iDs, iY, iCap, iFloor] = ["ds", "y", "cap", "floor"].map((c) => header.indexOf(c));
  if (iDs < 0 || iY < 0) throw new Error('The header row must name a "ds" and a "y" column.');
  const rows = [];
  for (const [n, line] of lines.slice(1).entries()) {
    const cells = splitRow(line);
    const ds = parseDate(cells[iDs] ?? "");
    if (ds === null || Number.isNaN(ds))
      throw new Error(`Row ${n + 2}: can't read the date "${cells[iDs]}".`);
    const y = num(cells[iY]);
    if (Number.isFinite(y)) rows.push({ ds, y, cap: num(cells[iCap]), floor: num(cells[iFloor]) });
  }
  if (rows.length < 2) throw new Error("Need at least two rows with a numeric y.");
  rows.sort((a, b) => a.ds - b.ds);
  const data = { ds: rows.map((r) => r.ds), y: rows.map((r) => r.y) };
  // A cap or floor column only counts if every row has one.
  if (iCap >= 0 && rows.every((r) => Number.isFinite(r.cap))) data.cap = rows.map((r) => r.cap);
  if (iFloor >= 0 && rows.every((r) => Number.isFinite(r.floor))) data.floor = rows.map((r) => r.floor);
  return data;
}

// The typical step between rows: whole months for monthly data, else seconds.
export function inferFreq(ds) {
  const diffs = [];
  for (let i = 1; i < Math.min(ds.length, 1001); i++) diffs.push(ds[i] - ds[i - 1]);
  diffs.sort((a, b) => a - b);
  const step = diffs[Math.floor(diffs.length / 2)] || DAY;
  if (step >= 28 * DAY && step <= 31 * DAY) return { months: 1, step };
  return { step };
}

export function futureDates(last, freq, horizon) {
  const out = new Array(horizon);
  const d = new Date(last * 1000);
  for (let i = 0; i < horizon; i++) {
    out[i] = freq.months
      ? Date.UTC(d.getUTCFullYear(), d.getUTCMonth() + i + 1, Math.min(d.getUTCDate(), 28)) / 1000
      : last + (i + 1) * freq.step;
  }
  return out;
}

export function describeSpan(seconds) {
  const plural = (n, unit) => `${n} ${unit}${n === 1 ? "" : "s"}`;
  if (seconds >= 2 * 365 * DAY) return `${(seconds / 365.25 / DAY).toFixed(1)} years`;
  if (seconds >= 2 * DAY) return plural(Math.round(seconds / DAY), "day");
  if (seconds >= 2 * 3600) return plural(Math.round(seconds / 3600), "hour");
  return plural(Math.round(seconds / 60), "minute");
}

export function describeFreq(freq) {
  if (freq.months) return "monthly";
  if (freq.step === DAY) return "daily";
  if (freq.step === 7 * DAY) return "weekly";
  return `every ${describeSpan(freq.step)}`;
}

// A small seeded PRNG, so a synthetic series stays put until you ask for a new one.
function mulberry32(seed) {
  return () => {
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// Daily data: a trend whose slope changes at a few random points, yearly and
// weekly cycles, Gaussian noise, and a few outliers if asked for.
export function synthetic({ seed, noise, seasonality, changes, outliers, years }) {
  const rand = mulberry32(seed);
  const gauss = () => Math.sqrt(-2 * Math.log(1 - rand())) * Math.cos(2 * Math.PI * rand());
  const n = Math.round(years * 365);
  const start = day("2022-01-01");
  const kinks = new Set(Array.from({ length: changes }, () => Math.floor((0.1 + 0.75 * rand()) * n)));
  let slope = 0.01 + 0.02 * rand();
  let level = 20;
  const ds = new Array(n);
  const y = new Array(n);
  for (let i = 0; i < n; i++) {
    if (kinks.has(i)) slope += (rand() - 0.5) * 0.08;
    level += slope;
    ds[i] = start + i * DAY;
    const yearly = 2 * Math.sin((2 * Math.PI * i) / 365.25) + Math.cos((4 * Math.PI * i) / 365.25);
    const weekday = (i + 6) % 7; // 2022-01-01 was a Saturday
    const weekly = weekday === 0 || weekday === 6 ? -1.5 : 0.6;
    y[i] = level + seasonality * (yearly + weekly) + noise * gauss();
  }
  for (let k = 0; k < outliers; k++) y[Math.floor(rand() * n)] += (rand() < 0.5 ? -1 : 1) * (6 + 6 * rand());
  return { ds, y };
}
