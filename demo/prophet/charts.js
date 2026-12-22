// uPlot charts in the page's theme, with a crosshair tooltip and a table twin.
import uPlot from "../dist/uPlot/uPlot.esm.js";

const FONT = 'system-ui, -apple-system, "Segoe UI", Roboto, sans-serif';

export function theme() {
  const style = getComputedStyle(document.documentElement);
  const v = (name) => style.getPropertyValue(name).trim();
  return {
    ink: v("--ink"),
    ink2: v("--ink-2"),
    grid: v("--grid"),
    baseline: v("--baseline"),
    surface: v("--surface"),
    series: [v("--series-1"), v("--series-2"), v("--series-3")],
  };
}

export function alpha(hex, a) {
  const n = parseInt(hex.slice(1), 16);
  return `rgba(${n >> 16}, ${(n >> 8) & 255}, ${n & 255}, ${a})`;
}

const live = new Map(); // element -> { u, zoomKey, zoom }
const observer = new ResizeObserver((entries) => {
  for (const { target } of entries) {
    const c = live.get(target);
    if (c && target.clientWidth) c.u.setSize({ width: target.clientWidth, height: c.u.height });
  }
});

/**
 * Draw (or redraw) a time series chart into `el`.
 *
 * spec.series: [{ label, color, values, lower?, upper?, points?, faded? }]
 *   `points` draws dots instead of a line; `lower` and `upper` add a band.
 * spec.vlines / spec.hlines: dashed, labelled reference lines.
 * spec.marks: x values to tick with a faint line (changepoints).
 * spec.shadeFrom: shade the plot from this x on (the forecast).
 * spec.formatX(x) for the tooltip, spec.axisX(x) for tick labels, spec.formatY(y).
 * spec.initialZoom: the x range ({ min, max }) to show at first. A zoom is kept
 *   across redraws with the same spec.zoomKey.
 */
export function drawChart(el, spec) {
  const t = theme();
  const old = live.get(el);
  const zoom = old && old.zoomKey === spec.zoomKey ? old.zoom : (spec.initialZoom ?? null);
  if (old) old.u.destroy();
  else el.replaceChildren();

  // Bands first, then dots, then lines, so lines sit on top.
  const data = [spec.x];
  const series = [{}];
  const bands = [];
  const rows = [];
  const add = (values, opts) => (data.push(values), series.push(opts), data.length - 1);
  for (const s of spec.series) {
    const row = { ...s };
    if (s.lower && s.upper) {
      const edge = { stroke: "transparent", width: 0, points: { show: false } };
      row.hi = add(s.upper, { ...edge, label: `${s.label} upper` });
      row.lo = add(s.lower, { ...edge, label: `${s.label} lower` });
      bands.push({ series: [row.hi, row.lo], fill: alpha(s.color, s.faded ? 0.04 : 0.1) });
    }
    rows.push(row);
  }
  for (const row of rows.filter((r) => r.points)) {
    const c = alpha(row.color, row.faded ? 0.35 : 0.8);
    const size = spec.x.length > 4000 ? 2 : 3.5;
    row.idx = add(row.values, {
      label: row.label,
      stroke: c,
      fill: c,
      paths: () => null,
      points: { show: true, size, width: 0, stroke: c, fill: c },
    });
  }
  for (const row of rows.filter((r) => !r.points)) {
    row.idx = add(row.values, {
      label: row.label,
      stroke: alpha(row.color, row.faded ? 0.35 : 1),
      width: 2,
      points: { show: spec.x.length <= 12 },
    });
  }

  const pr = uPlot.pxRatio;
  const formatY = spec.formatY ?? ((v) => v.toLocaleString());
  const axis = {
    stroke: t.ink2,
    font: `12px ${FONT}`,
    grid: { stroke: t.grid, width: 1 },
    ticks: { stroke: t.grid, width: 1, size: 4 },
  };
  const yAxisSize = (_u, values) => (values ? Math.max(...values.map((v) => v.length)) * 7 + 18 : 40);

  const u = new uPlot(
    {
      width: el.clientWidth || 600,
      height: spec.height ?? 320,
      data,
      series,
      bands,
      tzDate: (ts) => uPlot.tzDate(new Date(ts * 1000), "Etc/UTC"),
      legend: { show: false },
      // Room on the right to name the lines where they end.
      ...(rows.some((r) => !r.points) && { padding: [null, 56, null, null] }),
      cursor: {
        y: false,
        drag: { x: true, y: false },
        ...(spec.sync && { sync: { key: spec.sync } }),
      },
      scales: {
        x: { time: true },
        y: {
          range: (_u, min, max) => {
            for (const h of spec.hlines ?? []) [min, max] = [Math.min(min, h.y), Math.max(max, h.y)];
            if (spec.zero) [min, max] = [Math.min(min, 0), Math.max(max, 0)];
            return uPlot.rangeNum(min, max, 0.1, true);
          },
        },
      },
      axes: [
        { ...axis, space: 60, values: spec.axisX ? (_u, splits) => splits.map(spec.axisX) : timeTicks },
        { ...axis, size: yAxisSize, values: (_u, splits) => splits.map(formatY) },
      ],
      hooks: {
        drawClear: [(u) => shade(u, spec, t)],
        draw: [(u) => drawOverlays(u, spec, rows, t, pr, formatY)],
        setScale: [
          (u, key) => {
            if (key !== "x") return;
            const { min, max } = u.scales.x;
            const c = live.get(el);
            if (c) c.zoom = min > spec.x[0] || max < spec.x.at(-1) ? { min, max } : null;
          },
        ],
      },
      plugins: [tooltip(rows, spec, formatY)],
    },
    undefined,
    el,
  );
  live.set(el, { u, zoomKey: spec.zoomKey, zoom: null });
  if (zoom) u.setScale("x", zoom);
  observer.observe(el);
  return u;
}

export function clearChart(el, message) {
  live.get(el)?.u.destroy();
  live.delete(el);
  const p = document.createElement("p");
  p.className = "placeholder";
  p.textContent = message;
  el.replaceChildren(p);
}

// Time axis labels in UTC, as coarse as the tick spacing.
const utc = (opts) => {
  const f = new Intl.DateTimeFormat(undefined, { timeZone: "UTC", ...opts });
  return (seconds) => f.format(seconds * 1000);
};
const TICKS = {
  year: utc({ year: "numeric" }),
  month: utc({ month: "short", year: "numeric" }),
  day: utc({ day: "numeric", month: "short" }),
  time: utc({ hour: "2-digit", minute: "2-digit", hourCycle: "h23" }),
};
function timeTicks(_u, splits, _axis, _space, incr) {
  const day = 86400;
  const f =
    incr >= 365 * day ? TICKS.year : incr >= 28 * day ? TICKS.month : incr >= day ? TICKS.day : TICKS.time;
  return splits.map(f);
}

// Under the grid and series: a faint tint over the forecast.
function shade(u, spec, t) {
  if (spec.shadeFrom == null) return;
  const { left, top, width, height } = u.bbox;
  const x = Math.max(left, u.valToPos(spec.shadeFrom, "x", true));
  if (x >= left + width) return;
  u.ctx.fillStyle = alpha(t.ink, 0.035);
  u.ctx.fillRect(x, top, left + width - x, height);
}

function drawOverlays(u, spec, rows, t, pr, formatY) {
  const { ctx } = u;
  const { left, top, width, height } = u.bbox;
  ctx.save();
  ctx.beginPath();
  ctx.rect(left, top, width, height);
  ctx.clip();
  ctx.font = `${12 * pr}px ${FONT}`;
  ctx.textBaseline = "top";
  ctx.textAlign = "left";

  if (spec.zero) {
    const y = Math.round(u.valToPos(0, "y", true)) + 0.5;
    ctx.strokeStyle = t.baseline;
    ctx.lineWidth = pr;
    ctx.beginPath();
    ctx.moveTo(left, y);
    ctx.lineTo(left + width, y);
    ctx.stroke();
  }

  if (spec.marks?.length) {
    ctx.strokeStyle = alpha(spec.marksColor, 0.3);
    ctx.lineWidth = pr;
    ctx.beginPath();
    for (const m of spec.marks) {
      const x = Math.round(u.valToPos(m, "x", true)) + 0.5;
      ctx.moveTo(x, top);
      ctx.lineTo(x, top + height);
    }
    ctx.stroke();
  }

  ctx.setLineDash([6 * pr, 4 * pr]);
  ctx.lineWidth = 1.5 * pr;
  ctx.strokeStyle = t.ink2;
  ctx.fillStyle = t.ink2;
  for (const v of spec.vlines ?? []) {
    const x = u.valToPos(v.x, "x", true);
    ctx.beginPath();
    ctx.moveTo(x, top);
    ctx.lineTo(x, top + height);
    ctx.stroke();
    // Label to the right of the line, unless it would run off the chart.
    const right = x + 12 * pr + ctx.measureText(v.label).width < left + width;
    ctx.textAlign = right ? "left" : "right";
    ctx.fillText(v.label, right ? x + 6 * pr : x - 6 * pr, top + 6 * pr);
    ctx.textAlign = "left";
  }
  for (const h of spec.hlines ?? []) {
    const y = u.valToPos(h.y, "y", true);
    ctx.beginPath();
    ctx.moveTo(left, y);
    ctx.lineTo(left + width, y);
    ctx.stroke();
    ctx.fillText(`${h.label} ${formatY(h.y)}`, left + 6 * pr, y + 4 * pr);
  }
  ctx.restore();

  // Name each line at its last visible value, nudged apart so names don't overlap.
  const [i0, i1] = u.series[0].idxs;
  const ends = [];
  for (const row of rows.filter((r) => !r.points)) {
    const values = u.data[row.idx];
    let i = i1;
    while (i >= i0 && values[i] == null) i--;
    if (i >= i0) ends.push({ y: u.valToPos(values[i], "y", true), label: row.label });
  }
  ends.sort((a, b) => a.y - b.y);
  const gap = 14 * pr;
  for (let k = 1; k < ends.length; k++) ends[k].y = Math.max(ends[k].y, ends[k - 1].y + gap);
  // Then back up from the bottom, so the last name stays above the x axis.
  for (let k = ends.length - 1; k >= 0; k--) {
    ends[k].y = Math.min(ends[k].y, k === ends.length - 1 ? top + height - gap / 2 : ends[k + 1].y - gap);
  }
  ctx.fillStyle = t.ink;
  ctx.textAlign = "left";
  ctx.textBaseline = "middle";
  for (const e of ends) ctx.fillText(e.label, left + width + 6 * pr, e.y);
}

function tooltip(rows, spec, formatY) {
  let tip;
  return {
    hooks: {
      init(u) {
        tip = document.createElement("div");
        tip.className = "tooltip";
        tip.hidden = true;
        u.over.appendChild(tip);
      },
      setCursor(u) {
        const i = u.cursor.idx;
        if (i == null || u.cursor.left < 0) {
          tip.hidden = true;
          return;
        }
        const lines = [];
        for (const row of rows) {
          const v = u.data[row.idx][i];
          if (v == null) continue;
          const line = document.createElement("div");
          line.className = "tip-row";
          const key = document.createElement("span");
          key.className = row.points ? "key key-dot" : "key key-line";
          key.style.setProperty("--key", row.color);
          const label = document.createElement("span");
          label.className = "tip-label";
          label.textContent = row.label;
          const value = document.createElement("strong");
          value.textContent = formatY(v);
          line.append(key, label, value);
          if (row.lo != null && u.data[row.lo][i] != null) {
            const range = document.createElement("span");
            range.className = "tip-range";
            range.textContent = `${formatY(u.data[row.lo][i])} – ${formatY(u.data[row.hi][i])}`;
            line.append(range);
          }
          lines.push(line);
        }
        const head = document.createElement("div");
        head.className = "tip-head";
        head.textContent = spec.formatX(u.data[0][i]);
        tip.replaceChildren(head, ...lines);
        tip.hidden = false;
        const { left, top } = u.cursor;
        const w = tip.offsetWidth;
        const h = tip.offsetHeight;
        const x = left + 16 + w > u.over.clientWidth ? left - w - 16 : left + 16;
        const y = Math.min(Math.max(0, top - h / 2), u.over.clientHeight - h);
        tip.style.transform = `translate(${Math.max(0, x)}px, ${Math.max(0, y)}px)`;
      },
    },
  };
}

/** A table twin of a chart spec, from row `from` on, at most `limit` rows. */
export function drawTable(el, spec, { from = 0, limit = 2000 } = {}) {
  const formatY = spec.formatY ?? ((v) => v.toLocaleString());
  const cols = [];
  for (const s of spec.series) {
    cols.push({ label: s.label, values: s.values });
    if (s.lower && s.upper) {
      cols.push({ label: `${s.label} lower`, values: s.lower });
      cols.push({ label: `${s.label} upper`, values: s.upper });
    }
  }
  const table = document.createElement("table");
  const head = table.createTHead().insertRow();
  for (const label of ["Date", ...cols.map((c) => c.label)]) {
    const th = document.createElement("th");
    th.scope = "col";
    th.textContent = label;
    head.append(th);
  }
  const body = table.createTBody();
  const to = Math.min(spec.x.length, from + limit);
  for (let i = from; i < to; i++) {
    const tr = body.insertRow();
    tr.insertCell().textContent = spec.formatX(spec.x[i]);
    for (const c of cols) tr.insertCell().textContent = c.values[i] == null ? "" : formatY(c.values[i]);
  }
  const note = document.createElement("p");
  note.className = "table-note";
  note.textContent =
    to - from < spec.x.length - from
      ? `First ${(to - from).toLocaleString()} of ${(spec.x.length - from).toLocaleString()} rows.`
      : `${(to - from).toLocaleString()} rows.`;
  el.replaceChildren(table, note);
}

/** All of a chart spec's rows as CSV, with ISO dates. */
export function toCsv(spec) {
  const cols = [];
  for (const s of spec.series) {
    const name = s.label.toLowerCase().replace(/\W+/g, "_");
    cols.push([name, s.values]);
    if (s.lower && s.upper) cols.push([`${name}_lower`, s.lower], [`${name}_upper`, s.upper]);
  }
  const lines = [["ds", ...cols.map(([n]) => n)].join(",")];
  for (let i = 0; i < spec.x.length; i++) {
    const ds = new Date(spec.x[i] * 1000).toISOString().replace(".000Z", "Z");
    lines.push([ds, ...cols.map(([, v]) => v[i] ?? "")].join(","));
  }
  return lines.join("\n");
}
