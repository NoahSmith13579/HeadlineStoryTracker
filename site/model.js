// Renders the Model page only from data/metrics.json and data/health.json.
// Every section is independent: missing data shows a short note instead of an error.

import { h, s } from "./dom.js";

const tooltip = document.querySelector("#tooltip");
const drawings = [];

// --- Formatting ---

const isNumber = (value) => typeof value === "number" && Number.isFinite(value);
const number = (value, digits = 3) => (isNumber(value) ? value.toFixed(digits) : "n/a");
const percent = (value) =>
  isNumber(value) ? value.toLocaleString("en", { style: "percent", maximumFractionDigits: 1 }) : "n/a";
const count = (value) => (isNumber(value) ? value.toLocaleString("en") : "n/a");
const signed = (value) => (isNumber(value) ? `${value > 0 ? "+" : ""}${number(value)}` : "n/a");
const interval = (ci, format = number) =>
  Array.isArray(ci) && ci.length > 1 ? `${format(ci[0])} to ${format(ci[1])}` : "no interval";
const color = (slot) => `var(--series-${slot})`;

function table(headers, rows) {
  const isNumeric = (index) => headers[index].numeric;
  return h("div", { class: "scroll" }, h("table", {},
    h("thead", {}, h("tr", {}, headers.map((header) =>
      h("th", { scope: "col", class: header.numeric ? "num" : "" }, header.label)))),
    h("tbody", {}, rows.map((row) => h("tr", {}, row.map((cell, index) =>
      h("td", { class: isNumeric(index) ? "num" : "" }, cell)))))));
}

const text = (label) => ({ label });
const numeric = (label) => ({ label, numeric: true });
const estimate = (value, ci) =>
  isNumber(value)
    ? h("span", {}, number(value), h("span", { class: "ci" }, interval(ci)))
    : "n/a";
const dataTable = (headers, rows) =>
  h("details", {}, h("summary", {}, "Show data table"), table(headers, rows));
const note = (content) => h("p", { class: "note" }, content);

function legend(series) {
  return h("ul", { class: "legend" }, series.map((item) => {
    const key = h("span", { class: "key" });
    key.style.background = color(item.slot);
    return h("li", {}, key, item.name);
  }));
}

// --- Tooltip ---

function showTooltip(lines, x, y) {
  tooltip.replaceChildren(...lines.map(([value, label, slot]) => {
    const row = h("div");
    if (slot) {
      const key = h("span", { class: "key" });
      key.style.background = color(slot);
      row.append(key);
    }
    row.append(h("strong", {}, value), ` ${label}`);
    return row;
  }));
  tooltip.hidden = false;
  const box = tooltip.getBoundingClientRect();
  const left = Math.min(x + 12, window.innerWidth - box.width - 8);
  const top = y + 16 + box.height > window.innerHeight ? y - box.height - 12 : y + 16;
  tooltip.style.left = `${Math.max(8, left)}px`;
  tooltip.style.top = `${Math.max(8, top)}px`;
}

const hideTooltip = () => { tooltip.hidden = true; };

function attachTip(node, lines) {
  node.setAttribute("tabindex", "0");
  node.setAttribute("role", "img");
  node.setAttribute("aria-label", lines.map(([value, label]) => `${value} ${label}`).join(", "));
  node.addEventListener("pointermove", (event) => showTooltip(lines, event.clientX, event.clientY));
  node.addEventListener("pointerleave", hideTooltip);
  node.addEventListener("focus", () => {
    const box = node.getBoundingClientRect();
    showTooltip(lines, box.right, box.top);
  });
  node.addEventListener("blur", hideTooltip);
}

// --- Charts: drawn at the container's real width so text never scales down ---

function chart(caption, label, draw) {
  const holder = h("div");
  const figure = h("figure", {}, caption ? h("figcaption", {}, caption) : null, holder);
  drawings.push({ holder, label, draw, width: 0 });
  return figure;
}

function drawCharts() {
  for (const drawing of drawings) {
    const width = Math.floor(drawing.holder.clientWidth);
    if (!width || width === drawing.width) continue;
    drawing.width = width;
    const svg = drawing.draw(width);
    svg.setAttribute("role", "group");
    svg.setAttribute("aria-label", drawing.label);
    drawing.holder.replaceChildren(svg);
  }
}

function linear([low, high], [start, end]) {
  return (value) => start + ((value - low) / (high - low)) * (end - start);
}

const FIFTHS = [0, 1, 2, 3, 4, 5].map((step) => step / 5);

// options: x {scale(range), ticks: [[value, label]], label}, y {domain, ticks, label, format},
// series [{name, slot, points: [{x, y, ci, tip}], step, line}], diagonal, crosshair
function xyChart(width, options) {
  const height = options.height ?? 280;
  const frame = { left: 44, right: width - 12, top: 12, bottom: height - 44 };
  const svg = s("svg", { viewBox: `0 0 ${width} ${height}` });
  const x = options.x.scale([frame.left, frame.right]);
  const y = linear(options.y.domain, [frame.bottom, frame.top]);
  for (const tick of options.y.ticks) {
    svg.append(
      s("line", { class: "gridline", x1: frame.left, x2: frame.right, y1: y(tick), y2: y(tick) }),
      s("text", { x: frame.left - 8, y: y(tick) + 4, "text-anchor": "end" }, options.y.format(tick)),
    );
  }
  svg.append(s("line", {
    class: "axis", x1: frame.left, x2: frame.right, y1: frame.bottom, y2: frame.bottom,
  }));
  for (const [value, label] of options.x.ticks) {
    svg.append(s("text", { x: x(value), y: frame.bottom + 18, "text-anchor": "middle" }, label));
  }
  svg.append(s("text", {
    x: (frame.left + frame.right) / 2, y: height - 6, "text-anchor": "middle",
  }, options.x.label));
  if (options.diagonal) {
    svg.append(s("line", { class: "reference", x1: x(0), y1: y(0), x2: x(1), y2: y(1) }));
  }
  const targets = [];
  options.series.forEach((series, index) => {
    const shift = (options.dodge ?? 0) * (index - (options.series.length - 1) / 2);
    const at = (point) => x(point.x) + shift;
    if (series.line !== false && series.points.length > 1) {
      const path = series.points.map((point, position) => {
        if (!position) return `M${at(point)},${y(point.y)}`;
        // Average precision holds each precision back to the previous recall, so steps do too.
        const corner = `L${at(series.points[position - 1])},${y(point.y)}`;
        return `${series.step ? corner : ""}L${at(point)},${y(point.y)}`;
      }).join("");
      svg.append(s("path", { class: "line", d: path, stroke: color(series.slot) }));
    }
    if (series.step) return;
    for (const point of series.points) {
      if (Array.isArray(point.ci)) {
        svg.append(s("line", {
          class: "whisker", stroke: color(series.slot),
          x1: at(point), x2: at(point), y1: y(point.ci[0]), y2: y(point.ci[1]),
        }));
      }
      svg.append(s("circle", {
        class: "dot", fill: color(series.slot), cx: at(point), cy: y(point.y), r: 5,
      }));
      const target = s("circle", { class: "hit", cx: at(point), cy: y(point.y), r: 12 });
      attachTip(target, point.tip);
      targets.push(target);
    }
  });
  svg.append(...targets);
  if (options.crosshair) addCrosshair(svg, options, x, frame);
  return svg;
}

function addCrosshair(svg, options, x, frame) {
  const line = s("line", { class: "axis", y1: frame.top, y2: frame.bottom, visibility: "hidden" });
  const target = s("rect", {
    class: "hit", x: frame.left, y: frame.top, tabindex: "0", role: "slider",
    width: frame.right - frame.left, height: frame.bottom - frame.top,
    "aria-label": options.crosshair.label, "aria-valuemin": "0", "aria-valuemax": "100",
  });
  let position = 50;
  const move = (next, clientX, clientY) => {
    position = Math.min(100, Math.max(0, next));
    const value = position / 100;
    line.setAttribute("x1", x(value));
    line.setAttribute("x2", x(value));
    line.setAttribute("visibility", "visible");
    const lines = options.crosshair.read(value);
    target.setAttribute("aria-valuenow", position);
    target.setAttribute("aria-valuetext", lines.map(([a, b]) => `${a} ${b}`).join(", "));
    const box = svg.getBoundingClientRect();
    showTooltip(lines, clientX ?? box.left + x(value), clientY ?? box.top + frame.top);
  };
  const hide = () => { line.setAttribute("visibility", "hidden"); hideTooltip(); };
  target.addEventListener("pointermove", (event) => {
    const offset = event.clientX - svg.getBoundingClientRect().left - frame.left;
    move(Math.round((offset / (frame.right - frame.left)) * 100), event.clientX, event.clientY);
  });
  target.addEventListener("pointerleave", hide);
  target.addEventListener("focus", () => move(position));
  target.addEventListener("blur", hide);
  target.addEventListener("keydown", (event) => {
    const step = { ArrowRight: 1, ArrowUp: 1, ArrowLeft: -1, ArrowDown: -1 }[event.key];
    if (!step) return;
    event.preventDefault();
    move(position + step);
  });
  svg.append(line, target);
}

function differenceChart(width, rows) {
  const rowHeight = 36;
  const height = rows.length * rowHeight + 48;
  const frame = { left: 88, right: width - 16, top: 8, bottom: rows.length * rowHeight + 8 };
  const values = rows.flatMap((row) => [row.value, ...(row.ci ?? []), 0]);
  const step = niceStep((Math.max(...values) - Math.min(...values)) / 4);
  const first = Math.floor(Math.min(...values) / step);
  const last = Math.ceil(Math.max(...values) / step);
  const x = linear([first * step, last * step], [frame.left, frame.right]);
  const svg = s("svg", { viewBox: `0 0 ${width} ${height}` });
  for (let tick = first; tick <= last; tick += 1) {
    const at = x(tick * step);
    svg.append(
      s("line", { class: tick ? "gridline" : "axis", x1: at, x2: at, y1: frame.top, y2: frame.bottom }),
      s("text", { x: at, y: frame.bottom + 18, "text-anchor": "middle" }, number(tick * step, 2)),
    );
  }
  svg.append(s("text", {
    x: (frame.left + frame.right) / 2, y: height - 4, "text-anchor": "middle",
  }, "Change in PR-AUC when removed"));
  rows.forEach((row, index) => {
    const y = frame.top + rowHeight * index + rowHeight / 2;
    svg.append(s("text", { x: 0, y: y + 4 }, row.name));
    if (Array.isArray(row.ci)) {
      svg.append(s("line", {
        class: "whisker", stroke: color(1), x1: x(row.ci[0]), x2: x(row.ci[1]), y1: y, y2: y,
      }));
    }
    svg.append(s("circle", { class: "dot", fill: color(1), cx: x(row.value), cy: y, r: 5 }));
    const target = s("rect", {
      class: "hit", x: frame.left, y: y - rowHeight / 2,
      width: frame.right - frame.left, height: rowHeight,
    });
    attachTip(target, [[signed(row.value), row.name], [interval(row.ci, signed), "interval"]]);
    svg.append(target);
  });
  return svg;
}

function niceStep(rough) {
  const power = 10 ** Math.floor(Math.log10(rough || 1));
  return [1, 2, 5, 10].map((factor) => factor * power).find((step) => step >= rough);
}

const unitAxis = (label) => ({
  domain: [0, 1], ticks: FIFTHS, label, format: (value) => number(value, 1),
});
const unitX = (label) => ({
  scale: (range) => linear([0, 1], range),
  ticks: FIFTHS.map((tick) => [tick, number(tick, 1)]),
  label,
});
const categoryX = (names, label) => ({
  scale: ([start, end]) => (index) => start + ((index + 1 / 2) / names.length) * (end - start),
  ticks: names.map((name, index) => [index, name]),
  label,
});

// --- Sections ---

const METHODS = [
  { name: "Cosine similarity", pair: "tuned_cosine_baseline", cluster: "cosine_average" },
  { name: "LightGBM", pair: "lightgbm_calibrated", cluster: "lightgbm_average" },
  { name: "Cross-encoder", offline: "cross_encoder_alone" },
  { name: "Stacked model", offline: "lightgbm_stacked" },
  { name: "Logistic regression", pair: "logistic_regression" },
  { name: "TF-IDF", pair: "tfidf_baseline", cluster: "tfidf_average" },
  { name: "Near-exact titles", cluster: "near_exact_average" },
  { name: "HDBSCAN", cluster: "hdbscan" },
];

function methodResult(metrics, method, split) {
  const offline = split === "group_test" && method.offline;
  const pair = offline
    ? metrics.cross_encoder_level?.group_test?.[method.offline]
    : metrics.pair_level?.[split]?.methods?.[method.pair];
  const cluster = offline
    ? metrics.cross_encoder_level?.cluster_evaluation?.group_test?.[method.offline]
    : metrics.cluster_level?.methods?.[split]?.[method.cluster];
  const rawScores = offline
    ? metrics.cross_encoder_level?.raw_ranking?.[method.offline]
    : metrics.pair_level?.[split]?.raw_ranking?.[method.pair];
  // Only learned models are calibrated; for the rest the reported score already is the raw one.
  const raw = rawScores ??
    (pair ? { average_precision: pair.average_precision, ci_95: pair.ci_95?.average_precision,
      pr_curve: pair.pr_curve } : undefined);
  return { pair, cluster, raw, calibrated: rawScores ? pair : undefined };
}

const LIVE_MODELS = {
  "cosine-baseline": "cosine similarity between headline embeddings",
};

function renderSummary({ metrics, health }) {
  const live = health?.model_version;
  const evaluated = metrics?.pair_level?.model_version;
  return [
    h("p", {}, "The tracker compares pairs of recent headlines and scores how likely each pair is to " +
      "cover the same news event. Average-linkage clustering then groups headlines into stories, and " +
      "each story keeps its identity from one run to the next."),
    h("p", {}, "The live site currently runs ", h("strong", {}, live ?? "an unknown version"),
      LIVE_MODELS[live] ? ` (${LIVE_MODELS[live]}).` : ".",
      health?.fallback ? " The last run fell back to the baseline after a scoring failure." : ""),
    evaluated ? h("p", {}, "The learned model evaluated below is ", h("strong", {}, evaluated),
      live === evaluated ? "." : ". It was evaluated offline and does not decide " +
        "what the live site shows.") : null,
  ];
}

function comparisonSentence(metrics) {
  const { raw } = methodResult(metrics, METHODS[1], "group_test");
  const { pair: cosine } = methodResult(metrics, METHODS[0], "group_test");
  const difference = raw?.difference_vs_cosine;
  if (!isNumber(cosine?.average_precision) || !Array.isArray(difference?.ci_95)) return null;
  const [low, high] = difference.ci_95;
  const verdict = low > 0 ? "ranks held-out pairs better than plain cosine similarity"
    : high < 0 ? "ranks held-out pairs worse than plain cosine similarity"
      : "has not shown a clear advantage over plain cosine similarity on held-out pairs";
  return `The learned model ${verdict} (PR-AUC ${number(raw.average_precision)} against ` +
    `${number(cosine.average_precision)}; difference ${signed(difference.average_precision_difference)}, ` +
    `interval ${interval(difference.ci_95, signed)}).`;
}

function renderLimitations({ metrics }) {
  if (!metrics) return null;
  const agreement = metrics.agreement;
  const recall = metrics.blocking_recall;
  const items = [
    comparisonSentence(metrics),
    "One person labeled all the data, so the labels reflect one reading of what counts as the same story.",
    "Labeling started from groups that cosine similarity had already made, and most were kept as they were. " +
      "That probably favors cosine similarity in comparisons on the original labeled set.",
    isNumber(agreement?.raw_agreement)
      ? `When that person relabeled ${count(agreement.n)} pairs, ${percent(agreement.raw_agreement)} ` +
        `matched (Cohen's kappa ${number(agreement.cohens_kappa, 2)}). The sample favors hard pairs. ` +
        "This was measured before a later review corrected some of the labels."
      : null,
    isNumber(recall?.value)
      ? `Only pairs proposed by a nearest-neighbor search are scored. On labeled stories that search ` +
        `found ${percent(recall.value)} of same-story pairs (${interval(recall.ci_95, percent)}).`
      : null,
    "The test sets are small and cover a few weeks of English-language headlines, so most intervals " +
      "are wide and small differences between methods may be noise.",
    "Only headlines are used. Articles are never read, so stories with vague titles are easy to miss.",
  ];
  return h("ul", {}, items.filter(Boolean).map((item) => h("li", {}, item)));
}

function renderMethods({ metrics }) {
  const rows = METHODS.map((method) => {
    const group = methodResult(metrics, method, "group_test");
    const later = methodResult(metrics, method, "temporal_holdout");
    if (![group.pair, group.cluster, later.pair, later.cluster].some(Boolean)) return null;
    const ranking = ({ raw }) => estimate(raw?.average_precision, raw?.ci_95);
    const grouping = ({ cluster }) => estimate(cluster?.b_cubed_f1, cluster?.b_cubed_f1_ci);
    return [method.name, ranking(group),
      estimate(group.calibrated?.average_precision, group.calibrated?.ci_95?.average_precision),
      grouping(group), ranking(later), grouping(later)];
  }).filter(Boolean);
  if (!rows.length) return null;
  const pairs = metrics.pair_level;
  const perfect = METHODS.some((method) => ["group_test", "temporal_holdout"].some((split) => {
    const ci = methodResult(metrics, method, split).cluster?.b_cubed_f1_ci;
    return ci && ci[0] === ci[1];
  }));
  return [
    h("p", {}, "PR-AUC measures how well a method ranks same-story pairs above other pairs. B-cubed F1 " +
      "measures the finished story groups. Higher is better for both."),
    table([
      text("Method"),
      numeric("PR-AUC, held-out stories"), numeric("PR-AUC after calibration"),
      numeric("B-cubed F1, held-out stories"),
      numeric("PR-AUC, final week"), numeric("B-cubed F1, final week"),
    ], rows),
    note(`Held-out stories: ${count(pairs?.group_test?.n)} pairs. Final week: ` +
      `${count(pairs?.temporal_holdout?.n)} pairs, from the last week of the original ` +
      "labeled set, tested after training on earlier weeks. The smaller figures are 95% intervals from " +
      "resampling stories. n/a means the method was not evaluated that way."),
    note("Calibration turns a learned model's scores into probabilities by merging many scores into a few " +
      "levels. The resulting ties lower PR-AUC, so ranking is shown both before and after."),
    perfect ? note("An interval that starts and ends at the same value means the method made no errors " +
      "on a small sample. It does not mean the method never makes them.") : null,
  ];
}

function renderPrCurves({ metrics }) {
  const series = METHODS.slice(0, 3).map((method, index) => {
    const curve = methodResult(metrics, method, "group_test").raw?.pr_curve;
    if (!curve?.length) return null;
    const points = curve.map((point) => ({ x: point.recall, y: point.precision }));
    return { name: method.name, slot: index + 1, step: true, points: [{ x: 0, y: points[0].y }, ...points] };
  }).filter(Boolean);
  if (!series.length) return null;
  const precisionAt = (item, recall) => item.points.slice(1).find((point) => point.x >= recall)?.y;
  const levels = Array.from({ length: 10 }, (_, index) => (index + 1) / 10);
  return [
    h("p", {}, "Moving right finds more of the true matches. The drop shows how many wrong matches " +
      "come with them. Results are for held-out stories."),
    legend(series),
    chart(null, "Precision by recall for each method", (width) => xyChart(width, {
      x: unitX("Recall"), y: unitAxis("Precision"), series, height: 320,
      crosshair: {
        label: "Recall",
        read: (recall) => [[percent(recall), "recall"], ...series.map((item) =>
          [number(precisionAt(item, recall)), `${item.name} precision`, item.slot])],
      },
    })),
    note("Vertical axis: precision."),
    dataTable([numeric("Recall at least"), ...series.map((item) => numeric(item.name))],
      levels.map((level) => [number(level, 1), ...series.map((item) => number(precisionAt(item, level)))])),
  ];
}

function renderReliability({ metrics }) {
  const splits = [["group_test", "Held-out stories"], ["temporal_holdout", "Final week"]]
    .map(([key, name]) => ({ name, report: metrics.calibration?.[key] }))
    .filter((split) => split.report?.bins?.length);
  if (!splits.length) return null;
  const versions = (report) => [
    { name: "Before calibration", slot: 2, report: report.uncalibrated },
    { name: "After calibration", slot: 1, report },
  ].filter((version) => version.report?.bins?.length);
  const first = splits[0].report;
  const change = isNumber(first.uncalibrated?.ece) ? first.ece - first.uncalibrated.ece : null;
  return [
    h("p", {}, "When the learned model says a pair is a match with a given probability, how often is it " +
      "right? Points on the dashed line are perfectly calibrated."),
    change === null ? null : h("p", {}, `Calibration ${change > 0 ? "made this worse" : "improved this"} ` +
      `on held-out stories: the average gap went from ${number(first.uncalibrated.ece)} to ${number(first.ece)}.`),
    legend(versions(first)),
    h("div", { class: "panels" }, splits.map(({ name, report }) =>
      chart(name, `Reliability diagram, ${name}`, (width) => xyChart(width, {
        x: unitX("Predicted probability"), y: unitAxis("Observed"), diagonal: true,
        series: versions(report).map((version) => ({
          ...version,
          points: version.report.bins.map((bin) => ({
            x: bin.mean_predicted, y: bin.observed_frequency,
            tip: [[percent(bin.observed_frequency), "were matches", version.slot],
              [percent(bin.mean_predicted), "predicted"], [count(bin.n), "pairs"]],
          })),
        })),
      })))),
    note("Vertical axis: share of pairs that were matches. Groups with few pairs move around a lot."),
    dataTable([text("Test set"), text("Version"), numeric("Predicted"), numeric("Observed"), numeric("Pairs")],
      splits.flatMap(({ name, report }) => versions(report).flatMap((version) =>
        version.report.bins.map((bin) => [name, version.name, number(bin.mean_predicted),
          number(bin.observed_frequency), count(bin.n)])))),
  ];
}

const FEATURE_GROUP_NAMES = { semantic: "Embeddings", lexical: "Word overlap", entities: "Names",
  numbers: "Numbers", time: "Timing", source: "Source" };

function renderAblations({ metrics }) {
  const rows = Object.entries(metrics.ablations?.group_test ?? {}).map(([key, report]) => ({
    name: FEATURE_GROUP_NAMES[key] ?? key,
    value: report.change_vs_full?.average_precision_difference,
    ci: report.change_vs_full?.ci_95,
  })).filter((row) => isNumber(row.value)).sort((a, b) => a.value - b.value);
  if (!rows.length) return null;
  return [
    h("p", {}, "This ablation retrains the learned model without one group of features at a time. Further left " +
      "means the model relied on that group more. An interval that crosses zero means no clear effect."),
    chart(null, "Change in PR-AUC when each feature group is removed", (width) => differenceChart(width, rows)),
    dataTable([text("Feature group removed"), numeric("Change in PR-AUC"), numeric("95% interval")],
      rows.map((row) => [row.name, signed(row.value), interval(row.ci, signed)])),
  ];
}

function renderLearningCurve({ metrics }) {
  const report = metrics.learning_curve;
  const series = [["random", "Random stories", 1], ["uncertainty", "Most uncertain stories first", 2]]
    .map(([key, name, slot]) => ({
      name, slot,
      points: Object.entries(report?.[key] ?? {})
        .sort(([a], [b]) => Number(a) - Number(b))
        .filter(([, point]) => isNumber(point.value))
        .map(([fraction, point]) => ({
          fraction: Number(fraction), x: Math.log10(point.mean_training_pairs), y: point.value,
          pairs: point.mean_training_pairs, ci: point.ci_95,
          tip: [[number(point.value), `PR-AUC, ${name.toLowerCase()}`, slot],
            [interval(point.ci_95), "interval"],
            [count(Math.round(point.mean_training_pairs)), "labeled pairs"]],
        })),
    })).filter((item) => item.points.length);
  if (!series.length) return null;
  const all = series.flatMap((item) => item.points.map((point) => point.x));
  const low = Math.floor(Math.min(...all));
  const high = Math.ceil(Math.max(...all));
  const ticks = Array.from({ length: high - low + 1 }, (_, index) => [low + index, count(10 ** (low + index))]);
  return [
    h("p", {}, "The learned model retrained on growing shares of the labeled stories, choosing them " +
      "either at random or by how unsure the model was."),
    legend(series),
    chart(null, "PR-AUC by number of labeled pairs", (width) => xyChart(width, {
      x: { scale: (range) => linear([low, high], range), ticks, label: "Labeled training pairs (log scale)" },
      y: unitAxis("PR-AUC"), series, dodge: 6,
    })),
    note(`Vertical axis: PR-AUC. Averages over ${count(report.repeats)} repeats; bars span the repeats.`),
    dataTable([text("Selection"), numeric("Share of stories"), numeric("Labeled pairs"), numeric("PR-AUC"),
      numeric("Interval")], series.flatMap((item) => item.points.map((point) =>
      [item.name, percent(point.fraction), count(Math.round(point.pairs)), number(point.y), interval(point.ci)]))),
  ];
}

// The rolling version is listed only in the data table, to keep the charts readable.
const PROTOCOLS = [["frozen", "Trained on the first week only"], ["expanding", "Retrained every week"],
  ["rolling", "Retrained every week, recent weeks only"]];

function driftVerdict(report) {
  const verdicts = { worse: [], better: [], unclear: [] };
  for (const [week, point] of Object.entries(report?.protocols?.expanding?.weeks ?? {}).sort()) {
    const ci = point.difference_vs_cosine?.ci_95;
    if (!Array.isArray(ci)) continue;
    verdicts[ci[1] < 0 ? "worse" : ci[0] > 0 ? "better" : "unclear"].push(week);
  }
  const parts = [["worse", "clearly worse in"], ["better", "clearly better in"],
    ["unclear", "no clear difference in"]]
    .filter(([key]) => verdicts[key].length)
    .map(([key, label]) => `${label} ${verdicts[key].join(", ")}`);
  return parts.length ? h("p", {}, `Retrained model against cosine: ${parts.join("; ")}.`) : null;
}

function driftView(report, title) {
  const series = [
    { name: "Cosine similarity", slot: 1, weeks: report?.baseline?.weeks },
    ...PROTOCOLS.map(([key, name], index) =>
      ({ name, slot: index + 2, weeks: report?.protocols?.[key]?.weeks })),
  ].filter((item) => Object.keys(item.weeks ?? {}).length);
  if (!series.length) return null;
  const weeks = [...new Set(series.flatMap((item) => Object.keys(item.weeks)))].sort();
  const plotted = series.map((item) => ({
    ...item,
    points: Object.entries(item.weeks).sort(([a], [b]) => a.localeCompare(b)).map(([week, point]) => ({
      week, x: weeks.indexOf(week), y: point.value, ci: point.ci_95, n: point.n,
      tip: [[number(point.value), `PR-AUC, ${item.name.toLowerCase()}`, item.slot],
        [interval(point.ci_95), "interval"], [count(point.n), `pairs in ${week}`]],
    })),
  }));
  const charted = plotted.filter((item) => item.slot <= 3);
  return { series: charted, content: [
    chart(title, `PR-AUC by week, ${title}`, (width) => xyChart(width, {
      x: categoryX(weeks, "Week tested"), y: unitAxis("PR-AUC"), dodge: 14, series: charted,
    })),
    driftVerdict(report),
    dataTable([text("Week"), text("Method"), numeric("PR-AUC"), numeric("95% interval"), numeric("Pairs")],
      plotted.flatMap((item) => item.points.map((point) =>
        [point.week, item.name, number(point.y), interval(point.ci), count(point.n)]))),
  ] };
}

function renderDrift({ metrics, health }) {
  const views = [
    driftView(metrics?.drift?.gold_weeks, "Original labeled weeks"),
    driftView(metrics?.drift?.supervised_comparison, "Fresh weekly random audits"),
  ].filter(Boolean);
  const trends = health?.drift_trends ?? [];
  if (!views.length && !trends.length) return null;
  return [
    views.length ? [
      h("p", {}, "A model trained on past news can get worse as the news changes. Here, learned models are " +
        "trained on earlier weeks and tested on a later one. Cosine similarity is the reference."),
      legend(views[0].series),
      h("div", { class: "panels" }, views.map((view) => h("div", {}, view.content))),
      note("Vertical axis: PR-AUC, higher is better. Bars are 95% intervals. Compare methods within a " +
        "week, because some weeks are easier than others. The first week has no earlier labels to train " +
        "on, so it shows only cosine. A low score can also mean too little training data, not drift."),
    ] : null,
    trends.length ? [
      h("h3", {}, "How the live headlines are changing"),
      h("p", {}, "These describe the headlines and stories themselves, not accuracy."),
      table([text("Week"), numeric("Runs"), numeric("Similarity to nearest headline"),
        numeric("Single-headline stories"), numeric("Headlines per story"), numeric("New words"),
        numeric("Similarity to previous week")],
      trends.map((row) => [row.week, count(row.n_runs), number(row.mean_top_neighbor_cosine),
        percent(row.singleton_rate), number(row.mean_cluster_size, 2), percent(row.out_of_vocabulary_rate),
        number(row.centroid_cosine_to_previous_week)])),
    ] : null,
  ].flat();
}

function renderLiveAudit({ metrics }) {
  const audit = metrics.live_audit;
  if (!audit?.weeks?.length) return null;
  const names = audit.weeks.map((week) => week.week);
  const series = [["precision", "Precision", 1], ["recall", "Recall", 2]].map(([key, name, slot]) => ({
    name, slot,
    points: audit.weeks.map((week, index) => ({ week, index, value: week.running[key] }))
      .filter(({ value }) => isNumber(value?.value))
      .map(({ week, index, value }) => ({
        x: index, y: value.value, ci: value.ci_95,
        tip: [[percent(value.value), `running ${name.toLowerCase()}`, slot],
          [interval(value.ci_95, percent), "interval"],
          [`${count(week.running.n_true_positive)} of ${count(value.n)}`, `pairs through ${week.week}`]],
      })),
  }));
  const check = audit.uncertainty_calibration;
  const cell = (value) => estimate(value?.value, value?.ci_95);
  return [
    h("p", {}, "In December 2026, weekly random samples of recent headline pairs were labeled by hand and compared " +
      "with the stories the live method built from the same headlines. Precision is how often grouped pairs belonged together. " +
      "Recall is how many true matches were grouped."),
    legend(series),
    chart(null, "Running precision and recall by week", (width) => xyChart(width, {
      x: categoryX(names, "Week"), y: unitAxis("Rate"), series, dodge: 16,
    })),
    note("Each point includes every audit up to that week. Recall counts only pairs the candidate " +
      "search proposed, so true recall may be lower."),
    table([text("Week"), numeric("Pairs"), numeric("Precision"), numeric("Recall"),
      numeric("Running precision"), numeric("Running recall")],
    audit.weeks.map((week) => [week.week, count(week.n), cell(week.precision), cell(week.recall),
      cell(week.running.precision), cell(week.running.recall)])),
    check ? note(`Separate check: on ${count(check.n)} pairs picked because the learned model was unsure, ` +
      `it predicted ${percent(check.mean_predicted)} matches on average and ` +
      `${percent(check.observed_frequency)} were. Those pairs are never counted in the accuracy above.`) : null,
  ];
}

function renderHealth({ health }) {
  if (!health) return null;
  const { run, quality, clustering } = health;
  const tiles = [
    ["Feeds up", `${count(run?.n_feeds_ok)} of ${count(run?.n_feeds_total)}`],
    ["Headlines, last day", count(run?.n_headlines_last_24h)],
    ["Duplicate rate", percent(quality?.dup_rate)],
    ["Missing timestamps", percent(quality?.null_timestamp_rate)],
    ["Stories keeping their ID", percent(clustering?.id_persistence)],
    ["Single-headline stories", percent(clustering?.singleton_rate)],
  ];
  const down = (health.feeds ?? []).filter((feed) => !["ok", "not_modified"].includes(feed.status));
  return [
    h("p", { class: "note" }, `From the pipeline run at ${health.generated_at}.`),
    h("dl", { class: "tiles" }, tiles.map(([label, value]) =>
      h("div", {}, h("dt", {}, label), h("dd", {}, value)))),
    down.length ? h("p", {}, `Feeds with problems: ${down.map((feed) => feed.id).join(", ")}.`) : null,
  ];
}

function renderErrors({ metrics }) {
  const report = metrics.error_taxonomy;
  if (!report?.causes?.length) return null;
  return [
    h("p", {}, "The learned model's mistakes on held-out stories, sorted by a person into likely causes."),
    table([text("Cause"), numeric("Wrongly matched"), numeric("Missed match"), numeric("Total")],
      report.causes.map((row) => [row.cause, count(row.false_positive), count(row.false_negative), count(row.n)])),
    report.n_unreviewed ? note(`${count(report.n_unreviewed)} of ${count(report.n)} errors have not been ` +
      "reviewed yet and are not in the table.") : null,
  ];
}

const SECTIONS = {
  summary: renderSummary, limitations: renderLimitations, methods: renderMethods,
  "pr-curves": renderPrCurves, reliability: renderReliability, ablations: renderAblations,
  "learning-curve": renderLearningCurve, drift: renderDrift, "live-audit": renderLiveAudit,
  health: renderHealth, errors: renderErrors,
};

async function load(path) {
  try {
    const response = await fetch(path);
    return response.ok ? await response.json() : null;
  } catch {
    return null;
  }
}

async function main() {
  const [metrics, health] = await Promise.all([load("./data/metrics.json"), load("./data/health.json")]);
  for (const [id, render] of Object.entries(SECTIONS)) {
    const body = document.querySelector(`#${id} .body`);
    let content = null;
    try {
      content = render({ metrics, health });
    } catch (error) {
      console.warn(`Section ${id} could not be drawn`, error);
    }
    const nodes = [content].flat(2).filter(Boolean);
    body.replaceChildren(...(nodes.length ? nodes : [note("No results available yet.")]));
  }
  const status = document.querySelector("#status");
  status.textContent = metrics
    ? "Every number on this page is read from the project's published result files."
    : "Evaluation results could not be loaded.";
  drawCharts();
  new ResizeObserver(drawCharts).observe(document.querySelector("main"));
}

main();
