import { h, s } from "./dom.js";

const list = document.querySelector("#stories");
const filter = document.querySelector("#category");
const dialog = document.querySelector("#story-dialog");
const detail = document.querySelector("#story-detail");

const CATEGORY_NAMES = {
  wire: "Wire services", national: "National outlets", international: "International outlets",
  regional: "Regional outlets", specialty: "Specialty outlets",
};
const categoryName = (category) => CATEGORY_NAMES[category] ?? category;
const plural = (count, noun, many = `${noun}s`) => `${count} ${count === 1 ? noun : many}`;

async function load(path) {
  try {
    const response = await fetch(path);
    return response.ok ? await response.json() : null;
  } catch {
    return null;
  }
}

function time(value) {
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return "unknown time";
  const label = date.toLocaleString(undefined, {
    month: "short", day: "numeric", hour: "numeric", minute: "2-digit",
  });
  return h("time", { datetime: value }, label);
}

function groupByCategory(sources) {
  const groups = new Map();
  for (const source of sources) {
    groups.set(source.category, [...(groups.get(source.category) ?? []), source]);
  }
  return [...groups];
}

function sparkline(counts) {
  const max = Math.max(...counts, 1);
  const recent = counts.slice(-24).reduce((sum, count) => sum + count, 0);
  const svg = s("svg", {
    class: "sparkline", role: "img", viewBox: `0 0 ${counts.length * 3} 24`,
    preserveAspectRatio: "none", "aria-label": `${plural(recent, "headline")} in the last day`,
  });
  svg.append(s("rect", { x: 0, y: 23, width: counts.length * 3, height: 1, opacity: "0.4" }));
  counts.forEach((count, hour) => {
    const height = Math.round((count / max) * 24);
    if (height) svg.append(s("rect", { x: hour * 3, y: 24 - height, width: 2, height }));
  });
  return svg;
}

// One cell per tracked source, in the same order for every story, so rows line up as a matrix.
function coverage(story, groups) {
  const covered = new Set(story.sources);
  const total = groups.reduce((sum, [, sources]) => sum + sources.length, 0);
  return h("div", {
    class: "coverage", role: "img",
    "aria-label": `Covered by ${story.n_sources} of ${plural(total, "tracked source")}`,
  }, groups.map(([, sources]) => h("span", {}, sources.map((source) =>
    h("i", { class: covered.has(source.id) ? "on" : "", title: source.name })))));
}

function headlineLink(headline) {
  // Feed URLs are untrusted: only link to web addresses.
  return /^https?:\/\//i.test(headline.url)
    ? h("a", { href: headline.url, target: "_blank", rel: "noreferrer" }, headline.title)
    : headline.title;
}

function showStory(story, groups) {
  const names = new Map(groups.flatMap(([, sources]) => sources.map(({ id, name }) => [id, name])));
  const covered = new Set(story.sources);
  const byCategory = groups.map(([category, sources]) => {
    const present = sources.filter((source) => covered.has(source.id));
    return [
      h("dt", {}, `${categoryName(category)} (${present.length} of ${sources.length})`),
      h("dd", {}, present.map((source) => source.name).join(", ") || "None"),
    ];
  });
  const hidden = story.n_headlines - story.headlines.length;
  detail.replaceChildren(...[
    h("h2", { id: "story-title" }, story.title),
    h("p", { class: "meta" }, `${plural(story.n_headlines, "headline")} from ` +
      `${plural(story.n_sources, "source")}, first seen `, time(story.first_seen)),
    h("h3", {}, "Headlines"),
    h("ul", {}, story.headlines.map((headline) => h("li", {},
      h("strong", {}, names.get(headline.source_id) ?? headline.source_id), ": ", headlineLink(headline)))),
    hidden > 0 ? h("p", { class: "note" }, `${plural(hidden, "older headline")} not shown.`) : null,
    byCategory.length ? h("h3", {}, "Who is covering it") : null,
    byCategory.length ? h("dl", {}, byCategory.flat()) : null,
  ].filter(Boolean));
  dialog.showModal();
  dialog.scrollTop = 0;
}

function storyRow(story, groups) {
  const button = h("button", { type: "button", "aria-haspopup": "dialog" },
    h("span", { class: "headline" }, story.title),
    h("span", { class: "meta" }, `${plural(story.n_sources, "source")}, first seen `, time(story.first_seen)));
  button.addEventListener("click", () => showStory(story, groups));
  return h("li", { class: "story" }, button,
    h("div", { class: "visuals" }, sparkline(story.hourly_counts), groups.length ? coverage(story, groups) : null));
}

function setUpFilter(stories, groups) {
  const categoryOf = new Map(groups.flatMap(([category, sources]) => sources.map(({ id }) => [id, category])));
  const rows = [...list.children];
  const matches = (story, category) =>
    !category || story.sources.some((source) => categoryOf.get(source) === category);
  filter.replaceChildren(
    h("option", { value: "" }, "Any outlet"),
    ...groups.map(([category]) => h("option", { value: category }, categoryName(category))),
  );
  const apply = () => {
    stories.forEach((story, index) => { rows[index].hidden = !matches(story, filter.value); });
    const shown = rows.filter((row) => !row.hidden).length;
    document.querySelector("#shown").textContent =
      `Showing ${shown} of ${plural(rows.length, "story", "stories")}`;
  };
  filter.addEventListener("change", apply);
  apply();
  document.querySelector(".filters").hidden = false;
}

// Arrow keys, Home, and End move between visible stories; Tab still works as usual.
list.addEventListener("keydown", (event) => {
  const buttons = [...list.querySelectorAll(".story:not([hidden]) button")];
  const index = buttons.indexOf(document.activeElement);
  const target = {
    ArrowDown: index + 1, ArrowUp: Math.max(index - 1, 0), Home: 0, End: buttons.length - 1,
  }[event.key];
  if (target === undefined || !buttons[target]) return;
  event.preventDefault();
  buttons[target].focus();
});

async function main() {
  const [payload, health, sourceFile] = await Promise.all([
    load("./data/stories.json"), load("./data/health.json"), load("./data/sources.json"),
  ]);
  const status = document.querySelector("#status");
  if (!payload) {
    status.textContent = "No published stories are available yet.";
    return;
  }
  status.replaceChildren("Updated ", time(payload.generated_at), `. Model: ${payload.model_version}.`);
  if (health) {
    document.querySelector("#health").textContent =
      `${health.run.n_feeds_ok} of ${health.run.n_feeds_total} feeds are up.` +
      (health.fallback ? " The last run fell back to the baseline model." : "");
  }
  const groups = groupByCategory(sourceFile?.sources ?? []);
  list.replaceChildren(...payload.stories.map((story) => storyRow(story, groups)));
  const key = document.querySelector("#key");
  key.textContent = `Bars show headlines per hour over the last ${payload.window_hours} hours.` +
    (groups.length ? ` Each small box is one source, grouped as ${groups.map(([category]) =>
      categoryName(category).toLowerCase()).join(", then ")}. A filled box means it covered the story.` : "") +
    " Select a story for its headlines. Arrow keys move between stories.";
  key.hidden = false;
  if (groups.length) setUpFilter(payload.stories, groups);
}

document.querySelector("#close-dialog").addEventListener("click", () => dialog.close());
dialog.addEventListener("click", (event) => { if (event.target === dialog) dialog.close(); });
main();
