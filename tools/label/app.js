const elements = Object.fromEntries([
  "snapshot-file", "seed-file", "story-import", "story-export", "status",
  "story-mode-button", "pair-mode-button", "story-mode", "pair-mode",
  "story-search", "story-search-count", "story-select", "target-search",
  "target-search-count", "target-select", "story-filter", "story-overview-list",
  "review-progress-text",
  "review-headline-count", "review-progress-bar", "story-review-status",
  "previous-story-button", "next-story-button", "next-unreviewed-button",
  "review-toggle-button", "undo-button", "redo-button",
  "move-button", "split-button", "merge-button",
  "ambiguous-button", "roundup-button", "story-flags", "headline-list",
  "pair-file", "pair-export", "pair-previous", "pair-next", "pair-position",
  "pair-headlines", "pair-same", "pair-different", "pair-ambiguous",
].map((id) => [id, document.getElementById(id)]));

const state = {
  headlines: [],
  headlineById: new Map(),
  stories: [],
  relabels: [],
  selectedHeadline: null,
  pairIndex: 0,
  pairExportName: "agreement_relabel.jsonl",
  storageKey: "",
  undoStack: [],
  redoStack: [],
  preferredStoryId: null,
};

function setStatus(message) {
  elements.status.textContent = message;
}

function parseJsonl(text) {
  return text.split(/\r?\n/).filter((line) => line.trim()).map((line, index) => {
    try {
      const value = JSON.parse(line);
      if (!value || Array.isArray(value) || typeof value !== "object") {
        throw new Error("record must be a JSON object");
      }
      return value;
    } catch (error) {
      throw new Error(`Line ${index + 1}: ${error.message}`);
    }
  });
}

function toJsonl(records) {
  return records.map((record) => JSON.stringify(record)).join("\n") + "\n";
}

function fileText(file) {
  if (!file) return Promise.reject(new Error("Choose a file first."));
  return file.text();
}

function stableHash(value) {
  let hash = 2166136261;
  for (const character of value) {
    hash ^= character.charCodeAt(0);
    hash = Math.imul(hash, 16777619);
  }
  return (hash >>> 0).toString(16);
}

function seededShuffle(values, seed = 1337) {
  const shuffled = values.slice();
  let stateValue = seed >>> 0;
  const random = () => {
    stateValue = (stateValue + 0x6d2b79f5) >>> 0;
    let value = stateValue;
    value = Math.imul(value ^ (value >>> 15), value | 1);
    value ^= value + Math.imul(value ^ (value >>> 7), value | 61);
    return ((value ^ (value >>> 14)) >>> 0) / 4294967296;
  };
  for (let index = shuffled.length - 1; index > 0; index -= 1) {
    const other = Math.floor(random() * (index + 1));
    [shuffled[index], shuffled[other]] = [shuffled[other], shuffled[index]];
  }
  return shuffled;
}

function validateStories(stories) {
  const seen = new Set();
  const ids = new Set();
  for (const story of stories) {
    if (!story.story_id || !Array.isArray(story.headline_ids) || !story.headline_ids.length) {
      throw new Error("Every story needs a story_id and at least one headline_id.");
    }
    if (seen.has(story.story_id)) throw new Error(`Duplicate story_id ${story.story_id}.`);
    seen.add(story.story_id);
    for (const id of story.headline_ids) {
      if (!state.headlineById.has(id)) throw new Error(`Unknown headline ID ${id}.`);
      if (ids.has(id)) throw new Error(`Headline ${id} appears in multiple stories.`);
      ids.add(id);
    }
  }
  if (ids.size !== state.headlines.length) {
    throw new Error(`Labels cover ${ids.size} of ${state.headlines.length} headlines.`);
  }
  return stories.map((story) => ({
    story_id: story.story_id,
    headline_ids: story.headline_ids.slice(),
    ambiguous: Boolean(story.ambiguous),
    roundup: Boolean(story.roundup),
    reviewed: Boolean(story.reviewed),
  }));
}

function currentStory() {
  return state.stories.find((story) => story.story_id === elements["story-select"].value);
}

function titleForStory(story) {
  const headline = story.headline_ids.map((id) => state.headlineById.get(id)).find(Boolean);
  const title = headline?.title_raw || headline?.title_clean || "(untitled)";
  const status = story.reviewed ? "Reviewed" : "Needs review";
  return `${status} · ${story.story_id} · ${story.headline_ids.length} · ${title.slice(0, 72)}`;
}

function storyOrder() {
  return seededShuffle(state.stories.map((story) => story.story_id));
}

function storyMatchesSearch(story, query) {
  const search = query.trim().toLocaleLowerCase();
  if (!search) return true;
  return story.headline_ids.some((id) => {
    const headline = state.headlineById.get(id);
    return [headline?.title_raw, headline?.title_clean]
      .some((title) => String(title || "").toLocaleLowerCase().includes(search));
  });
}

function storyMatchesFilter(story, filter) {
  if (filter === "needs-review") return !story.reviewed;
  if (filter === "reviewed") return story.reviewed;
  if (filter === "ambiguous") return story.ambiguous;
  if (filter === "roundup") return story.roundup;
  if (filter === "single") return story.headline_ids.length === 1;
  return true;
}

function matchingStoryIds() {
  return storyOrder().filter((id) => storyMatchesSearch(
    state.stories.find((story) => story.story_id === id),
    elements["story-search"].value,
  ) && storyMatchesFilter(
    state.stories.find((story) => story.story_id === id),
    elements["story-filter"].value,
  ));
}

function renderStoryOverview(storyIds, currentId) {
  elements["story-overview-list"].replaceChildren();
  for (const storyId of storyIds) {
    const story = state.stories.find((item) => item.story_id === storyId);
    const headline = story.headline_ids.map((id) => state.headlineById.get(id)).find(Boolean);
    const title = headline?.title_raw || headline?.title_clean || "(untitled)";
    const option = document.createElement("button");
    option.type = "button";
    option.className = "story-overview-card";
    option.setAttribute("aria-pressed", String(story.story_id === currentId));
    option.addEventListener("click", () => {
      elements["story-select"].value = story.story_id;
      state.selectedHeadline = null;
      renderStorySelectors();
    });

    const heading = document.createElement("span");
    heading.className = "overview-card-heading";
    const status = document.createElement("span");
    status.className = story.reviewed ? "overview-status is-reviewed" : "overview-status";
    status.textContent = story.reviewed ? "Reviewed" : "Needs review";
    const count = document.createElement("span");
    count.className = "overview-headline-count";
    count.textContent = `${story.headline_ids.length} ${story.headline_ids.length === 1 ? "headline" : "headlines"}`;
    heading.append(status, count);

    const preview = document.createElement("span");
    preview.className = "overview-title";
    preview.textContent = title;
    const flags = [];
    if (story.ambiguous) flags.push("Ambiguous");
    if (story.roundup) flags.push("Roundup");
    option.append(heading, preview);
    if (flags.length) {
      const flagLine = document.createElement("span");
      flagLine.className = "overview-flags";
      flagLine.textContent = flags.join(" · ");
      option.append(flagLine);
    }
    elements["story-overview-list"].append(option);
  }
}

function updateHistoryButtons() {
  elements["undo-button"].disabled = !state.undoStack.length;
  elements["redo-button"].disabled = !state.redoStack.length;
}

function captureStoryState() {
  return {
    stories: state.stories.map((story) => ({
      ...story,
      headline_ids: story.headline_ids.slice(),
    })),
    storyId: elements["story-select"].value,
    selectedHeadline: state.selectedHeadline,
  };
}

function beginStoryEdit() {
  state.undoStack.push(captureStoryState());
  if (state.undoStack.length > 50) state.undoStack.shift();
  state.redoStack = [];
  updateHistoryButtons();
}

function restoreStoryState(snapshot) {
  state.stories = snapshot.stories.map((story) => ({
    ...story,
    headline_ids: story.headline_ids.slice(),
  }));
  state.preferredStoryId = snapshot.storyId;
  state.selectedHeadline = snapshot.selectedHeadline;
  renderStorySelectors();
  saveLocal();
}

function undoStoryEdit() {
  if (!state.undoStack.length) return;
  state.redoStack.push(captureStoryState());
  restoreStoryState(state.undoStack.pop());
  updateHistoryButtons();
  setStatus("Undid the last story edit.");
}

function redoStoryEdit() {
  if (!state.redoStack.length) return;
  state.undoStack.push(captureStoryState());
  restoreStoryState(state.redoStack.pop());
  updateHistoryButtons();
  setStatus("Redid the story edit.");
}

function updateReviewProgress() {
  const reviewedStories = state.stories.filter((story) => story.reviewed);
  const reviewedHeadlineCount = reviewedStories.reduce(
    (total, story) => total + story.headline_ids.length,
    0,
  );
  elements["review-progress-text"].textContent = state.stories.length
    ? `${reviewedStories.length} of ${state.stories.length} stories reviewed`
    : "No stories loaded.";
  elements["review-headline-count"].textContent = state.headlines.length
    ? `${reviewedHeadlineCount} of ${state.headlines.length} headlines in reviewed stories`
    : "";
  elements["review-progress-bar"].max = Math.max(1, state.stories.length);
  elements["review-progress-bar"].value = reviewedStories.length;
}

function renderStorySelectors() {
  const orderedIds = storyOrder();
  const matchingIds = matchingStoryIds();
  const previous = state.preferredStoryId || elements["story-select"].value;
  state.preferredStoryId = null;
  const previousTarget = elements["target-select"].value;
  elements["story-select"].replaceChildren();
  elements["target-select"].replaceChildren();
  for (const storyId of matchingIds) {
    const story = state.stories.find((item) => item.story_id === storyId);
    const option = document.createElement("option");
    option.value = story.story_id;
    option.textContent = titleForStory(story);
    elements["story-select"].append(option);
  }
  const chosen = matchingIds.includes(previous)
    ? previous
    : matchingIds[0];
  if (chosen) elements["story-select"].value = chosen;
  const targetIds = orderedIds.filter((id) => (
    id !== chosen
    && storyMatchesSearch(
      state.stories.find((story) => story.story_id === id),
      elements["target-search"].value,
    )
  ));
  for (const storyId of targetIds) {
    const story = state.stories.find((item) => item.story_id === storyId);
    const option = document.createElement("option");
    option.value = story.story_id;
    option.textContent = titleForStory(story);
    elements["target-select"].append(option);
  }
  const chosenTarget = targetIds.includes(previousTarget) ? previousTarget : targetIds[0];
  if (chosenTarget) elements["target-select"].value = chosenTarget;
  const ready = state.headlines.length > 0;
  elements["story-search"].disabled = !ready || !state.stories.length;
  elements["target-search"].disabled = !ready || !chosen;
  elements["story-select"].disabled = !ready || !matchingIds.length;
  elements["story-filter"].disabled = !ready || !state.stories.length;
  elements["target-select"].disabled = !ready || !chosen || !elements["target-select"].options.length;
  elements["previous-story-button"].disabled = !ready || matchingIds.length < 2;
  elements["next-story-button"].disabled = !ready || matchingIds.length < 2;
  elements["next-unreviewed-button"].disabled = !ready || !matchingIds.some(
    (id) => id !== chosen && !state.stories.find((story) => story.story_id === id).reviewed,
  );
  const query = elements["story-search"].value.trim();
  elements["story-search-count"].textContent = query
    ? `${matchingIds.length} stories match.`
    : `${matchingIds.length} stories shown.`;
  const targetQuery = elements["target-search"].value.trim();
  const availableTargets = state.stories.length - (chosen ? 1 : 0);
  elements["target-search-count"].textContent = targetQuery
    ? `${targetIds.length} of ${availableTargets} target stories match.`
    : `${targetIds.length} target stories.`;
  for (const id of [
    "move-button", "split-button", "merge-button", "ambiguous-button", "roundup-button",
  ]) {
    elements[id].disabled = !ready || !chosen;
  }
  elements["review-toggle-button"].disabled = !ready || !chosen;
  elements["story-export"].disabled = !ready;
  updateReviewProgress();
  renderStoryOverview(matchingIds, chosen);
  updateHistoryButtons();
  renderCurrentStory();
}

function renderCurrentStory() {
  const story = currentStory();
  elements["headline-list"].replaceChildren();
  elements["story-review-status"].textContent = story
    ? story.reviewed ? "Reviewed by you" : "Needs your review"
    : "";
  elements["story-review-status"].classList.toggle("is-reviewed", Boolean(story?.reviewed));
  elements["review-toggle-button"].textContent = story?.reviewed
    ? "Mark needs review (V)"
    : "Mark reviewed (V)";
  elements["story-flags"].textContent = story
    ? [story.ambiguous ? "Ambiguous" : "", story.roundup ? "Roundup/briefing" : ""]
      .filter(Boolean).join(" · ")
    : "";
  if (!story) {
    elements["review-toggle-button"].disabled = true;
    elements["move-button"].disabled = true;
    elements["split-button"].disabled = true;
    elements["merge-button"].disabled = true;
    elements["ambiguous-button"].disabled = true;
    elements["roundup-button"].disabled = true;
    return;
  }
  for (const id of story.headline_ids) {
    const headline = state.headlineById.get(id);
    const card = document.createElement("article");
    card.className = "headline-card";
    const label = document.createElement("label");
    const radio = document.createElement("input");
    radio.type = "radio";
    radio.name = "selected-headline";
    radio.value = id;
    radio.checked = state.selectedHeadline === id;
    radio.addEventListener("change", () => {
      state.selectedHeadline = id;
      renderCurrentStory();
    });
    const content = document.createElement("span");
    content.textContent = headline.title_raw || headline.title_clean || "(untitled)";
    const meta = document.createElement("small");
    meta.className = "headline-meta";
    meta.textContent = `${headline.source_id} · ${headline.published_at || headline.first_seen_at || "time unknown"}`;
    content.append(document.createElement("br"), meta);
    label.append(radio, content);
    card.append(label);
    elements["headline-list"].append(card);
  }
  const selected = story.headline_ids.includes(state.selectedHeadline);
  elements["move-button"].disabled = !selected || !elements["target-select"].options.length;
  elements["split-button"].disabled = !selected || story.headline_ids.length < 2;
  elements["merge-button"].disabled = !elements["target-select"].options.length;
  elements["ambiguous-button"].textContent = story.ambiguous
    ? "Clear ambiguity (A)"
    : "Flag ambiguous (A)";
  elements["roundup-button"].textContent = story.roundup
    ? "Clear roundup (R)"
    : "Mark roundup (R)";
}

function saveLocal() {
  if (!state.storageKey) return;
  try {
    localStorage.setItem(state.storageKey, JSON.stringify({
      stories: state.stories,
      relabels: state.relabels,
    }));
    setStatus(`Autosaved ${state.stories.length} story labels locally.`);
  } catch (error) {
    setStatus(`Autosave failed: ${error.message}. Export your labels to avoid losing work.`);
  }
}

function updateStories() {
  state.stories = state.stories
    .filter((story) => story.headline_ids.length)
    .map((story) => ({ ...story, headline_ids: story.headline_ids.slice().sort() }));
  renderStorySelectors();
  saveLocal();
}

function navigateStory(direction, onlyUnreviewed = false) {
  const ids = matchingStoryIds();
  if (!ids.length) return;
  const currentId = elements["story-select"].value;
  const currentIndex = ids.indexOf(currentId);
  for (let offset = 1; offset <= ids.length; offset += 1) {
    const index = (currentIndex + direction * offset + ids.length) % ids.length;
    const story = state.stories.find((item) => item.story_id === ids[index]);
    if (!onlyUnreviewed || !story.reviewed) {
      elements["story-select"].value = story.story_id;
      state.selectedHeadline = null;
      renderStorySelectors();
      return;
    }
  }
  setStatus("All matching stories have been reviewed.");
}

function newStoryId() {
  let id;
  do {
    id = `story_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 8)}`;
  } while (state.stories.some((story) => story.story_id === id));
  return id;
}

function download(name, text) {
  const url = URL.createObjectURL(new Blob([text], { type: "application/jsonl" }));
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = name;
  document.body.append(anchor);
  anchor.click();
  anchor.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function loadStories(stories, source) {
  state.stories = validateStories(stories);
  state.undoStack = [];
  state.redoStack = [];
  state.preferredStoryId = null;
  state.selectedHeadline = null;
  renderStorySelectors();
  saveLocal();
  setStatus(`Loaded ${state.stories.length} stories from ${source}.`);
}

function setMode(mode) {
  const pair = mode === "pair";
  elements["story-mode"].hidden = pair;
  elements["pair-mode"].hidden = !pair;
  elements["story-mode-button"].setAttribute("aria-pressed", String(!pair));
  elements["pair-mode-button"].setAttribute("aria-pressed", String(pair));
}

function renderPair() {
  elements["pair-headlines"].replaceChildren();
  const relabel = state.relabels[state.pairIndex];
  const ready = Boolean(relabel && state.headlineById.size);
  for (const id of ready ? [relabel.a_id, relabel.b_id] : []) {
    const headline = state.headlineById.get(id);
    if (!headline) {
      setStatus(`Agreement pair references headline ${id}, which is not in the loaded snapshot.`);
      return;
    }
    const card = document.createElement("article");
    card.className = "pair-card";
    const title = document.createElement("p");
    title.textContent = headline.title_raw || headline.title_clean || "(untitled)";
    const meta = document.createElement("small");
    meta.className = "headline-meta";
    meta.textContent = `${headline.source_id} · ${headline.published_at || headline.first_seen_at || "time unknown"}`;
    card.append(title, meta);
    elements["pair-headlines"].append(card);
  }
  elements["pair-position"].textContent = ready
    ? `${state.pairIndex + 1} of ${state.relabels.length}`
    : "Load an agreement relabel file.";
  for (const id of ["pair-previous", "pair-next", "pair-same", "pair-different", "pair-ambiguous", "pair-export"]) {
    elements[id].disabled = !ready;
  }
  elements["pair-previous"].disabled = !ready || state.pairIndex === 0;
  elements["pair-next"].disabled = !ready || state.pairIndex >= state.relabels.length - 1;
}

function savePairLabel(label, ambiguous = false) {
  const row = state.relabels[state.pairIndex];
  if (!row) return;
  row.label = ambiguous ? null : label;
  row.ambiguous = ambiguous;
  if (state.pairIndex < state.relabels.length - 1) state.pairIndex += 1;
  renderPair();
  saveLocal();
}

function currentMode() {
  return elements["pair-mode"].hidden ? "story" : "pair";
}

elements["snapshot-file"].addEventListener("change", async (event) => {
  try {
    state.headlines = parseJsonl(await fileText(event.target.files[0]));
    state.headlineById = new Map(state.headlines.map((headline) => [headline.id, headline]));
    if (state.headlineById.size !== state.headlines.length) {
      throw new Error("Snapshot headline IDs must be unique.");
    }
    state.storageKey = `hst-labels:${stableHash(state.headlines.map((item) => item.id).sort().join("|"))}`;
    state.undoStack = [];
    state.redoStack = [];
    state.preferredStoryId = null;
    const saved = localStorage.getItem(state.storageKey);
    if (saved) {
      const local = JSON.parse(saved);
      if (local.stories) {
        state.stories = validateStories(local.stories);
        renderStorySelectors();
      }
      state.relabels = local.relabels || [];
    } else {
      state.stories = [];
      state.relabels = [];
    }
    if (state.stories.length) {
      renderStorySelectors();
      setStatus(`Restored ${state.stories.length} story labels from localStorage.`);
    } else {
      setStatus(`Loaded ${state.headlines.length} headlines. Now load the baseline seed stories.`);
    }
    renderPair();
  } catch (error) {
    setStatus(`Snapshot load failed: ${error.message}`);
  }
});

elements["seed-file"].addEventListener("change", async (event) => {
  try {
    if (!state.headlines.length) throw new Error("Load the headline snapshot first.");
    const stories = parseJsonl(await fileText(event.target.files[0]));
    loadStories(stories, "seed file");
  } catch (error) {
    setStatus(`Seed load failed: ${error.message}`);
  }
});

elements["story-import"].addEventListener("change", async (event) => {
  try {
    if (!state.headlines.length) throw new Error("Load the headline snapshot first.");
    loadStories(parseJsonl(await fileText(event.target.files[0])), "imported file");
  } catch (error) {
    setStatus(`Story import failed: ${error.message}`);
  }
});

elements["story-export"].addEventListener("click", () => {
  try {
    const stories = validateStories(state.stories)
      .sort((a, b) => a.story_id.localeCompare(b.story_id));
    download("stories.jsonl", toJsonl(stories));
    setStatus(`Exported ${stories.length} story labels.`);
  } catch (error) {
    setStatus(`Story export failed: ${error.message}`);
  }
});

elements["previous-story-button"].addEventListener("click", () => navigateStory(-1));
elements["next-story-button"].addEventListener("click", () => navigateStory(1));
elements["next-unreviewed-button"].addEventListener("click", () => navigateStory(1, true));
elements["review-toggle-button"].addEventListener("click", () => {
  const story = currentStory();
  if (!story) return;
  beginStoryEdit();
  story.reviewed = !story.reviewed;
  renderStorySelectors();
  saveLocal();
});
elements["undo-button"].addEventListener("click", undoStoryEdit);
elements["redo-button"].addEventListener("click", redoStoryEdit);

elements["story-select"].addEventListener("change", () => {
  state.selectedHeadline = null;
  renderStorySelectors();
});
elements["story-search"].addEventListener("input", renderStorySelectors);
elements["story-filter"].addEventListener("change", renderStorySelectors);
elements["target-search"].addEventListener("input", renderStorySelectors);

elements["move-button"].addEventListener("click", () => {
  const source = currentStory();
  const target = state.stories.find((story) => story.story_id === elements["target-select"].value);
  if (!source || !target || !state.selectedHeadline) return;
  beginStoryEdit();
  source.reviewed = false;
  target.reviewed = false;
  source.headline_ids = source.headline_ids.filter((id) => id !== state.selectedHeadline);
  target.headline_ids.push(state.selectedHeadline);
  state.selectedHeadline = null;
  updateStories();
});

elements["split-button"].addEventListener("click", () => {
  const source = currentStory();
  if (!source || !state.selectedHeadline || source.headline_ids.length < 2) return;
  beginStoryEdit();
  source.reviewed = false;
  source.headline_ids = source.headline_ids.filter((id) => id !== state.selectedHeadline);
  state.stories.push({
    story_id: newStoryId(),
    headline_ids: [state.selectedHeadline],
    ambiguous: false,
    roundup: false,
    reviewed: false,
  });
  state.selectedHeadline = null;
  updateStories();
});

elements["merge-button"].addEventListener("click", () => {
  const source = currentStory();
  const target = state.stories.find((story) => story.story_id === elements["target-select"].value);
  if (!source || !target) return;
  beginStoryEdit();
  target.reviewed = false;
  target.headline_ids.push(...source.headline_ids);
  target.ambiguous = target.ambiguous || source.ambiguous;
  target.roundup = target.roundup || source.roundup;
  state.stories = state.stories.filter((story) => story !== source);
  state.selectedHeadline = null;
  updateStories();
});

elements["ambiguous-button"].addEventListener("click", () => {
  const story = currentStory();
  if (!story) return;
  beginStoryEdit();
  story.ambiguous = !story.ambiguous;
  story.reviewed = false;
  updateStories();
});

elements["roundup-button"].addEventListener("click", () => {
  const story = currentStory();
  if (!story) return;
  beginStoryEdit();
  story.roundup = !story.roundup;
  story.reviewed = false;
  updateStories();
});

elements["pair-mode-button"].addEventListener("click", () => setMode("pair"));
elements["story-mode-button"].addEventListener("click", () => setMode("story"));
elements["pair-file"].addEventListener("change", async (event) => {
  try {
    const file = event.target.files[0];
    state.relabels = parseJsonl(await fileText(file));
    state.pairExportName = file.name;
    state.pairIndex = 0;
    renderPair();
    saveLocal();
    setStatus(`Loaded ${state.relabels.length} agreement pairs.`);
  } catch (error) {
    setStatus(`Agreement file load failed: ${error.message}`);
  }
});
elements["pair-export"].addEventListener("click", () => {
  download(state.pairExportName, toJsonl(state.relabels));
  setStatus(`Exported ${state.relabels.length} agreement relabels.`);
});
elements["pair-previous"].addEventListener("click", () => {
  state.pairIndex = Math.max(0, state.pairIndex - 1);
  renderPair();
});
elements["pair-next"].addEventListener("click", () => {
  state.pairIndex = Math.min(state.relabels.length - 1, state.pairIndex + 1);
  renderPair();
});
elements["pair-same"].addEventListener("click", () => savePairLabel(1));
elements["pair-different"].addEventListener("click", () => savePairLabel(0));
elements["pair-ambiguous"].addEventListener("click", () => savePairLabel(null, true));

document.addEventListener("keydown", (event) => {
  if (event.altKey || event.target.matches("input:not([type=radio]), select, textarea")) {
    return;
  }
  const key = event.key.toLowerCase();
  if ((event.ctrlKey || event.metaKey) && currentMode() === "story") {
    if (key === "z" && event.shiftKey) {
      event.preventDefault();
      redoStoryEdit();
    } else if (key === "z") {
      event.preventDefault();
      undoStoryEdit();
    } else if (key === "y") {
      event.preventDefault();
      redoStoryEdit();
    }
    return;
  }
  if (event.ctrlKey || event.metaKey) return;
  if (currentMode() === "pair") {
    if (key === "1") savePairLabel(1);
    if (key === "2") savePairLabel(0);
    if (key === "a") savePairLabel(null, true);
    return;
  }
  if (key === "m") elements["move-button"].click();
  if (key === "s") elements["split-button"].click();
  if (key === "g") elements["merge-button"].click();
  if (key === "a") elements["ambiguous-button"].click();
  if (key === "r") elements["roundup-button"].click();
  if (key === "p") elements["previous-story-button"].click();
  if (key === "n") elements["next-story-button"].click();
  if (key === "u") elements["next-unreviewed-button"].click();
  if (key === "v") elements["review-toggle-button"].click();
});

renderPair();
