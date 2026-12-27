"use strict";

// --- Small helpers ---

const $ = (id) => document.getElementById(id);

/** h("p", {class: "a", onclick: f}, "text", child) builds an element. Text is never HTML. */
function h(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(props)) {
    if (value === undefined || value === null || value === false) continue;
    if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
    else if (key === "class") node.className = value;
    else if (key === "value") node.value = value;
    else if (key === "checked") node.checked = value;
    else node.setAttribute(key, value === true ? "" : value);
  }
  node.append(...children.flat().filter((c) => c !== null && c !== undefined && c !== false));
  return node;
}

class ApiError extends Error {
  constructor(message, data = {}) {
    super(message);
    this.data = data;
  }
}

async function api(action, data = {}) {
  let answer;
  try {
    answer = await fetch(`/api/${action}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(data),
    });
  } catch {
    throw new ApiError("Sproutreel is not running any more. Start it again and use the page that it opens.", {
      gone: true,
    });
  }
  if (answer.ok) {
    return answer.headers.get("Content-Type") === "image/jpeg" ? answer.blob() : answer.json();
  }
  const problem = await answer.json().catch(() => ({ error: answer.statusText }));
  throw new ApiError(problem.error, problem);
}

/** Runs only one call at a time. While one runs, only the latest further call is kept. */
function latest(work) {
  let running = false;
  let waiting = false;
  return async function run() {
    if (running) {
      waiting = true;
      return;
    }
    running = true;
    try {
      do {
        waiting = false;
        await work();
      } while (waiting);
    } finally {
      running = false;
    }
  };
}

function later(work, delay) {
  let timer;
  return () => {
    clearTimeout(timer);
    timer = setTimeout(work, delay);
  };
}

const plural = (n, word) => `${n.toLocaleString("en")} ${word}${n === 1 ? "" : "s"}`;
const baseName = (path) => path.split("/").filter(Boolean).pop() || path;
const join = (folder, name) => (folder.endsWith("/") ? folder + name : `${folder}/${name}`);
const round = (x, digits) => Number(x.toFixed(digits));

function duration(seconds) {
  if (seconds < 90) return `${Math.max(1, Math.round(seconds))} s`;
  if (seconds < 5400) return `${Math.round(seconds / 60)} min`;
  return `${round(seconds / 3600, 1)} h`;
}

function clock(seconds) {
  const tenths = Math.floor(seconds * 10 + 1e-6);
  const s = String(Math.floor(tenths / 10) % 60).padStart(2, "0");
  return `${Math.floor(tenths / 600)}:${s}.${tenths % 10}`;
}

// --- State ---

const app = {
  start: null,
  settings: null,
  source: { inputs: [], from: "", to: "" },
  output: "",
  photos: null,
  index: 0,
  tab: "picture",
  chosen: -1, // overlay element
  before: false,
  fullSize: false,
  frame: { width: 0, height: 0 },
  size: null, // width and height of the video, once the photos are measured
  sizeFor: "", // what app.size depends on
  job: null,
  jobsEnded: null,
  version: 0,
  shownFor: "", // the choice() that app.photos belongs to
  measured: [],
  declined: false, // the person stopped measuring, so do not start it again unasked
  openedBefore: null, // the source to go back to if the new one cannot be opened
};

let problemFrom = null;

/** Shows a problem until the same part of the page works again. */
function problem(from, message) {
  if (message) {
    problemFrom = from;
    $("problem").textContent = message;
    $("problem").hidden = false;
  } else if (problemFrom === from) {
    $("problem").hidden = true;
  }
}

const remember = later(() => {
  if (!app.source.inputs.length) return;
  api("remember", { ...app.source, output: app.output, settings: app.settings }).catch(() => {});
}, 600);

/** The settings that decide which photos are in the video, and when. */
function choice() {
  const { stabilize, brightness, gaps, gap, video } = app.settings;
  const uses = gap.map((g) => [g.after, g.use]);
  return JSON.stringify([stabilize.enabled, brightness.skip_dark, brightness.window, gaps, uses, video.speed, video.length, video.fps, video.extra_photos]);
}

/** Call after every change of a setting. */
function changed({ overlayOnly = false } = {}) {
  remember();
  if (!overlayOnly) {
    if (app.photos && app.shownFor !== choice()) loadPhotos();
    else refreshFrame();
    ensureMeasured();
  }
  refreshSize();
  refreshOverlay();
  showPosition();
}

// --- Preview ---

let frameUrl = null;

const refreshFrame = latest(async () => {
  if (!app.photos) return;
  const { index, version, settings } = app;
  const stage = $("stage").getBoundingClientRect();
  const needed = Math.max(stage.width, stage.height) * devicePixelRatio;
  const side = app.fullSize
    ? settings.video.max_side
    : [960, 1440, 1920, 2560].find((s) => s >= needed) || 2560;
  const slow = setTimeout(() => $("canvas").classList.add("waiting"), 250);
  try {
    const blob = await api("frame", { index, version, settings, side, plain: app.before });
    const url = URL.createObjectURL(blob);
    const picture = $("frame");
    const old = frameUrl;
    frameUrl = url;
    picture.src = url;
    await picture.decode();
    if (old) URL.revokeObjectURL(old);
    app.frame = { width: picture.naturalWidth, height: picture.naturalHeight };
    layout();
    refreshOverlay();
    problem("frame", null);
  } catch (e) {
    if (!e.data?.outdated) problem("frame", e.message);
  } finally {
    clearTimeout(slow);
    $("canvas").classList.remove("waiting");
  }
});

/** Asks how large the video will be, which depends on the photos and the crop. */
const refreshSize = latest(async () => {
  if (!app.photos) return;
  const { version, measured } = app.photos;
  const { stabilize, video } = app.settings;
  const wanted = JSON.stringify([version, measured, choice(), stabilize.min_keep, video.max_side]);
  if (app.sizeFor === wanted) return;
  try {
    app.size = await api("size", { settings: app.settings });
    app.sizeFor = wanted;
    if ($("size")) $("size").textContent = sizeText();
    problem("size", null);
  } catch (e) {
    problem("size", e.message);
  }
});

/** Fits the frame into the stage, or shows it pixel by pixel. */
function layout() {
  const { width, height } = app.frame;
  if (!width) return;
  const view = $("view");
  const canvas = $("canvas");
  const middle = {
    x: canvas.offsetWidth ? (view.scrollLeft + view.clientWidth / 2) / canvas.offsetWidth : 0.5,
    y: canvas.offsetHeight ? (view.scrollTop + view.clientHeight / 2) / canvas.offsetHeight : 0.5,
  };
  const wasFull = canvas.classList.toggle("full", app.fullSize) && view.scrollWidth > view.clientWidth;
  let scale = 1 / devicePixelRatio;
  if (!app.fullSize) {
    scale = Math.min((view.offsetWidth - 24) / width, (view.offsetHeight - 24) / height);
  }
  canvas.style.width = `${width * scale}px`;
  canvas.style.height = `${height * scale}px`;
  if (app.fullSize) {
    // Start in the middle, and later keep looking at the same spot.
    const { x, y } = wasFull ? middle : { x: 0.5, y: 0.5 };
    view.scrollLeft = x * canvas.offsetWidth - view.clientWidth / 2;
    view.scrollTop = y * canvas.offsetHeight - view.clientHeight / 2;
  }
}

let elements = []; // boxes of the overlay elements, as fractions of the frame
let dragging = false;

const refreshOverlay = latest(async () => {
  const { index, version, settings } = app;
  if (!app.photos || !app.frame.width) return;
  if (!settings.overlay.length) {
    elements = [];
    drawOverlay();
    problem("overlay", null);
    return;
  }
  try {
    elements = await api("overlay", { index, version, settings, ...app.frame });
    if (!dragging) drawOverlay();
    problem("overlay", null);
  } catch (e) {
    if (!e.data?.outdated) problem("overlay", e.message);
  }
});

function drawOverlay() {
  const layer = $("layer");
  const focused = layer.contains(document.activeElement);
  layer.replaceChildren();
  elements.forEach((box, i) => {
    const widget = app.settings.overlay[i];
    if (!box || !widget) return;
    const node = h(
      "button",
      {
        type: "button",
        class: `element${i === app.chosen ? " chosen" : ""}`,
        "aria-label": `Overlay element: ${widgetName(widget)}. Drag or use the arrow keys to move it.`,
        onpointerdown: (e) => startDrag(e, i),
        onkeydown: (e) => nudge(e, i),
        onclick: () => choose(i),
      },
      h("img", { src: box.png, alt: "" }),
    );
    node.style.left = `${box.x * 100}%`;
    node.style.top = `${box.y * 100}%`;
    node.style.width = `${box.w * 100}%`;
    node.style.height = `${box.h * 100}%`;
    node.firstChild.style.opacity = widget.opacity;
    layer.append(node);
    if (focused && i === app.chosen) node.focus({ preventScroll: true });
  });
}

function choose(i) {
  if (app.chosen === i && app.tab === "overlay") return;
  app.chosen = i;
  showTab("overlay");
  [...$("layer").children].forEach((node) => node.classList.remove("chosen"));
  drawOverlay();
}

const within = (x) => Math.min(1, Math.max(0, round(x, 4)));

function startDrag(event, i) {
  if (event.button !== 0) return;
  event.preventDefault();
  const node = event.currentTarget;
  const widget = app.settings.overlay[i];
  const frame = $("canvas").getBoundingClientRect();
  const from = { x: event.clientX, y: event.clientY, wx: widget.x, wy: widget.y };
  const box = { ...elements[i] };
  node.setPointerCapture(event.pointerId);
  node.focus({ preventScroll: true });
  dragging = true;

  const move = (e) => {
    widget.x = within(from.wx + (e.clientX - from.x) / frame.width);
    widget.y = within(from.wy + (e.clientY - from.y) / frame.height);
    node.style.left = `${(box.x + widget.x - from.wx) * 100}%`;
    node.style.top = `${(box.y + widget.y - from.wy) * 100}%`;
  };
  const end = () => {
    node.removeEventListener("pointermove", move);
    dragging = false;
    app.chosen = i;
    showTab("overlay");
    changed({ overlayOnly: true });
  };
  node.addEventListener("pointermove", move);
  node.addEventListener("lostpointercapture", end, { once: true });
}

function nudge(event, i) {
  const step = event.shiftKey ? 0.02 : 0.002;
  const by = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[event.key];
  if (event.key === "Delete" || event.key === "Backspace") {
    event.preventDefault();
    removeWidget(i);
  }
  if (!by) return;
  event.preventDefault();
  event.stopPropagation();
  const widget = app.settings.overlay[i];
  widget.x = within(widget.x + by[0] * step);
  widget.y = within(widget.y + by[1] * step);
  choose(i);
  showPanel();
  changed({ overlayOnly: true });
}

/** Another anchor, with the element staying where it is. */
function setAnchor(i, anchor) {
  const widget = app.settings.overlay[i];
  const box = elements[i];
  widget.anchor = anchor;
  if (!box) return;
  const across = anchor === "center" ? 0.5 : anchor.endsWith("right") ? 1 : 0;
  const down = anchor === "center" ? 0.5 : anchor.startsWith("bottom") ? 1 : 0;
  widget.x = within(box.x + box.w * across);
  widget.y = within(box.y + box.h * down);
}

// --- Timeline ---

function go(index) {
  if (!app.photos) return;
  const last = app.photos.names.length - 1;
  index = Math.min(last, Math.max(0, index));
  if (index === app.index) return;
  app.index = index;
  closePlayer();
  showPosition();
  refreshFrame();
}

/** When a photo is seen in the video, in seconds. */
const timeOf = (i) => app.photos.starts[i] / app.photos.fps;

function showPosition() {
  const p = app.photos;
  if (!p) return;
  const i = app.index;
  $("position").value = i;
  if (document.activeElement !== $("at")) $("at").value = clock(timeOf(i));
  const parts = [`Photo ${(i + 1).toLocaleString("en")} of ${p.names.length.toLocaleString("en")}`];
  parts.push(p.times[i].slice(0, 16).replace("T", " "));
  if (p.temp[i] !== null) parts.push(`${p.temp[i].toFixed(1)} °C`);
  if (p.rh[i] !== null) parts.push(`${p.rh[i].toFixed(0)} %`);
  if (p.unaligned.includes(i)) parts.push("could not be aligned");
  const gap = p.gaps.find((g) => g.after === i || g.after === i - 1);
  if (gap) parts.push(`gap of ${duration(gap.seconds)} ${gap.after === i ? "after" : "before"} this`);
  $("readout").textContent = parts.join("  ·  ");
  $("readout").title = p.names[i];
}

function showMarks() {
  const p = app.photos;
  const last = Math.max(1, p.names.length - 1);
  const mark = (at, kind) => {
    const node = h("i", { class: kind });
    node.style.left = `${(at / last) * 100}%`;
    return node;
  };
  $("marks").replaceChildren(
    ...p.unaligned.map((i) => mark(i, "unaligned")),
    ...p.gaps.map((g) => mark(g.after + 0.5, "gap")),
  );
}

/** Reads 31, 0:31 or 1:06.5 as seconds. */
function seconds(text) {
  const m = /^\s*(?:(\d+):)?(\d+(?:[.,]\d+)?)\s*$/.exec(text);
  return m ? Number(m[1] || 0) * 60 + Number(m[2].replace(",", ".")) : null;
}

// --- Photos ---

async function openPhotos(source) {
  await api("open", { ...source, settings: app.settings });
  app.openedBefore = app.photos && app.source;
  app.declined = false;
  app.source = source;
  app.photos = null;
  app.size = null;
  app.sizeFor = "";
  app.index = 0;
  $("source").textContent = "Opening…";
  $("empty").hidden = true;
  remember();
  poll();
}

const loadPhotos = latest(async () => {
  let photos;
  const wanted = choice();
  try {
    photos = await api("photos", { settings: app.settings });
  } catch (e) {
    problem("photos", e.message);
    return;
  }
  // Damaged and dark photos drop out when they have been measured, so find the same photo again.
  const current = app.photos?.names[app.index];
  app.photos = photos;
  app.version = photos.version;
  app.shownFor = wanted;
  const same = photos.names.indexOf(current);
  app.index = same >= 0 ? same : Math.min(app.index, photos.names.length - 1);
  $("position").max = photos.names.length - 1;
  const { inputs } = photos;
  const name = inputs.length > 1 && inputs.every(isChunk)
    ? plural(inputs.length, "chunk")
    : baseName(inputs[0]) + (inputs.length > 1 ? " and more" : "");
  $("source").textContent = `${name}: ${plural(photos.names.length, "photo")}`;
  $("source").title = photos.inputs.join("\n");
  const count =
    photos.notes.length + (photos.gaps.length > 0) + (photos.unaligned.length > 0) + (photos.moved.length > 0);
  $("notes").hidden = !count;
  $("notes").textContent = plural(count, "note");
  $("empty").hidden = true;
  $("view").hidden = $("timeline").hidden = false;
  showJob();
  problem("photos", null);
  showMarks();
  showPosition();
  refreshPanel();
  refreshFrame();
  refreshSize();
});

/** Turning stabilizing on or off needs its own measurement. */
function ensureMeasured() {
  const { settings, measured, job, photos } = app;
  if (!photos || job || app.declined || measured.includes(settings.stabilize.enabled)) return;
  app.job = { kind: "measure" };
  api("measure", { settings }).then(poll, (e) => {
    app.job = null;
    problem("job", e.message);
  });
}

// --- Jobs ---

let polling;

async function poll() {
  clearTimeout(polling);
  let state;
  try {
    state = await api("state");
  } catch (e) {
    problem("job", e.message);
    if (!e.data?.gone) polling = setTimeout(poll, 2000);
    return;
  }
  app.job = state.job;
  app.measured = state.measured;
  showJob();
  const ended = app.jobsEnded !== null && state.jobsEnded > app.jobsEnded ? state.last : null;
  app.jobsEnded = state.jobsEnded;
  if (state.open && state.version !== app.photos?.version) {
    await loadPhotos();
  } else if (state.open && app.photos && !app.photos.measured && !state.job) {
    await loadPhotos();
  }
  if (ended) jobEnded(ended);
  if (state.job) polling = setTimeout(poll, 400);
}

function showJob() {
  const job = app.job;
  $("job").hidden = !job;
  $("make").disabled = $("clip").disabled = !app.photos || Boolean(job);
  document.title = "Sproutreel";
  if (!job) return;
  const share = job.total ? job.done / job.total : 0;
  $("job-bar").style.width = `${share * 100}%`;
  let text = job.stopping ? "Stopping…" : job.step;
  if (!job.stopping && job.total) {
    text += `: ${job.done.toLocaleString("en")} of ${job.total.toLocaleString("en")}`;
    if (job.secondsLeft) text += `, about ${duration(job.secondsLeft)} left`;
    if (job.kind === "render") document.title = `${Math.floor(share * 100)}% · Sproutreel`;
  }
  if (["open", "measure"].includes(job.kind) && app.photos) {
    text += ". Until this is done, the preview shows the photos as they are.";
  }
  $("job-text").textContent = text;
  $("job-stop").disabled = Boolean(job.stopping);
}

function jobEnded({ kind, ok, stopped, error, result }) {
  if (!ok && !stopped) problem("job", error);
  if (ok) problem("job", null);
  if (stopped && ["open", "measure"].includes(kind)) {
    app.declined = true;
    showPanel();
  }
  if (kind === "open" && !ok && app.openedBefore && !app.photos?.inputs.every((p) => app.source.inputs.includes(p))) {
    app.source = app.openedBefore;
    remember();
  }
  if (!app.photos) {
    $("source").textContent = "Open photos…";
    $("empty").hidden = false;
  }
  if (ok && kind === "clip") play("clip");
  if (ok && kind === "render") finished(result);
  if (ok) ensureMeasured();
}

function play(which) {
  $("view").hidden = true;
  $("player").hidden = false;
  const video = $("video");
  video.src = `/api/video?which=${which}&t=${Date.now()}`;
  video.play().catch(() => {});
}

function closePlayer() {
  if ($("player").hidden) return;
  $("video").pause();
  $("video").removeAttribute("src");
  $("video").load();
  $("player").hidden = true;
  $("view").hidden = false;
  layout();
}

// --- Controls ---

const USES = {
  stitch: "Go on with the next photo",
  closeup: "Cut to a close-up",
  fade: "Fade through black",
  dissolve: "Dissolve",
  split: "End this video, start another",
};

// Words for the settings. A setting that is missing here still gets a control.
const WORDS = {
  stabilize: { title: "Remove camera shake", about: "Lines the photos up with each other, and crops a little so that the edges stay hidden." },
  "stabilize.min_keep": { 
    percent: true,
    label: "Keep at least",
    hint: "Of the photo's width. Photos that moved further get their edges filled.",
    step: 0.01,
  },
  brightness: { title: "Remove flicker", about: "Matches the brightness of neighbouring photos." },
  "brightness.window": {
    label: "Neighbouring photos",
    hint: "More photos make the light steadier, but also hide slow changes.",
    soft: [3, 99],
  },
  "brightness.skip_dark": {
    label: "Leave out photos that are almost black",
    hint: "Such as when the light failed. This also works with flicker removal off.",
  },
  noise: {
    title: "Reduce grain",
    about: "Averages neighbouring photos wherever nothing moves.",
  },
  "noise.photos": { label: "Photos averaged", hint: "More photos remove more grain, but take longer." },
  shadows: {
    title: "Blacken a dark background",
    about: "Turns a dark background, such as black cloth, fully black. The subject keeps its own shadows. Light backgrounds are left as they are.",
  },
  "shadows.strength": { percent: true, label: "Strength", step: 0.01 },
  "shadows.contrast": {
    label: "Keep what is brighter by",
    hint: "How much brighter than the bare background something must be to stay, in tones from 0 to 255. Raise it to remove more, lower it to protect dim details.",
  },
  "shadows.reflections": {
    label: "Darken wide reflections up to",
    hint: "Soft light spots on the background, up to this many tones brighter than it. 0 leaves them as they are.",
  },
  gaps: { title: "Missing photos", about: "What the video shows where photos are missing. Every real photo stays in." },
  "gaps.fill_up_to": {
    label: "Rebuild missing pictures, up to this many in a row",
    hint: "Made from the photos on both sides. 0 is off. Up to 5 is hard to notice; from about 10, moving parts can look doubled.",
    soft: [0, 15],
  },
  "gaps.long": { label: "At long gaps", options: USES },
  "gaps.long_from": { label: "A gap is long from this many missing photos", plain: true },
  "gaps.show_time": { label: "Say how much time is missing", hint: "In close-ups and fades." },
  "gap.x": { percent: true, label: "Middle, across", step: 0.01 },
  "gap.y": { percent: true, label: "Middle, down", step: 0.01 },
  "gap.zoom": { label: "Enlarged", step: 0.1 },
  video: { title: "Video" },
  "video.fps": {
    label: "Frames per second, at most",
    hint: "Changes how smooth the video is, not how fast. Above 30 makes a difference only at speeds above 1x, because a video gets no more frames than it has photos.",
    soft: [1, 60],
    step: 1,
  },
  "video.extra_photos": {
    label: "With more photos than frames",
    options: { blend: "Blend neighbouring photos", skip: "Skip some photos" },
    hint: "Blending keeps every photo and looks smoother, but what moves fast gets softer. Skipping keeps each picture sharp, but movement is choppier.",
  },
  "video.max_side": {
    label: "Longest side in pixels",
    soft: [640, 3840],
    step: 10,
  },
  "video.crf": {
    label: "Compression",
    hint: "Lower looks better and makes larger files. 18 looks like the original.",
  },
  "video.preset": { label: "Encoding speed", hint: "Slower makes smaller files that look the same." },
  "widget.size": { percent: true, label: "Text height", step: 0.001, soft: [0.01, 0.15] },
  "widget.color": { label: "Text color", color: true },
  "widget.label_size": { percent: true, label: "Text height", step: 0.001, soft: [0.01, 0.15] },
  "widget.label_color": { label: "Text color", color: true },
  "widget.tick_size": { percent: true, label: "Text height", step: 0.001, soft: [0.005, 0.15] },
  "widget.tick_color": { label: "Color", color: true },
  "widget.needle_color": { label: "Needle color", color: true },
  "widget.backdrop": { percent: true, label: "Box behind it", step: 0.01, hint: "Makes the element easier to read on a busy or bright picture. 0 shows no box." },
  "widget.backdrop_color": { label: "Box color", color: true },
  "widget.pointer": {
    label: "Shows the value with",
    options: { fill: "Filled bar", needle: "Needle" },
    hint: "With a needle, the bar always shows all its color zones.",
  },
  "widget.numbers": { label: "Show the value as a number" },
  "widget.ticks": { label: "Show a scale with ticks" },
  // The settings of the humidity in a combined gauge have the same names, after "rh_".
  ...Object.fromEntries(["widget.", "widget.rh_"].flatMap((start) => Object.entries({
    zones: {
      label: "Color zones",
      options: { off: "Off", two: "Good, too high", "two-low": "Too low, good", three: "Too low, good, too high" },
      hint: "A filled bar, or a reading in a text, takes the color of the zone that its value is in.",
    },
    low: { label: "Too low below", plain: true },
    high: { label: "Too high above", plain: true },
    bar_color: { label: "Bar color", color: true },
    low_color: { label: "Too low", color: true },
    good_color: { label: "Good", color: true },
    high_color: { label: "Too high", color: true },
  }).map(([name, words]) => [start + name, words]))),
  "widget.opacity": { percent: true, label: "Opacity", step: 0.01 },
  "widget.text": { label: "Text" },
  "widget.value": { label: "Shows", options: { temp: "Temperature", rh: "Humidity" } },
  "widget.style": { label: "Shape", options: { linear: "Bar", circular: "Dial" } },
  "widget.min": { label: "Empty at", plain: true },
  "widget.max": { label: "Full at", plain: true },
  "widget.width": { percent: true, label: "Width", step: 0.005, soft: [0.01, 0.6] },
  "widget.height": { percent: true, label: "Height", step: 0.001, soft: [0.005, 0.1] },
  "widget.label": { label: "Text" },
  "widget.x": { percent: true, label: "Across", plain: true, step: 0.001 },
  "widget.y": { percent: true, label: "Down", plain: true, step: 0.001 },
  "widget.anchor": {
    label: "Fixed corner",
    hint: "This corner stays in place when the text gets longer or shorter.",
    options: {
      "top-left": "Top left", "top-right": "Top right",
      "bottom-left": "Bottom left", "bottom-right": "Bottom right", center: "Center",
    },
  },
};

let tipCount = 0;
let tipTimer;

/** An info icon whose text shows on hover, focus or tap. `around` also shows it on hover. */
function tip(text, around, about) {
  const id = `tip-${++tipCount}`;
  const icon = h(
    "button",
    {
      type: "button", class: "tip", "aria-label": `About: ${about}`, "aria-describedby": id,
      onfocus: () => icon.matches(":focus-visible") && showTip(icon, text),
      onblur: hideTip,
      onclick: () => showTip(icon, text),
    },
    $("info").content.cloneNode(true),
    h("span", { id, hidden: true }, text),
  );
  for (const area of [around, icon]) {
    area.addEventListener("pointerenter", (e) => {
      if (e.pointerType === "touch") return;
      clearTimeout(tipTimer);
      tipTimer = setTimeout(() => icon.isConnected && showTip(icon, text), area === icon ? 80 : 450);
    });
    area.addEventListener("pointerleave", (e) => {
      if (e.pointerType !== "touch" && !icon.contains(e.relatedTarget)) hideTip();
    });
  }
  return { icon, id };
}

function showTip(icon, text) {
  clearTimeout(tipTimer);
  const bubble = $("tip");
  bubble.textContent = text;
  bubble.hidden = false;
  const at = icon.getBoundingClientRect();
  const { width, height } = bubble.getBoundingClientRect();
  const left = Math.min(at.left + at.width / 2 - width / 2, innerWidth - width - 8);
  const above = at.bottom + 8 + height > innerHeight;
  bubble.style.left = `${Math.max(8, left)}px`;
  bubble.style.top = `${above ? at.top - height - 8 : at.bottom + 8}px`;
}

function hideTip() {
  clearTimeout(tipTimer);
  $("tip").hidden = true;
}

const readable = (name) => name[0].toUpperCase() + name.slice(1).replaceAll("_", " ");
let fieldCount = 0;

/** One control for one setting. `change` gets the new value, which is always valid. */
function field(spec, path, value, change) {
  const words = WORDS[path] || {};
  const id = `field-${++fieldCount}`;
  const name = words.label || readable(spec.name);
  const label = h("label", { for: id }, name);
  const about = words.hint ? tip(words.hint, label, name) : null;
  const described = about?.id;
  const head = h("div", { class: "name" }, label, about?.icon);

  if (spec.type === "bool") {
    const box = h("input", { type: "checkbox", id, checked: value, "aria-describedby": described, onchange: () => change(box.checked) });
    label.prepend(box);
    return h("div", { class: "field check" }, head);
  }
  if (spec.choice) {
    const select = h(
      "select",
      { id, "aria-describedby": described, onchange: () => change(select.value) },
      spec.choice.map((c) => h("option", { value: c }, words.options?.[c] || c)),
    );
    select.value = value;
    return h("div", { class: "field" }, head, select);
  }
  if (spec.type === "str") {
    if (words.color) {
      const picker = h("input", {
        type: "color", id, value: /^#[0-9a-f]{6}$/i.test(value) ? value : "#ffffff",
        oninput: () => change(picker.value),
      });
      return h("div", { class: "field" }, head, picker);
    }
    const text = h("input", {
      type: "text", id, value, spellcheck: "false", autocomplete: "off",
      "aria-describedby": described, oninput: () => change(text.value),
    });
    return h("div", { class: "field" }, head, text);
  }

  const whole = spec.type === "int";
  // Fractions are shown as percentages.
  const times = words.percent ? 100 : 1;
  const show = (x) => round(x * times, 4);
  if (words.percent) label.append(" (%)");
  const [low, high] = spec.range || [-Infinity, Infinity];
  const read = (text) => {
    if (text.trim() === "") return null;
    const x = whole ? Math.round(Number(text)) : round(Number(text) / times, 6);
    return Number.isFinite(x) && x >= low && x <= high ? x : null;
  };
  let current = value;
  const number = h("input", {
    type: "number", id, value: show(value), step: "any", "aria-describedby": described,
    min: Number.isFinite(low) ? show(low) : null,
    max: Number.isFinite(high) ? show(high) : null,
    oninput: () => {
      const x = read(number.value);
      if (x === null) return;
      current = x;
      if (slider) slider.value = show(x);
      change(x);
    },
    onchange: () => {
      number.value = show(current); // drops what is not allowed
    },
  });
  let slider = null;
  if (spec.range && !words.plain) {
    const [from, to] = words.soft || spec.range;
    slider = h("input", {
      type: "range", min: show(from), max: show(to), "aria-label": `${label.textContent} (slider)`,
      step: show(words.step || (whole ? 1 : 0.1)),
      oninput: () => {
        current = round(Number(slider.value) / times, 6);
        number.value = show(current);
        change(current);
      },
    });
    slider.value = show(value); // after min, max and step, which would change it
  }
  return h(
    "div",
    { class: "field" },
    head,
    slider ? h("div", { class: "pair" }, slider, number) : number,
  );
}

function section(name) {
  const specs = app.start.schema.sections[name];
  const values = app.settings[name];
  const words = WORDS[name] || {};
  const change = (key) => (value) => {
    values[key] = value;
    changed();
  };
  const title = words.title || readable(name);
  const group = h("section", { class: "group" });
  let heading = title;
  if (specs.some((s) => s.name === "enabled")) {
    const box = h("input", {
      type: "checkbox",
      checked: values.enabled,
      onchange: () => {
        values.enabled = box.checked;
        group.classList.toggle("off", !box.checked);
        changed();
      },
    });
    heading = h("label", {}, box, title);
    group.classList.toggle("off", !values.enabled);
  }
  const reset = h(
    "button",
    {
      type: "button",
      class: "link",
      "aria-label": `Reset: ${title}`,
      onclick: () => {
        app.settings[name] = structuredClone(app.start.defaults[name]);
        showPanel();
        changed();
      },
    },
    "Reset",
  );
  const caption = h("h3", {}, heading);
  const about = words.about ? tip(words.about, caption, title) : null;
  group.append(h("div", { class: "head" }, caption, about?.icon, h("span", { class: "space" }), reset));
  if (name === "shadows" && app.photos?.cloth === false) {
    group.append(h("p", { class: "about" }, "No dark background was found in these photos, so this changes nothing."));
  }
  if (name === "video") group.append(...speedFields(specs), ...resolutionFields(specs));
  for (const spec of specs) {
    if (!["enabled", "speed", "length", "max_side"].includes(spec.name)) {
      group.append(field(spec, `${name}.${spec.name}`, values[spec.name], change(spec.name)));
    }
  }
  return group;
}

const SPEEDS = [0.5, 1, 2, 3, 4, 5, 10];

/** The speed, from a list or typed, or the length of the video instead. */
function speedFields(specs) {
  const { video } = app.settings;
  const [speed, length] = ["speed", "length"].map((name) => specs.find((s) => s.name === name));
  const label = h("label", { for: "speed" }, "Speed");
  const about = tip("At 1x, 30 photos go by in a second. Or choose how long the whole video should be.", label, "Speed");
  const own = h("div", {});
  const select = h(
    "select",
    { id: "speed", "aria-describedby": about.id },
    SPEEDS.map((x) => h("option", { value: x }, `${x}x`)),
    h("option", { value: "other" }, "Another speed"),
    h("option", { value: "length" }, "Set the length of the video"),
  );
  const showOwn = () => {
    const typed = (spec, words, low) => {
      const id = `${select.id}-${spec.name}`;
      const input = h("input", {
        type: "number", id, value: round(video[spec.name], 3), step: "any", min: low, max: spec.range[1],
        oninput: () => {
          const x = Number(input.value);
          if (input.value.trim() === "" || !(x >= low && x <= spec.range[1])) return;
          video[spec.name] = x;
          changed();
        },
        onchange: () => {
          input.value = round(video[spec.name], 3); // drops what is not allowed
        },
      });
      return h("div", { class: "field" }, h("div", { class: "name" }, h("label", { for: id }, words)), input);
    };
    own.replaceChildren(
      ...(select.value === "other" ? [typed(speed, "Times as fast as 1x", speed.range[0])] : []),
      ...(select.value === "length" ? [typed(length, "Length in seconds", 0.1)] : []),
    );
  };
  select.value = video.length ? "length" : SPEEDS.includes(video.speed) ? video.speed : "other";
  select.onchange = () => {
    const p = app.photos;
    if (select.value === "length") video.length = p ? Math.max(1, Math.round(p.frames / p.fps)) : 60;
    else video.length = 0;
    if (Number(select.value)) video.speed = Number(select.value);
    showOwn();
    changed();
  };
  showOwn();
  return [
    h("div", { class: "field" }, h("div", { class: "name" }, label, about.icon), select),
    own,
    h("p", { class: "about", id: "pace", role: "status" }, paceText()),
  ];
}

const RESOLUTIONS = { 3840: "4K", 2560: "2K / 1440p", 1920: "Full HD / 1080p", 1280: "HD / 720p" };

/** The longest side of the video, from a list of usual sizes or typed. */
function resolutionFields(specs) {
  const { video } = app.settings;
  const spec = specs.find((s) => s.name === "max_side");
  const label = h("label", { for: "resolution" }, "Resolution");
  const about = tip("The number is the longest side of the video. The other side follows from the shape of the photos, so nothing is stretched or cut off. Photos are never enlarged.", label, "Resolution");
  const own = h("div", {});
  const select = h(
    "select",
    { id: "resolution", "aria-describedby": about.id },
    Object.entries(RESOLUTIONS).reverse().map(([side, name]) => h("option", { value: side }, `${name} (${side} pixels)`)),
    h("option", { value: "other" }, "Another size"),
  );
  const showOwn = () => {
    const change = (side) => {
      video.max_side = side;
      changed();
    };
    own.replaceChildren(...(select.value === "other" ? [field(spec, "video.max_side", video.max_side, change)] : []));
  };
  select.value = video.max_side in RESOLUTIONS ? video.max_side : "other";
  select.onchange = () => {
    if (Number(select.value)) video.max_side = Number(select.value);
    showOwn();
    changed();
  };
  showOwn();
  return [
    h("div", { class: "field" }, h("div", { class: "name" }, label, about.icon), select),
    own,
    h("p", { class: "about", id: "size", role: "status" }, sizeText()),
  ];
}

/** The size that the video gets. */
function sizeText() {
  if (!app.size) return "";
  const [width, height] = app.size;
  // The sides are rounded down to even numbers.
  const all = Math.max(width, height) < app.settings.video.max_side - 1;
  return `The video will be ${width} × ${height} pixels${all ? ", the full size of the photos after any cropping" : ""}.`;
}

/** How long the video gets, and what happens to the photos. */
function paceText() {
  const p = app.photos;
  if (!p) return "";
  const each = p.photosPerFrame;
  const how = each <= 1
    ? "Every photo is one frame."
    : app.settings.video.extra_photos === "blend"
      ? `About ${round(each, 1)} photos are blended into each frame.`
      : `About 1 in ${round(each, 1)} photos is shown.`;
  return `${plural(p.names.length, "photo")} in ${clock(p.frames / p.fps)}, at ${round(p.fps, 2)} frames per second. ${how}`;
}

function widgetName(widget) {
  if (widget.type === "gauge") {
    return `${widget.style === "circular" ? "Dial" : "Bar"}: ${widget.value === "rh" ? "humidity" : "temperature"}`;
  }
  if (widget.type === "climate") {
    return `${widget.style === "circular" ? "Double dial" : "Double bar"}: temperature and humidity`;
  }
  if (widget.type === "day") return `Day: ${widget.text || "Day {day}"}`;
  return `Text: ${widget.text || "(empty)"}`;
}

// What a gauge starts with, by what it shows.
const READINGS = {
  temp: { label: "Temperature", text: "{temp:.1f} °C", min: 10, max: 35, low: 18, high: 28, low_color: "#4AA3FF", high_color: "#F0564A" },
  rh: { label: "Humidity", text: "{rh:.0f} %", min: 0, max: 100, low: 40, high: 70, low_color: "#F0564A", high_color: "#4AA3FF" },
};

const NEW = {
  Text: { type: "text", text: "{date} {time}", x: 0.03, y: 0.03, size: 0.035 },
  "Day counter": { type: "day", x: 0.97, y: 0.03, anchor: "top-right", size: 0.05 },
  Temperature: {
    type: "gauge", value: "temp", ...READINGS.temp,
    x: 0.03, y: 0.97, anchor: "bottom-left", height: 0.015, size: 0.025,
  },
  Humidity: {
    type: "gauge", value: "rh", style: "circular", ...READINGS.rh,
    x: 0.97, y: 0.97, anchor: "bottom-right", width: 0.08, size: 0.025,
  },
  "Temperature and humidity": {
    type: "climate", style: "circular", min: 10, max: 35,
    x: 0.97, y: 0.97, anchor: "bottom-right", width: 0.14, height: 0.015, size: 0.024,
  },
};

/** Another reading for a gauge. What the person has not changed follows along. */
function setReading(widget, value) {
  const before = READINGS[widget.value];
  for (const [key, usual] of Object.entries(READINGS[value])) {
    if (widget[key] === before[key]) widget[key] = usual;
  }
  if (widget.max <= widget.min) Object.assign(widget, { min: READINGS[value].min, max: READINGS[value].max });
  widget.value = value;
}

function addWidget(kind) {
  const widget = Object.fromEntries(app.start.schema.widget.map((s) => [s.name, s.default]));
  Object.assign(widget, NEW[kind]);
  const taken = (w) => app.settings.overlay.some((o) => o.x === w.x && o.y === w.y);
  while (taken(widget)) widget.y = within(widget.y + (widget.y > 0.5 ? -0.12 : 0.08));
  app.chosen = app.settings.overlay.push(widget) - 1;
  showPanel();
  changed({ overlayOnly: true });
}

function removeWidget(i) {
  replaceSettings({ ...app.settings, overlay: app.settings.overlay.toSpliced(i, 1) }, "Element removed.");
}

/** Other settings, with a way back. */
function replaceSettings(settings, message) {
  const before = app.settings;
  const use = (next) => {
    const zone = app.settings.timezone;
    app.settings = next;
    app.chosen = -1;
    showPanel();
    changed();
    if (app.photos && zone !== next.timezone) openPhotos(app.source).catch((e) => problem("job", e.message));
  };
  use(settings);
  notice(message, () => use(before));
}

let noticeTimer;

function notice(message, undo) {
  clearTimeout(noticeTimer);
  const box = $("notice");
  const hide = () => (box.hidden = true);
  box.replaceChildren(
    h("span", {}, message),
    h("button", { type: "button", class: "link", onclick: () => { hide(); undo(); } }, "Undo"),
  );
  box.hidden = false;
  noticeTimer = setTimeout(hide, 12000);
}

/** Settings of a gauge's parts that follow its text while they are 0 or empty. */
const FOLLOWERS = {
  size: { label_size: 1, tick_size: 0.7 },
  color: { label_color: 1, tick_color: 1, needle_color: 1, bar_color: 1, rh_bar_color: 1 },
};

function shownValue(widget, name) {
  for (const [leader, followers] of Object.entries(FOLLOWERS)) {
    if (!widget[name] && followers[name]) {
      return leader === "size" ? round(widget.size * followers[name], 6) : widget[leader];
    }
  }
  return widget[name];
}

function widgetFields(i) {
  const widget = app.settings.overlay[i];
  const gauge = widget.type === "gauge";
  const climate = widget.type === "climate";
  const specs = Object.fromEntries(app.start.schema.widget.map((s) => [s.name, s]));
  const make = (name, after) =>
    field(specs[name], `widget.${name}`, shownValue(widget, name), (value) => {
      // In the page every part has its own value, so the others stay as they are.
      if (gauge || climate) {
        for (const other of Object.keys(FOLLOWERS[name] || {})) widget[other] = shownValue(widget, other);
      }
      if (name === "anchor") setAnchor(i, value);
      else if (name === "value") setReading(widget, value);
      else widget[name] = value;
      changed({ overlayOnly: true });
      after?.();
    });
  const text = make("text");
  const input = text.querySelector("input");
  if (widget.type === "day" && !widget.text) input.placeholder = "Day {day}";
  const token = (code, label) =>
    h(
      "button",
      {
        type: "button",
        title: code,
        onclick: () => {
          input.setRangeText(code, input.selectionStart, input.selectionEnd, "end");
          input.dispatchEvent(new Event("input"));
          input.focus();
        },
      },
      label,
    );
  text.append(
    h(
      "div", { class: "tokens", role: "group", "aria-label": "Insert a value" },
      token("{date}", "Date"), token("{time}", "Time"), token("{day}", "Day"),
      token("{temp:.1f} °C", "Temperature"), token("{rh:.0f} %", "Humidity"), token("{name}", "File name"),
    ),
  );
  const half = (...names) => h("div", { class: "half" }, names.map((name) => make(name)));
  const parts = [];
  if (gauge) parts.push(h("div", { class: "half" }, make("value", showPanel), make("style", showPanel)));
  if (climate) {
    parts.push(make("style", showPanel));
    const has = (values) => values?.some((v) => v !== null);
    const { temp, rh } = app.photos || {};
    if (app.photos && !(has(temp) && has(rh))) {
      const only = has(temp) ? "Only the temperature is" : has(rh) ? "Only the humidity is" : "Neither reading is";
      parts.push(h("p", { class: "about" }, `${only} known for these photos, so ${has(temp) || has(rh) ? "the other is left out" : "nothing is drawn"}.`));
    }
  }
  /** Zones, limits and colors of one bar. `p` is what the names of its settings start with. */
  const zones = (p) => {
    const kind = widget[`${p}zones`];
    const low = kind === "two-low" || kind === "three";
    const high = kind === "two" || kind === "three";
    const colors = kind === "off"
      ? [(gauge || climate) && make(`${p}bar_color`)]
      : [low && make(`${p}low_color`), make(`${p}good_color`), high && make(`${p}high_color`)];
    return [
      make(`${p}zones`, showPanel),
      (low || high) && h("div", { class: "half" }, low && make(`${p}low`), high && make(`${p}high`)),
      h("div", { class: "colors" }, colors),
    ];
  };
  const part = (title, ...content) =>
    h("div", { class: "part", role: "group", "aria-label": title }, h("h4", {}, title), ...content);
  if (gauge || climate) {
    parts.push(make("width"));
    if (widget.style === "linear") parts.push(make("height"));
    parts.push(make("pointer", showPanel));
    if (widget.pointer === "needle") parts.push(make("needle_color"));
    if (gauge) parts.push(part("Bar", half("min", "max"), ...zones("")));
    else parts.push(part("Temperature", half("min", "max"), ...zones("")), part("Humidity", ...zones("rh_")));
    const value = widget.numbers ? [gauge && text, make("size"), make("color")] : [];
    const ticks = widget.ticks ? [make("tick_size"), make("tick_color")] : [];
    parts.push(
      part("Heading", make("label"), make("label_size"), make("label_color")),
      part("Value", make("numbers", showPanel), ...value),
      part("Ticks", make("ticks", showPanel), ...ticks),
    );
  } else {
    // Zones only for the readings that the text has
    const readings = [["temp", part("Temperature", ...zones(""))], ["rh", part("Humidity", ...zones("rh_"))]];
    const showReadings = () => {
      for (const [name, node] of readings) node.hidden = !new RegExp(`\\{${name}\\b`).test(input.value);
    };
    input.addEventListener("input", showReadings);
    showReadings();
    parts.push(text, make("size"), make("color"), ...readings.map(([, node]) => node));
  }
  parts.push(make("opacity"), make("backdrop", () => toggleBox()));
  const box = make("backdrop_color");
  const toggleBox = () => (box.hidden = !widget.backdrop);
  toggleBox();
  parts.push(box);
  parts.push(make("anchor", showPanel), half("x", "y"));
  return h(
    "section",
    { class: "group" },
    h(
      "div", { class: "head" },
      h("h3", {}, widgetName(widget).split(":")[0]),
      h("span", { class: "space" }),
      h("button", { type: "button", class: "link", onclick: () => removeWidget(i) }, "Remove"),
    ),
    parts,
  );
}

function overlayPanel() {
  const { overlay } = app.settings;
  const parts = [
    h(
      "section", { class: "group" },
      h("div", { class: "head" },
        h("h3", {}, "Elements"),
        h("span", { class: "space" }),
        overlay.length > 0 && h("button", {
          type: "button", class: "link",
          onclick: () => replaceSettings({ ...app.settings, overlay: [] }, "Overlay cleared."),
        }, "Remove all")),
      overlay.length
        ? h(
            "ul", { class: "elements" },
            overlay.map((w, i) =>
              h("li", {}, h(
                "button",
                { type: "button", "aria-pressed": String(i === app.chosen), onclick: () => { app.chosen = i; showPanel(); drawOverlay(); } },
                widgetName(w),
              )),
            ),
          )
        : h("p", { class: "about" }, "Nothing is drawn onto the video yet. Add an element, then drag it into place on the picture."),
      h("div", { class: "field" },
        h("p", { class: "label" }, "Add"),
        h("div", { class: "row" }, Object.keys(NEW).map((kind) => h("button", { type: "button", onclick: () => addWidget(kind) }, kind)))),
    ),
  ];
  if (overlay[app.chosen]) parts.push(widgetFields(app.chosen));
  const zoneLabel = h("label", { for: "zone" }, "Time zone");
  const zoneTip = tip("For the date and time in the overlay. Changing it opens the photos again.", zoneLabel, "Time zone");
  const zone = h("input", {
    type: "text", id: "zone", list: "zones", value: app.settings.timezone, autocomplete: "off",
    placeholder: "This computer's", "aria-describedby": zoneTip.id,
    onchange: () => {
      const wanted = zone.value.trim();
      if (wanted && !app.start.zones.includes(wanted)) {
        zone.setCustomValidity("Choose a time zone from the list, such as Europe/Stockholm.");
        zone.reportValidity();
        return;
      }
      zone.setCustomValidity("");
      if (wanted === app.settings.timezone) return;
      app.settings.timezone = wanted;
      remember();
      // Times without a time zone depend on it, so the order can change.
      if (app.photos) openPhotos(app.source).catch((e) => problem("job", e.message));
    },
    oninput: () => zone.setCustomValidity(""),
  });
  parts.push(
    h("section", { class: "group" }, h("h3", {}, "Date and time"),
      h("div", { class: "field" }, h("div", { class: "name" }, zoneLabel, zoneTip.icon), zone,
        h("datalist", { id: "zones" }, app.start.zones.map((z) => h("option", { value: z }))),
        )),
  );
  return parts;
}

const GAPS_SHOWN = 60;
const FILL_LIMIT = 30; // rebuilding more than this never looks right

/** The gaps of these photos, the longest first, each with its own choice. */
function gapList() {
  const group = h("section", { class: "group", id: "gap-list" }, h("h3", {}, "Each gap"));
  const gaps = [...(app.photos?.gaps || [])].sort((a, b) => b.missing - a.missing);
  if (!gaps.length) {
    group.append(h("p", { class: "about" }, app.photos ? "No photos are missing." : "Open photos to see their gaps."));
    return group;
  }
  const specs = Object.fromEntries(app.start.schema.gap.map((s) => [s.name, s]));
  const { gap: choices } = app.settings;
  const all = { ...USES, fill: "Rebuild the missing pictures" };
  for (const gap of gaps.slice(0, GAPS_SHOWN)) {
    const own = choices.find((c) => c.after === gap.name);
    const time = clock(timeOf(gap.after));
    const select = h(
      "select",
      {
        "aria-label": `At the gap at ${time}`,
        onchange: () => {
          const kept = choices.filter((c) => c.after !== gap.name);
          if (select.value) {
            const plain = Object.fromEntries(app.start.schema.gap.map((s) => [s.name, s.default]));
            kept.push({ ...plain, ...own, after: gap.name, use: select.value });
          }
          app.settings.gap = kept;
          showPanel();
          changed();
        },
      },
      h("option", { value: "" }, `As set above: ${all[usualUse(gap)].toLowerCase()}`),
      Object.entries(all)
        .filter(([use]) => use !== "fill" || gap.missing <= FILL_LIMIT)
        .map(([use, words]) => h("option", { value: use }, words)),
    );
    select.value = own?.use || "";
    const row = h(
      "div", { class: "field" },
      h("div", { class: "row" },
        h("button", { type: "button", title: "Show the last photo before the gap", onclick: () => go(gap.after) }, time),
        h("span", { class: "muted" }, `${duration(gap.seconds)}, about ${plural(gap.missing, "photo")}`),
        h("span", { class: "space" }),
        h("button", {
          type: "button", class: "link", "aria-label": `Play the gap at ${time}`,
          onclick: () =>
            api("clip", { index: Math.max(0, gap.after - Math.round(1.5 * app.photos.fps * app.photos.photosPerFrame)), settings: app.settings })
              .then(poll, (e) => problem("job", e.message)),
        }, "Play")),
      select,
    );
    if (own?.use === "closeup") {
      row.append(...["x", "y", "zoom"].map((name) =>
        field(specs[name], `gap.${name}`, own[name], (value) => {
          own[name] = value;
          remember();
        })));
    }
    group.append(row);
  }
  if (gaps.length > GAPS_SHOWN) {
    group.append(h("p", { class: "about" }, `And ${gaps.length - GAPS_SHOWN} shorter ones, which follow the settings above.`));
  }
  return group;
}

/** What happens at a gap without a choice of its own. */
function usualUse(gap) {
  const { fill_up_to, long, long_from } = app.settings.gaps;
  if (gap.missing <= fill_up_to) return "fill";
  return gap.missing >= long_from ? long : "stitch";
}

function unmeasured() {
  if (!app.declined || !app.photos || app.photos.measured) return [];
  const measure = () => {
    app.declined = false;
    ensureMeasured();
    showPanel();
  };
  return [
    h(
      "section", { class: "group" },
      h("h3", {}, "Not measured yet"),
      h("p", { class: "about" }, "The preview shows the photos as they are, and these settings have no visible effect."),
      h("div", { class: "field" }, h("button", { type: "button", onclick: measure }, "Measure the photos")),
    ),
  ];
}

function showPanel() {
  hideTip();
  const panel = $("panel");
  const top = panel.scrollTop;
  const sections = Object.keys(app.start.schema.sections);
  if (app.tab === "overlay") panel.replaceChildren(...overlayPanel());
  else if (app.tab === "video") panel.replaceChildren(section("video"), section("gaps"), gapList());
  else panel.replaceChildren(...unmeasured(), ...sections.filter((s) => !["video", "gaps"].includes(s)).map(section));
  panel.scrollTop = top;
}

/** After the photos changed. Keeps the control that is being used, such as a slider in motion. */
function refreshPanel() {
  if ($("pace")) $("pace").textContent = paceText();
  const list = $("gap-list");
  if (!list || !$("panel").contains(document.activeElement)) showPanel();
  else if (!list.contains(document.activeElement)) list.replaceWith(gapList());
}

function showTab(tab) {
  app.tab = tab;
  for (const button of $("tabs").children) {
    const on = button.dataset.tab === tab;
    button.setAttribute("aria-selected", String(on));
    button.tabIndex = on ? 0 : -1;
    if (on) $("panel").setAttribute("aria-labelledby", button.id);
  }
  showPanel();
}

// --- Dialogs ---

function dialog(title, content, buttons) {
  const box = $("dialog");
  const error = h("p", { class: "error", role: "alert", hidden: true });
  const fail = (message) => {
    error.textContent = message || "";
    error.hidden = !message;
  };
  const row = buttons.map(({ label, primary, run }) => {
    const button = h("button", { type: "button", class: primary ? "primary" : null }, label);
    button.addEventListener("click", async () => {
      fail(null);
      button.disabled = true;
      try {
        if ((await run?.()) !== false) box.close();
      } catch (e) {
        fail(e.message);
      } finally {
        button.disabled = false;
      }
    });
    return button;
  });
  box.replaceChildren(h("h2", {}, title), ...content, error, h("div", { class: "buttons" }, row));
  if (!box.open) box.showModal();
  return { fail, main: row[row.length - 1] };
}

/**
 * Folders of this computer. The browser's own file window cannot tell where a folder is.
 * With `picked`, a set of paths, files are ticked instead of opened.
 */
function fileBrowser(kind, start, { onfolder, onfile, picked }) {
  const crumbs = h("nav", { class: "crumbs", "aria-label": "Folder" });
  const places = h("div", {});
  const list = h("div", {});
  const node = [crumbs, h("div", { class: "browser" }, places, list)];
  const pickable = (path, f) => {
    const box = h("input", { type: "checkbox", checked: picked.has(path) });
    box.addEventListener("change", () => {
      if (box.checked) picked.add(path);
      else picked.delete(path);
      onfile(path);
    });
    return h("label", { class: "pick" }, box, h("span", {}, f.name), h("span", { class: "muted" }, fileSize(f.bytes)));
  };
  async function show(path) {
    const data = await api("browse", { path, kind });
    const link = (target, name, style) =>
      h("button", { type: "button", class: style, title: target, onclick: () => show(target).catch(failed) }, name);
    crumbs.replaceChildren(
      ...data.parents.flatMap((p, i) => [
        i > 0 && h("span", { "aria-hidden": "true" }, "›"),
        link(p.path, i ? p.name : "Computer"),
      ]).filter(Boolean),
    );
    crumbs.lastChild.setAttribute("aria-current", "true");
    places.replaceChildren(...data.places.map((p) => link(p.path, p.name)));
    const files = data.files.map((f) =>
      picked ? pickable(join(data.path, f.name), f)
        : onfile ? h("button", { type: "button", onclick: () => onfile(join(data.path, f.name)) }, f.name)
        : h("span", { class: "file", title: f.name }, f.name),
    );
    if (data.photos) files.unshift(h("span", { class: "file" }, plural(data.photos, "loose photo")));
    const folders = data.folders.map((f) => link(join(data.path, f), f, "folder"));
    if (!folders.length && !files.length) files.push(h("span", { class: "file" }, "Nothing to show in this folder"));
    list.replaceChildren(...files, ...folders);
    list.scrollTop = 0;
    onfolder(data);
  }
  const failed = (e) => list.replaceChildren(h("span", { class: "file" }, e.message));
  show(start).catch(() => show(app.start.home).catch(failed));
  return node;
}

function fileSize(bytes) {
  if (bytes >= 1e9) return `${(bytes / 1e9).toFixed(1)} GB`;
  if (bytes >= 1e6) return `${Math.round(bytes / 1e6)} MB`;
  return `${Math.ceil(bytes / 1000)} kB`;
}

const isChunk = (path) => /\.(tar\.gz|tgz|tar)$/i.test(path);

const parent = (path) => path.replace(/\/[^/]*\/?$/, "") || "/";

function chooseField(label, value, hint) {
  const id = `field-${++fieldCount}`;
  const input = h("input", { type: "text", id, value, autocomplete: "off", spellcheck: "false" });
  return { input, node: h("div", {}, h("label", { for: id }, label), input, hint ? h("p", { class: "muted" }, hint) : null) };
}

function openDialog() {
  const { source } = app;
  const now = source.inputs[0];
  const found = h("p", { class: "muted", role: "status" });
  const from = chooseField("From (optional)", source.from || "");
  const to = chooseField("To (optional)", source.to || "");
  const picked = new Set(source.inputs.filter(isChunk));
  let folder = null;
  const describe = () => {
    const holds = [];
    if (folder.photos) holds.push(plural(folder.photos, "photo"));
    if (folder.files.length) holds.push(plural(folder.files.length, "chunk"));
    if (picked.size) found.textContent = `Only ${picked.size === 1 ? "the ticked chunk" : "the ticked chunks"} will be opened.`;
    else if (!holds.length) found.textContent = "This folder holds no photos or chunks. Open the one that does.";
    else found.textContent = `This folder holds ${holds.join(" and ")}.${folder.files.length ? " Tick a chunk to open only that." : ""}`;
    box.main.textContent = picked.size ? `Open ${plural(picked.size, "chunk")}` : "Open this folder";
    box.main.disabled = !picked.size && !holds.length;
  };
  const start = now ? (isChunk(now) ? parent(now) : now) : app.start.home;
  const browser = fileBrowser("photos", start, {
    picked,
    onfile: describe,
    onfolder: (data) => {
      folder = data;
      // Only what can be seen in the list stays ticked.
      const here = new Set(data.files.map((f) => join(data.path, f.name)));
      for (const path of picked) if (!here.has(path)) picked.delete(path);
      describe();
    },
  });
  const box = dialog(
    "Open photos",
    [
      ...browser,
      found,
      h("div", { class: "half" }, from.node, to.node),
      h("p", { class: "muted" }, "To use only a part, give a date (2026-02-02), a time (2026-02-02T13:15) or a chunk's file name. Both ends are included."),
    ],
    [
      { label: "Cancel" },
      {
        label: "Open this folder",
        primary: true,
        run: () =>
          openPhotos({
            inputs: picked.size ? [...picked].sort() : [folder.path],
            from: from.input.value.trim(),
            to: to.input.value.trim(),
          }),
      },
    ],
  );
}

function loadDialog() {
  dialog(
    "Load settings",
    fileBrowser("settings", app.output ? parent(app.output) : app.start.home, {
      onfolder: () => {},
      onfile: async (path) => {
        try {
          const settings = await api("settings/read", { path });
          const zone = app.settings.timezone;
          app.settings = settings;
          app.chosen = -1;
          $("dialog").close();
          showPanel();
          changed();
          if (app.photos && zone !== settings.timezone) await openPhotos(app.source);
        } catch (e) {
          problem("settings", e.message);
          $("dialog").close();
        }
      },
    }),
    [{ label: "Cancel" }],
  );
}

/** Asks for a folder and a name. `save(path, overwrite)` does the work. */
function saveDialog({ title, kind, start, name, button, extra = [], save }) {
  let folder = start;
  let confirmed = null;
  const file = chooseField("Name", name);
  const browser = fileBrowser(kind, start, {
    onfolder: (data) => {
      folder = data.path;
      confirmed = null;
      box.main.textContent = button;
    },
    onfile: (path) => {
      file.input.value = baseName(path);
    },
  });
  file.input.addEventListener("input", () => {
    confirmed = null;
    box.main.textContent = button;
  });
  const box = dialog(title, [...browser, file.node, ...extra], [
    { label: "Cancel" },
    {
      label: button,
      primary: true,
      run: async () => {
        const typed = file.input.value.trim();
        if (!typed || typed.includes("/")) throw new Error("Give a name without slashes.");
        const ending = kind === "video" ? ".mp4" : ".toml";
        const path = join(folder, typed.toLowerCase().endsWith(ending) ? typed : typed + ending);
        try {
          await save(path, confirmed === path);
        } catch (e) {
          if (!e.data?.exists) throw e;
          confirmed = path;
          box.main.textContent = "Replace it";
          throw new Error(`${baseName(path)} is already in this folder. Replace it, or choose another name.`);
        }
      },
    },
  ]);
}

function defaultFolder() {
  return app.output ? parent(app.output) : app.start.home;
}

function makeDialog() {
  const p = app.photos;
  const { video } = app.settings;
  const source = baseName(app.source.inputs[0] || "video").replace(/\.(tar\.gz|tgz|tar)$/i, "");
  saveDialog({
    title: "Make video",
    kind: "video",
    start: defaultFolder(),
    name: app.output ? baseName(app.output) : `${source}.mp4`,
    button: "Make video",
    extra: [
      h("p", { class: "muted" }, `${paceText()} ${p.videos > 1 ? `The video is divided into ${p.videos} files with a number after the name. ` : ""}${sizeText() || `Up to ${video.max_side} pixels on the longest side.`}`),
    ],
    save: async (path, overwrite) => {
      await api("render", { output: path, settings: app.settings, overwrite });
      app.output = path;
      remember();
      closePlayer();
      poll();
    },
  });
}

function finished(result) {
  const lines = [
    `${plural(result.frames, "frame")}, ${clock(result.seconds)}, ${result.width}×${result.height}, ${fileSize(result.bytes)}.`,
  ];
  if (result.kept < 0.9995) lines.push(`Cropped to ${(result.kept * 100).toFixed(1)} % of the photo's width to hide the camera shake.`);
  if (result.unaligned) lines.push(`${plural(result.unaligned, "photo")} could not be aligned, so their position is estimated.`);
  if (result.rebuilt) lines.push(`${plural(result.rebuilt, "picture")} rebuilt to fill gaps.`);
  if (result.dark) lines.push(`${plural(result.dark, "photo")} almost black, left out.`);
  if (result.filledEdges) lines.push(`${plural(result.filledEdges, "photo")} moved too far for the crop, so the edges were filled.`);
  dialog(
    "The video is ready",
    [...result.path.split("\n").map((path) => h("p", { class: "muted" }, path)), ...lines.map((line) => h("p", {}, line))],
    [
      { label: "Close" },
      { label: app.start.mac ? "Show in Finder" : "Show in folder", run: () => api("reveal").then(() => false) },
      { label: "Play", primary: true, run: () => play("final") },
    ],
  );
}

function notesDialog() {
  const p = app.photos;
  const jump = (i, label) =>
    h("button", { type: "button", onclick: () => { $("dialog").close(); go(i); } }, label);
  const at = (i) => clock(timeOf(i));
  const some = (items, make) => {
    const shown = items.slice(0, 40).map(make);
    if (items.length > 40) shown.push(h("span", { class: "muted" }, ` and ${items.length - 40} more`));
    return shown;
  };
  const parts = [];
  if (p.gaps.length) {
    parts.push(h("h3", {}, "Gaps between photos"), h("p", {}, "Photos are missing here. Orange marks on the timeline. The Video tab decides what the video shows instead."));
    parts.push(...some(p.gaps, (g) => jump(g.after, `${at(g.after)}: ${duration(g.seconds)}, about ${plural(g.missing, "photo")} missing`)));
  }
  if (p.unaligned.length) {
    parts.push(h("h3", {}, "Could not be aligned"), h("p", {}, "Their position is estimated, so the picture may move a little. Grey marks on the timeline."));
    parts.push(...some(p.unaligned, (i) => jump(i, at(i))));
  }
  if (p.moved.length) {
    parts.push(h("h3", {}, "The camera was moved"), h("p", {}, "From these photos on, it stands in a different place."));
    parts.push(...some(p.moved, (i) => jump(i, at(i))));
  }
  for (const note of p.notes) {
    const more = note.count - note.names.length;
    parts.push(h("h3", {}, `${note.title} (${note.count})`), h("p", {}, note.names.join(", ") + (more > 0 ? ` and ${more} more` : "")));
  }
  dialog("Notes about these photos", [h("div", { class: "notes" }, parts)], [{ label: "Close", primary: true }]);
}

async function quit() {
  try {
    await api("quit");
  } catch (e) {
    if (!e.data?.gone) throw e;
  }
  clearTimeout(polling);
  document.title = "Sproutreel";
  document.body.replaceChildren(
    h("div", { id: "bye" }, h("h2", {}, "Sproutreel has quit"), h("p", {}, "You can close this page.")),
  );
}

function quitDialog() {
  if (app.job?.kind !== "render") {
    quit().catch((e) => problem("job", e.message));
    return;
  }
  dialog("Quit Sproutreel?", [h("p", {}, "A video is being made. It will be lost if you quit now.")], [
    { label: "Quit", run: quit },
    { label: "Keep going", primary: true },
  ]);
}

// --- Look of the page ---

const look = { theme: "dark", panel: 0 };
const PANEL = { usual: 330, least: 280 };
const saveLook = later(() => api("look", look).catch(() => {}), 400);

function applyLook() {
  document.documentElement.dataset.theme = look.theme;
  const next = look.theme === "dark" ? "bright" : "dark";
  $("theme").setAttribute("aria-label", `Use the ${next} look`);
  $("theme").title = `Use the ${next} look`;
  const most = Math.max(PANEL.least, Math.round(innerWidth * 0.6));
  const width = Math.min(most, Math.max(PANEL.least, look.panel || PANEL.usual));
  document.documentElement.style.setProperty("--panel-width", `${width}px`);
  const edge = $("edge");
  edge.setAttribute("aria-valuemin", PANEL.least);
  edge.setAttribute("aria-valuemax", most);
  edge.setAttribute("aria-valuenow", width);
  return width;
}

function wireLook() {
  const edge = $("edge");
  const resize = (width) => {
    look.panel = Math.round(width);
    look.panel = applyLook();
    layout();
    saveLook();
  };
  edge.addEventListener("pointerdown", (e) => {
    if (e.button !== 0) return;
    e.preventDefault();
    edge.setPointerCapture(e.pointerId);
    edge.focus({ preventScroll: true });
    const from = e.clientX + $("side").offsetWidth;
    const move = (m) => resize(from - m.clientX);
    edge.addEventListener("pointermove", move);
    edge.addEventListener("lostpointercapture", () => edge.removeEventListener("pointermove", move), { once: true });
  });
  edge.addEventListener("dblclick", () => resize(PANEL.usual));
  edge.addEventListener("keydown", (e) => {
    const by = { ArrowLeft: 20, ArrowRight: -20 }[e.key];
    if (!by) return;
    e.preventDefault();
    e.stopPropagation();
    resize($("side").offsetWidth + by);
  });
  $("theme").onclick = () => {
    look.theme = look.theme === "dark" ? "light" : "dark";
    applyLook();
    saveLook();
  };
  addEventListener("resize", applyLook);
}

// --- Start ---

function toggle(button, key) {
  app[key] = !app[key];
  $(button).setAttribute("aria-pressed", String(app[key]));
  refreshFrame();
}

function wire() {
  wireLook();
  $("reset-settings").onclick = () =>
    replaceSettings(structuredClone(app.start.defaults), "All settings are back to the defaults.");
  $("panel").addEventListener("scroll", hideTip);
  $("source").onclick = $("empty-open").onclick = openDialog;
  $("notes").onclick = notesDialog;
  $("load-settings").onclick = loadDialog;
  $("save-settings").onclick = () =>
    saveDialog({
      title: "Save settings", kind: "settings", start: defaultFolder(), name: "settings.toml",
      button: "Save settings",
      extra: [h("p", { class: "muted" }, "The sproutreel make command can use this file with --settings.")],
      save: (path, overwrite) => api("settings/write", { path, settings: app.settings, overwrite }),
    });
  $("quit").onclick = quitDialog;
  $("make").onclick = makeDialog;
  $("job-stop").onclick = () => api("stop").then(poll, (e) => problem("job", e.message));
  $("previous").onclick = () => go(app.index - 1);
  $("next").onclick = () => go(app.index + 1);
  $("position").oninput = () => go(Number($("position").value));
  $("clip").onclick = () =>
    api("clip", { index: app.index, settings: app.settings }).then(poll, (e) => problem("job", e.message));
  $("compare").onclick = () => toggle("compare", "before");
  $("actual").onclick = () => toggle("actual", "fullSize");
  $("player-close").onclick = closePlayer;
  $("at").onchange = () => {
    const s = seconds($("at").value);
    if (s !== null && app.photos) {
      const frame = Math.floor(s * app.photos.fps + 1e-6);
      go(app.photos.starts.findLastIndex((start) => start <= frame));
    }
    $("at").blur();
    showPosition();
  };
  for (const tab of $("tabs").children) {
    tab.onclick = () => showTab(tab.dataset.tab);
    tab.onkeydown = (e) => {
      const next = { ArrowRight: tab.nextElementSibling, ArrowLeft: tab.previousElementSibling }[e.key];
      if (!next) return;
      e.stopPropagation();
      showTab(next.dataset.tab);
      next.focus();
    };
  }
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") hideTip();
    if (e.metaKey || e.ctrlKey || e.altKey || $("dialog").open || !$("player").hidden) return;
    if (e.target.closest("input:not([type=checkbox]), select, textarea")) return;
    if (e.key === "ArrowLeft") go(app.index - (e.shiftKey ? 10 : 1));
    else if (e.key === "ArrowRight") go(app.index + (e.shiftKey ? 10 : 1));
    else if (e.key === "b" && app.photos) toggle("compare", "before");
    else if (e.key === "f" && app.photos) toggle("actual", "fullSize");
    else return;
    e.preventDefault();
  });
  new ResizeObserver(later(() => {
    layout();
    refreshFrame();
  }, 120)).observe($("stage"));
}

async function begin() {
  wire();
  app.start = await api("start");
  const { given, last, defaults } = app.start;
  Object.assign(look, app.start.look);
  applyLook();
  app.settings = structuredClone(given.settings || last?.settings || defaults);
  app.output = last?.output || "";
  if (last) app.source = { inputs: last.inputs || [], from: last.from || "", to: last.to || "" };
  showTab("picture");
  const state = await api("state");
  app.jobsEnded = state.jobsEnded;
  if (state.open || state.job) {
    poll(); // the page was reloaded
  } else if (given.inputs.length) {
    await openPhotos({ inputs: given.inputs, from: given.from || "", to: given.to || "" });
  } else {
    $("empty").hidden = false;
    if (app.source.inputs.length) {
      const source = app.source;
      $("empty-last").textContent = `Continue with ${baseName(source.inputs[0])}`;
      $("empty-last").hidden = false;
      $("empty-last").onclick = () => openPhotos(source).catch((e) => problem("job", e.message));
    }
  }
}

begin().catch((e) => problem("start", e.message));
