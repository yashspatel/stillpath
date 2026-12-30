"use strict";
const $ = (id) => document.getElementById(id);
const original = $("original"), result = $("result");
const HELP = {
  fast: "Tracks smaller frames. Good for a first look.",
  balanced: "Right for most videos.",
  quality: "Also corrects jello, perspective and depth. Best for walking; Balanced suits running better. Slower.",
};
let video = null;     // what the server knows about the open file
let localUrl = null;  // the chosen file, played without waiting for the upload
let data = null;      // latest result
let upload = null;    // running upload request
let session = 0;      // changes when another file is opened, so that late answers are ignored

/* ---------- helpers ---------- */

const time = (s) => {
  s = Math.max(0, s || 0);
  return `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`;
};
const duration = (s) => s < 60 ? `${Math.max(1, Math.round(s))} s`
  : `${Math.floor(s / 60)} min ${Math.round(s % 60)} s`;
const number = (x, digits = 1) => (Math.abs(x) < 0.5 / 10 ** digits ? 0 : x).toLocaleString(undefined, { maximumFractionDigits: digits });

function fill(slider) {  // the orange part of a slider
  const { min, max, value } = slider;
  slider.style.setProperty("--v", `${100 * (value - min) / (max - min)}%`);
}

function fail(message) {
  $("error").textContent = message || "";
  $("error").hidden = !message;
}

function make(tag, text, className) {
  const e = document.createElement(tag);
  if (text !== undefined) e.textContent = text;
  if (className) e.className = className;
  return e;
}

async function call(url, method = "GET", body) {
  let r;
  try {
    r = await fetch(url, {
      method, headers: { "X-Video-Stabilizer": "1", ...(body && { "Content-Type": "application/json" }) },
      body: body && JSON.stringify(body),
    });
  } catch {
    throw new Error("The stabilizer is not running any more. Start it again, then reload this page.");
  }
  const answer = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(typeof answer.detail === "string" ? answer.detail : "The request failed.");
  return answer;
}
const api = (path = "") => `/api/videos/${video.id}${path}`;

/* ---------- opening a file ---------- */

function reset() {
  session += 1;
  upload?.abort();
  if (video) call(api(), "DELETE").catch(() => {});
  if (localUrl) URL.revokeObjectURL(localUrl);
  video = localUrl = data = upload = null;
  pause();
  for (const v of [original, result]) { v.removeAttribute("src"); v.load(); }
  result.hidden = true;
  $("results").hidden = $("download").hidden = $("stale").hidden = $("original-cover").hidden = true;
  $("file-facts").textContent = "";
  $("file").value = "";
  fail();
}

function open(file) {
  reset();
  const mine = session;
  $("drop").hidden = true;
  $("work").hidden = $("change").hidden = false;
  $("file-facts").textContent = file.name;
  localUrl = URL.createObjectURL(file);
  original.src = localUrl;
  busy(true);
  cover("Loading the video", 0);

  upload = new XMLHttpRequest();
  upload.open("POST", `/api/videos?name=${encodeURIComponent(file.name)}`);
  upload.setRequestHeader("X-Video-Stabilizer", "1");
  upload.upload.onprogress = (e) => mine === session && cover("Loading the video", e.loaded / e.total);
  const giveUp = (message) => {
    if (mine !== session) return;
    close();
    fail(message);
  };
  upload.onerror = () => giveUp("The stabilizer is not running any more. Start it again, then reload this page.");
  upload.onload = () => {
    if (mine !== session) return;
    let answer = {};
    try { answer = JSON.parse(upload.responseText); } catch { /* handled below */ }
    if (upload.status !== 200) return giveUp(answer.detail || "The video could not be loaded.");
    video = answer;
    const facts = [video.name, `${video.width} × ${video.height}`];
    if (video.fps) facts.push(`${number(video.fps, 2)} fps`);
    if (video.duration) facts.push(time(video.duration));
    if (!video.audio) facts.push("no sound");
    $("file-facts").textContent = facts.join("  ·  ");
    $("pair").style.setProperty("--shape", `${video.width}/${video.height}`);
    if (original.error) usePreview(original, "original");
    busy(false);
    cover("Your stabilized video will appear here.");
  };
  upload.send(file);
}

function close() {
  reset();
  $("drop").hidden = false;
  $("work").hidden = $("change").hidden = true;
}

/* Browsers cannot play every format. If one fails, ask for a converted copy, once. */
function usePreview(player, which) {
  if (!video || player.dataset.preview === player.src && player.src) return;
  const at = player.currentTime || 0;
  if (which === "original") {
    $("original-cover").textContent = "Preparing a preview";
    $("original-cover").hidden = false;
  }
  player.src = api(`/${which}/preview?${which === "result" ? data.run : 0}`);
  player.dataset.preview = player.src;
  player.addEventListener("loadeddata", () => {
    $("original-cover").hidden = which === "original" || $("original-cover").hidden;
    player.currentTime = at;
  }, { once: true });
}
original.onerror = () => {
  if (original.dataset.preview === original.src) $("original-cover").textContent = "This video cannot be shown here, but it can still be stabilized.";
  else usePreview(original, "original");
};
result.onerror = () => data && usePreview(result, "result");

/* ---------- running ---------- */

function cover(text, progress, detail = "") {
  $("result-cover").hidden = text === null;
  $("stage-text").textContent = text || "";
  $("bar").hidden = progress === undefined;
  if (progress === null) $("bar").removeAttribute("value");
  else if (progress !== undefined) $("bar").value = progress;
  $("detail").textContent = detail;
}

function busy(on) {
  $("go").disabled = $("measure").disabled = on;
}

function changed() {
  const s = settings();
  fill($("strength"));
  fill($("crop"));
  $("strength-value").textContent = s.strength;
  $("crop-value").textContent = `${s.max_crop}%`;
  $("mode-help").textContent = HELP[s.mode];
  const stale = data && JSON.stringify(s) !== data.settings;
  $("stale").hidden = !stale;
  $("go").textContent = data ? "Stabilize again" : "Stabilize";
  $("go").classList.toggle("primary", !data || stale);
  $("download").classList.toggle("primary", Boolean(data) && !stale);
}

const settings = () => ({
  strength: Number($("strength").value), max_crop: Number($("crop").value),
  mode: document.querySelector("[name=mode]:checked").value, gpu: $("gpu").checked,
});

async function follow(mine) {
  for (;;) {
    const s = await call(api());
    if (mine !== session) return null;
    if (s.status === "running" || s.status === "waiting") {
      const name = { Analysing: "Following the camera", Rendering: "Making the steady video" }[s.stage];
      const detail = [];
      if (s.seconds_left != null) detail.push(`About ${duration(s.seconds_left)} left`);
      if (s.fps) detail.push(`${number(s.fps, 0)} frames per second`);
      cover(s.status === "waiting" ? "Waiting for another video to finish" : name || "Getting ready",
        s.progress ?? null, detail.join("  ·  "));
    } else if (s.status !== "measuring") return s;
    await new Promise((r) => setTimeout(r, 300));
    if (mine !== session) return null;
  }
}

$("settings").onsubmit = async (e) => {
  e.preventDefault();
  if (!video || $("go").disabled) return;
  const mine = session, chosen = settings();
  fail();
  pause();
  busy(true);
  $("cancel").hidden = false;
  $("cancel").disabled = false;
  $("download").hidden = true;
  result.hidden = true;
  cover("Getting ready", null);
  let end;
  try {
    await call(api("/stabilize"), "POST", chosen);
    end = await follow(mine);
    if (!end) return;
    if (end.status === "error") throw new Error(end.message);
    if (end.status === "done") {
      const got = await call(api("/result"));
      if (mine !== session) return;
      data = { ...got, settings: JSON.stringify(chosen) };
      result.src = api(`/result/video?run=${data.run}`);
      $("download").href = api(`/result/video?download=true&run=${data.run}`);
      show();
    }
  } catch (error) {
    if (mine !== session) return;
    fail(error.message);
  }
  // After a cancelled or failed run the previous result, if any, is still valid.
  busy(false);
  $("cancel").hidden = true;
  $("download").hidden = result.hidden = !data;
  if (data) cover(null);
  else cover(end?.status === "cancelled" ? "Cancelled. Change the settings or try again."
    : "Your stabilized video will appear here.");
  changed();
  seek(original.currentTime);
};

$("cancel").onclick = () => {
  $("cancel").disabled = true;
  call(api("/cancel"), "POST").catch((e) => fail(e.message));
};

$("measure").onclick = async () => {
  const mine = session;
  busy(true);
  $("measure-text").textContent = "Checking…";
  try {
    await call(api("/measure"), "POST");
    const end = await follow(mine);
    if (!end) return;
    if (end.status === "error") throw new Error(end.message);
    const got = await call(api("/result"));
    if (mine !== session) return;
    data = { ...got, settings: data.settings };
    show();
  } catch (error) {
    if (mine !== session) return;
    $("measure-text").textContent = error.message;
  }
  busy(false);
};

/* ---------- results ---------- */

function list(target, rows) {
  $(target).replaceChildren(...rows.map(([label, value, extra]) => {
    const box = make("div"), dd = make("dd", value);
    if (extra) dd.append(make("small", extra));
    box.append(make("dt", label), dd);
    return box;
  }));
}

function show() {
  const m = data.measured, b = data.shake[0], a = m ? m.after.shake_px : data.shake[1];
  const before = m ? m.before.shake_px : b;
  const removed = before > 0.05 ? Math.min(99.9, Math.max(0, 100 * (1 - a / before))) : 0;
  $("results").hidden = false;
  $("notes").replaceChildren(...data.notes.map((n) => make("li", n)));
  list("stats", [
    ["Shake removed", `${number(removed, removed > 99 ? 1 : 0)}%`,
      `${number(before)} to ${number(a)} px, ${m ? "checked" : "calculated"}`],
    ["Cropped", `${number(data.crop)}%`, "of width and height"],
    ["Time taken", duration(data.seconds), `${number(data.fps, 0)} frames per second`],
    ["Speed", `${number(data.speed)}×`, "of real time"],
    ["Processor", `${number(data.cpu, 0)}%`, `${number(data.ram_mb, 0)} MB memory at most`],
  ]);
  const more = [
    ["Following the camera", data.analysis_seconds < 0.5 ? "reused from the last run" : duration(data.analysis_seconds)],
    ["Making the video", duration(data.render_seconds)],
    ["Frames", number(data.frames, 0)], ["File size", `${number(data.bytes / 1e6)} MB`],
    ["Sound", { copied: "copied unchanged", "re-encoded": "converted", none: "none" }[data.audio]],
    ["Reading", data.decoder], ["Moving pixels", data.warp], ["Writing", data.encoder],
  ];
  if (data.readout !== null) more.push(["Rolling shutter", data.readout ? `corrected (${number(data.readout, 2)} of a frame)` : "none found"]);
  if (m) more.push(["Sharpness kept", `${number(m.sharpness_kept_percent, 0)}%`]);
  $("more").replaceChildren(...more.flatMap(([k, v]) => [make("dt", k), make("dd", v)]));
  $("measure").hidden = Boolean(m);
  $("measure-text").textContent = m
    ? `Checked: the saved file has ${number(a)} px of shake left.`
    : "Tracks the saved video again to confirm how steady it is.";
  draw();
  table();
}

/* ---------- camera path chart ---------- */

const NS = "http://www.w3.org/2000/svg";
const PAD = { left: 52, right: 8, top: 8, bottom: 20 };
let panels = [];

function svg(tag, attributes, text) {
  const e = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attributes)) e.setAttribute(k, v);
  if (text !== undefined) e.textContent = text;
  return e;
}

function niceStep(range, count) {
  const raw = range / count, p = 10 ** Math.floor(Math.log10(raw));
  return [1, 2, 5, 10].map((k) => k * p).find((s) => s >= raw);
}

function draw() {
  if (!data || $("results").hidden) return;
  const { seconds, x, y } = data.chart, end = seconds.at(-1) || 1;
  const width = $("charts").clientWidth, height = 130;
  const spans = [x, y].map((s) => {
    let lo = Infinity, hi = -Infinity;
    for (const v of s.flat()) { lo = Math.min(lo, v); hi = Math.max(hi, v); }
    return [lo, hi];
  });
  // One scale for both panels, so their sizes can be compared.
  const range = Math.max(10, ...spans.map(([lo, hi]) => hi - lo)) * 1.08;
  const step = niceStep(range, 3), tickStep = niceStep(end, Math.max(3, width / 110));
  const px = (t) => PAD.left + (t / end) * (width - PAD.left - PAD.right);
  panels = [];
  const parts = [];
  [["Sideways, px", x], ["Up and down, px", y]].forEach(([title, series], i) => {
    const middle = (spans[i][0] + spans[i][1]) / 2;
    const py = (v) => PAD.top + (0.5 - (v - middle) / range) * (height - PAD.top - PAD.bottom);
    const s = svg("svg", { viewBox: `0 0 ${width} ${height}`, role: "img",
      "aria-label": `${title}: camera position over time, original and stabilized` });
    for (let v = Math.ceil((middle - range / 2) / step) * step; v <= middle + range / 2; v += step) {
      s.append(svg("line", { class: "grid", x1: PAD.left, x2: width - PAD.right, y1: py(v), y2: py(v) }),
        svg("text", { x: PAD.left - 8, y: py(v) + 4, "text-anchor": "end" }, number(v, step < 1 ? 1 : 0)));
    }
    const base = height - PAD.bottom;
    s.append(svg("line", { class: "axis", x1: PAD.left, x2: width - PAD.right, y1: base, y2: base }));
    for (let t = 0; t <= end + 1e-6; t += tickStep) {
      s.append(svg("text", { x: px(t), y: height - 4, "text-anchor": t ? "middle" : "start" },
        `${number(t, tickStep < 1 ? 1 : 0)} s`));
    }
    series.forEach((values, k) => s.append(svg("path", { class: k ? "after" : "before",
      d: values.map((v, j) => `${j ? "L" : "M"}${px(seconds[j]).toFixed(1)} ${py(v).toFixed(1)}`).join("") })));
    const lines = ["cross", "head"].map((c) => svg("line", { class: c, y1: PAD.top, y2: base, visibility: "hidden" }));
    s.append(...lines);
    const at = (e) => {
      const box = s.getBoundingClientRect();
      const t = ((e.clientX - box.left - PAD.left) / (width - PAD.left - PAD.right)) * end;
      return Math.min(end, Math.max(0, t));
    };
    s.onpointermove = (e) => hover(at(e), e);
    s.onpointerleave = () => hover(null);
    s.onclick = (e) => seek(at(e));
    panels.push({ cross: lines[0], head: lines[1], px });
    parts.push(make("h3", title), s);
  });
  const tip = make("div");
  tip.id = "tip";
  tip.hidden = true;
  $("charts").replaceChildren(...parts, tip);
  placeHead();
}

function hover(t, e) {
  const tip = $("tip");
  tip.hidden = t === null;
  for (const p of panels) p.cross.setAttribute("visibility", t === null ? "hidden" : "visible");
  if (t === null) return;
  const { seconds, x, y } = data.chart;
  let i = seconds.findIndex((s) => s >= t);
  if (i < 0) i = seconds.length - 1;
  if (i > 0 && t - seconds[i - 1] < seconds[i] - t) i -= 1;
  const at = panels[0].px(seconds[i]);
  for (const p of panels) { p.cross.setAttribute("x1", at); p.cross.setAttribute("x2", at); }
  const row = (name, k) => {
    const r = make("div");
    r.append(make("i", "", `key ${k ? "after" : "before"}`),
      make("b", `${number(x[k][i])}, ${number(y[k][i])}`), ` ${name}`);
    return r;
  };
  tip.replaceChildren(make("div", `${number(seconds[i], 2)} s (sideways, up and down)`, "soft"), row("Original", 0), row("Stabilized", 1));
  const box = $("charts").getBoundingClientRect(), w = tip.offsetWidth;
  tip.style.left = `${at + 14 + w > box.width ? at - w - 14 : at + 14}px`;
  tip.style.top = `${Math.max(0, e.clientY - box.top - 70)}px`;
}

function placeHead() {
  if (!data) return;
  const t = Math.min(original.currentTime, data.chart.seconds.at(-1) || 0);
  for (const p of panels) {
    p.head.setAttribute("visibility", "visible");
    p.head.setAttribute("x1", p.px(t));
    p.head.setAttribute("x2", p.px(t));
  }
}

function table() {
  const { seconds, x, y } = data.chart, t = make("table"), body = make("tbody"), head = make("tr");
  for (const h of ["Second", "Sideways, original", "Sideways, stabilized", "Up and down, original", "Up and down, stabilized"]) {
    const th = make("th", h);
    th.scope = "col";
    head.append(th);
  }
  const every = Math.max(1, Math.ceil(seconds.length / 200));
  for (let i = 0; i < seconds.length; i += every) {
    const r = make("tr");
    for (const v of [seconds[i], x[0][i], x[1][i], y[0][i], y[1][i]]) r.append(make("td", number(v, 2)));
    body.append(r);
  }
  const thead = make("thead");
  thead.append(head);
  t.append(thead, body);
  $("table").replaceChildren(t);
}

/* ---------- playing both videos together ---------- */

const paired = () => Boolean(data) && !result.hidden && result.readyState > 0;
const players = () => (paired() ? [original, result] : [original]);
let muted = false;

function sound() {
  // One soundtrack is enough: the result's, or the original's while there is no result.
  original.muted = muted || paired();
  result.muted = muted;
}

async function play() {
  if (original.ended || original.duration - original.currentTime < 0.05) seek(0);
  sound();
  try {
    await Promise.all(players().map((v) => v.play()));
  } catch (e) {
    if (e.name !== "AbortError") pause();
  }
}

function pause() {
  original.pause();
  result.pause();
  original.playbackRate = 1;
}

function seek(t) {
  for (const v of players()) v.currentTime = Math.min(t, v.duration || t);
  tick(true);
}

function tick(once) {
  const length = original.duration || 0;
  if (document.activeElement !== $("seek") || !dragging) $("seek").value = length ? original.currentTime / length : 0;
  fill($("seek"));
  $("clock").textContent = `${time(original.currentTime)} / ${time(length)}`;
  $("play").textContent = original.paused ? "Play" : "Pause";
  $("play").setAttribute("aria-label", $("play").textContent);
  placeHead();
  if (paired() && !original.paused && !result.paused) {
    // Nudge the silent player towards the one with sound; jump only if far apart.
    const gap = result.currentTime - original.currentTime;
    if (Math.abs(gap) > 0.4) original.currentTime = result.currentTime;
    else original.playbackRate = Math.abs(gap) < 0.008 ? 1 : 1 + Math.max(-0.2, Math.min(0.2, gap * 3));
  }
  if (once !== true) requestAnimationFrame(tick);
}

let dragging = false;
$("play").onclick = () => (original.paused ? play() : pause());
$("mute").onclick = () => {
  muted = !muted;
  $("mute").setAttribute("aria-pressed", muted);
  $("mute").textContent = muted ? "Unmute" : "Mute";
  sound();
};
$("seek").oninput = (e) => { dragging = true; seek(e.target.value * (original.duration || 0)); };
$("seek").onchange = () => { dragging = false; };
original.onended = pause;
result.onended = pause;
result.onloadedmetadata = () => { result.currentTime = original.currentTime; sound(); };

/* ---------- page events ---------- */

$("file").onchange = (e) => e.target.files[0] && open(e.target.files[0]);
$("change").onclick = close;
$("settings").oninput = changed;
addEventListener("dragover", (e) => { e.preventDefault(); $("drop").classList.add("over"); });
addEventListener("dragleave", () => $("drop").classList.remove("over"));
addEventListener("drop", (e) => {
  e.preventDefault();
  $("drop").classList.remove("over");
  if (e.dataTransfer.files[0]) open(e.dataTransfer.files[0]);
});
addEventListener("keydown", (e) => {
  if (e.key === " " && !$("work").hidden && !e.target.closest("button, input, a, summary")) {
    e.preventDefault();
    $("play").click();
  }
});
addEventListener("pagehide", () => {
  if (video) fetch(api(), { method: "DELETE", headers: { "X-Video-Stabilizer": "1" }, keepalive: true });
});
new ResizeObserver(draw).observe($("charts"));
changed();
requestAnimationFrame(tick);
