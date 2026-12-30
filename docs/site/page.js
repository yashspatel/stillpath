"use strict";
const $ = (id) => document.getElementById(id);

/* ---------- before and after ---------- */
// One film holds both versions, one above the other, so they can never drift apart.
const film = $("film"), view = $("view"), box = $("compare"), pen = view.getContext("2d");
const still = matchMedia("(prefers-reduced-motion: reduce)").matches;
let wanted = !still, visible = true, playhead = null;

function paint() {
  if (film.readyState < 2) return;
  const W = view.width, H = view.height, half = film.videoHeight / 2;
  // On a tall screen the frame is narrower than the film: show its middle.
  const used = Math.min(film.videoWidth, half * W / H), from = (film.videoWidth - used) / 2;
  const part = $("split").value / 100;
  pen.drawImage(film, from, half, used, half, 0, 0, W, H);
  if (part > 0) pen.drawImage(film, from, 0, used * part, half, 0, 0, W * part, H);
  if (playhead) {
    const x = 1000 * film.currentTime / (film.duration || 1);
    playhead.setAttribute("x1", x);
    playhead.setAttribute("x2", x);
  }
}
function size() {
  const scale = Math.min(devicePixelRatio || 1, 2);
  view.width = Math.min(1120, Math.round(box.clientWidth * scale));
  view.height = Math.round(view.width * box.clientHeight / box.clientWidth);
  paint();
}
function loop() { paint(); if (!film.paused) requestAnimationFrame(loop); }
function run() {
  if (wanted && visible) film.play().catch(() => { wanted = false; label(); });
  else film.pause();
  label();
}
function label() { $("play").textContent = wanted ? "Pause" : "Play"; }
film.addEventListener("play", loop);
film.addEventListener("seeked", paint);
film.addEventListener("loadeddata", () => {
  box.classList.add("ready");
  view.hidden = false;
  size();
});
if (film.readyState >= 2) film.dispatchEvent(new Event("loadeddata"));
$("split").oninput = (e) => { box.style.setProperty("--x", `${e.target.value}%`); paint(); };
$("play").onclick = () => { wanted = !wanted; run(); };
new ResizeObserver(size).observe(box);
new IntersectionObserver(([e]) => { visible = e.isIntersecting; run(); }).observe(box);

/* ---------- camera paths, computed by the program for the demo clip ---------- */
const NS = "http://www.w3.org/2000/svg";
function node(tag, attributes) {
  const e = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attributes)) e.setAttribute(k, v);
  return e;
}
function chart(target, title, height, limits) {
  const svg = node("svg", { viewBox: `0 0 1000 ${height}`, preserveAspectRatio: "none", role: "img", "aria-label": title });
  const [low, high] = limits;
  const d = (v) => v.map((y, i) => `${i ? "L" : "M"}${(1000 * i / (v.length - 1)).toFixed(1)} ${(6 + (height - 12) * (y - low) / (high - low)).toFixed(1)}`).join("");
  const before = node("path", { class: "before" }), after = node("path", { class: "after" });
  svg.append(before, after);
  target.replaceChildren(svg);
  return { svg, before: (v) => before.setAttribute("d", d(v)), after: (v) => after.setAttribute("d", d(v)) };
}
fetch("site/paths.json").then((r) => r.json()).then((data) => {
  const y = data.before.y, limits = [Math.min(...y), Math.max(...y)];
  const small = chart($("sync"), "Up and down movement of the camera, as filmed and stabilized", 84, limits);
  small.before(y);
  small.after(data.after[50].y);
  playhead = node("line", { x1: 0, x2: 0, y1: 0, y2: 84 });
  small.svg.append(playhead);
  $("sync").onclick = (e) => {
    const r = small.svg.getBoundingClientRect();
    film.currentTime = (film.duration || 0) * (e.clientX - r.left) / r.width;
  };
  const big = chart($("choice"), "The same movement at the chosen smoothness", 340, limits);
  big.before(y);
  const show = () => {
    const s = Number($("amount").value), at = data.after[s];
    big.after(at.y);
    $("amount").style.setProperty("--v", `${s}%`);
    $("amount-value").textContent = s;
    const seconds = 1 / (1.5 * (0.1 / 1.5) ** (s / 100));
    $("amount-text").textContent = s === 0 ? "Off. The video stays as it is."
      : `Keeps movements that take longer than about ${seconds.toFixed(seconds < 3 ? 1 : 0)} seconds. This clip needs a crop of ${at.crop.toFixed(0)}%.`;
  };
  $("amount").oninput = show;
  show();
}).catch(() => {});

/* ---------- results: docs/EVALUATION.md, Balanced mode, regional shake ---------- */
const clips = [
  ["Walk 1", 51.3, 4.6], ["Walk 2", 50.0, 14.6], ["Walk 3", 38.1, 5.3], ["Walk 4", 28.8, 10.9], ["Walk 5", 28.3, 5.7],
  ["Walk 6", 25.3, 11.4], ["Walk 7", 24.7, 8.0], ["Walk 8", 15.2, 1.5],
  ["Run 1", 93.9, 34.9], ["Run 1, 30% crop", 93.9, 11.7], ["Run 2", 79.0, 31.0], ["Run 2, 30% crop", 79.0, 14.8]];
for (const [name, before, after] of clips) {
  const row = document.createElement("tr"), head = document.createElement("th"), cell = document.createElement("td");
  head.scope = "row";
  head.textContent = name;
  for (const [value, kind] of [[before, "before"], [after, "after"]]) {
    const line = document.createElement("div"), bar = document.createElement("i");
    line.className = kind;
    bar.style.width = `${(value / 93.9) * 84}%`;
    line.append(bar, value.toFixed(1));
    cell.append(line);
  }
  row.append(head, cell);
  document.querySelector("#bars tbody").append(row);
}

/* ---------- install ---------- */
const tabs = [...document.querySelectorAll("[data-os]")];
function pick(os) {
  for (const t of tabs) t.setAttribute("aria-pressed", t.dataset.os === os);
  for (const c of document.querySelectorAll("[data-for]")) c.hidden = c.dataset.for !== os;
}
for (const t of tabs) t.onclick = () => pick(t.dataset.os);
pick(/Win/.test(navigator.userAgent) ? "windows" : "unix");
for (const b of document.querySelectorAll(".copy")) {
  b.onclick = async () => {
    try {
      await navigator.clipboard.writeText(b.previousElementSibling.textContent);
      b.textContent = "Copied";
    } catch { b.textContent = "Press Ctrl+C"; getSelection().selectAllChildren(b.previousElementSibling); }
    setTimeout(() => { b.textContent = "Copy"; }, 1800);
  };
}
