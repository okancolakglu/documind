// DOM, formatting and motion helpers.
// Strings reach the page only as text nodes: answers, quotes, passages and file names are
// untrusted data and may carry markup or prompt injection (ADR-0005, ADR-0017).

export const $ = (id) => document.getElementById(id);
/** The static export (documind.web.export): there is no server, only the demo. */
export const demoOnly = "demoOnly" in document.documentElement.dataset;
export const still = matchMedia("(prefers-reduced-motion: reduce)").matches;

export function h(tag, props = {}, ...children) {
  const el = document.createElement(tag);
  for (const [name, value] of Object.entries(props)) {
    if (value == null || value === false) continue;
    if (name === "on") for (const [type, fn] of Object.entries(value)) el.addEventListener(type, fn);
    else if (name === "css") for (const [key, v] of Object.entries(value)) el.style.setProperty(key, v);
    else el.setAttribute(name, value === true ? "" : value);
  }
  el.append(...children.flat().filter((c) => c != null && c !== false));
  return el;
}

export function s(tag, props = {}, ...children) {
  const el = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [name, value] of Object.entries(props)) {
    if (name === "on") for (const [type, fn] of Object.entries(value)) el.addEventListener(type, fn);
    else el.setAttribute(name, value);
  }
  el.append(...children);
  return el;
}

export const num = (value, digits = 0) =>
  value == null
    ? "—"
    : Number(value).toLocaleString("tr-TR", { minimumFractionDigits: digits, maximumFractionDigits: digits });

export function duration(ms) {
  if (ms == null) return "—";
  return ms >= 1000 ? `${num(ms / 1000, 2)} sn` : `${num(ms, ms < 10 ? 1 : 0)} ms`;
}

/** The most specific heading of a "Part > Section > Article" breadcrumb. */
export const heading = (path) => path?.split(" > ").at(-1) || "";

/** Plays an entrance. The resting style is always the plain CSS, so nothing depends on it. */
export function anim(el, frames, { duration: ms = 600, delay = 0, easing = "cubic-bezier(.2,.8,.2,1)" } = {}) {
  if (still || !el) return Promise.resolve();
  return el.animate(frames, { duration: ms, delay, easing, fill: "backwards" }).finished.catch(() => {});
}

/** Draws an SVG path that has pathLength="1". */
export const draw = (path, options) =>
  anim(path, [{ strokeDasharray: "1", strokeDashoffset: 1 }, { strokeDasharray: "1", strokeDashoffset: 0 }], {
    duration: 850,
    easing: "ease-in-out",
    ...options,
  });

export function countUp(target, show) {
  if (still || target == null) return show(target);
  const start = performance.now();
  const step = (now) => {
    const t = Math.min(1, Math.max(0, (now - start) / 800));
    show(target * (1 - (1 - t) ** 3));
    if (t < 1) requestAnimationFrame(step);
  };
  requestAnimationFrame(step);
}
