// Search (debug): how the vector and lexical rankings become one.
import { $, anim, draw, duration, h, heading, num, s } from "./dom.js";

const ROWS = 8; // rows drawn per column; the API can return up to 50
const RRF_K = 60; // ADR-0004
const STAGES = { embed: "Gömme", vector: "Vektör", lexical: "Kelime", fusion: "Birleştirme", rerank: "Yeniden sıralama" };

let api;
let threshold = 0.4;
let found = null;
let run = 0;

const place = (hit) => heading(hit.section_path) || hit.document || "Pasaj";

function mark(id) {
  $("fusion").classList.toggle("focus", id != null);
  document.querySelectorAll("[data-k]").forEach((el) => el.classList.toggle("on", el.dataset.k === id));
}
const hover = (id) => ({ mouseenter: () => mark(id), mouseleave: () => mark(), focus: () => mark(id), blur: () => mark() });

export function drawFusion(animate) {
  const svg = $("fusion");
  if (!found || $("v-arama").hidden) return;
  const [vector, lexical, fused] = ["vector", "lexical", "fused"].map((k) => found.stages[k].slice(0, ROWS));
  const width = svg.clientWidth;
  const rows = Math.max(vector.length, lexical.length, fused.length);
  const narrow = width < 620;
  const box = narrow ? width * 0.27 : Math.min(250, width * 0.24);
  const [boxHeight, rowHeight, top] = [38, 50, 42];
  const height = rows ? top + rows * rowHeight : 0;
  svg.setAttribute("height", height);
  svg.setAttribute("viewBox", `0 0 ${width} ${height || 1}`);
  svg.replaceChildren();
  const x = [0, (width - box) / 2, width - box];
  const y = (i) => top + i * rowHeight;

  const connect = (list, x1, x2) => list.forEach((hit, i) => {
    const j = fused.findIndex((f) => f.chunk_id === hit.chunk_id);
    if (j < 0) return;
    const [a, b, middle] = [y(i) + boxHeight / 2, y(j) + boxHeight / 2, (x1 + x2) / 2];
    const path = s("path", { class: "r", "data-k": hit.chunk_id, d: `M${x1} ${a}C${middle} ${a} ${middle} ${b} ${x2} ${b}`, "stroke-width": Math.max(2, 16 - i * 2), pathLength: 1 });
    svg.append(path);
    if (animate) draw(path, { delay: i * 40 });
  });
  connect(vector, x[0] + box, x[1]);
  connect(lexical, x[2], x[1] + box);

  const column = (list, title, k) => {
    if (!list.length) return;
    svg.append(s("text", { x: x[k], y: 18, class: "hd" }, title));
    const score = k === 1 && !narrow && box > 200;
    const letters = Math.floor((box - (score ? 150 : 90)) / 8);
    list.forEach((hit, i) => {
      const name = place(hit);
      const short = name.length > letters ? `${name.slice(0, Math.max(1, letters - 1))}…` : name;
      const node = s("g", { class: `n${k === 1 ? " mid" : ""}`, "data-k": hit.chunk_id, on: hover(hit.chunk_id) },
        s("title", {}, `${hit.document || ""}, ${hit.section_path || name}, sayfa ${hit.page_start}`),
        s("rect", { x: x[k], y: y(i), width: box, height: boxHeight, rx: 2 }),
        s("text", { x: x[k] + 10, y: y(i) + 24, class: "num" }, i + 1),
        s("text", { x: x[k] + (narrow ? 26 : 32), y: y(i) + 24 }, narrow ? `s. ${hit.page_start}` : `${short}, s. ${hit.page_start}`));
      if (score) node.append(s("text", { x: x[k] + box - 10, y: y(i) + 24, "text-anchor": "end", class: "num" }, num(hit.score ?? hit.rrf_score, 4)));
      svg.append(node);
    });
  };
  column(vector, "Vektör", 0);
  column(fused, "RRF", 1);
  column(lexical, narrow ? "Kelime" : "Kelime (tam metin)", 2);
}

function result(hit, i) {
  const best = 2 / (RRF_K + 1);
  const share = (rank) => rank && h("i", { css: { width: `${(1 / (RRF_K + rank) / best) * 100}%` } });
  const parts = [];
  if (hit.rrf_score != null) {
    parts.push(h("div", {}, h("p", { class: "mono dim" }, `RRF ${num(hit.rrf_score, 4)} (vektör ${hit.vector_rank || "yok"}, kelime ${hit.lexical_rank || "yok"})`),
      h("div", { class: "mix", "aria-hidden": "true" }, share(hit.vector_rank), share(hit.lexical_rank))));
  }
  if (hit.rerank_score != null) {
    const width = Math.min(1, Math.max(0, hit.rerank_score)) * 100;
    parts.push(h("div", {}, h("p", { class: "mono dim" }, `Yeniden sıralama ${num(hit.rerank_score, 2)}`),
      h("div", { class: "meter", "aria-hidden": "true", css: { "--th": `${threshold * 100}%` } }, h("i", { css: { width: `${width}%` } }))));
  }
  if (!parts.length) parts.push(h("p", { class: "mono dim" }, `Vektör sırası ${hit.vector_rank ?? hit.rank}`));
  return h("button", { class: "hit", type: "button", "data-k": hit.chunk_id, on: hover(hit.chunk_id) },
    h("div", { class: "head" }, h("b", {}, `${i + 1}. ${place(hit)}`), h("span", { class: "mono dim" }, `s. ${hit.page_start}`)),
    hit.section_path?.includes(" > ") && h("p", { class: "dim small" }, hit.section_path),
    h("p", { class: "pv" }, hit.preview), parts);
}

export async function search(animate = true) {
  const [collection, query] = [$("sc").value, $("sq").value.trim()];
  if (!collection || !query) return void ($("smsg").textContent = collection ? "Bir sorgu yaz." : "Önce bir koleksiyon oluştur.");
  const id = ++run;
  $("sgo").disabled = true;
  try {
    const response = await api.search(collection, query, $("sm").value, Number($("sk").value));
    if (id !== run) return;
    found = response;
    const times = Object.keys(STAGES).filter((k) => found.timings_ms[k] != null).map((k) => `${STAGES[k]} ${duration(found.timings_ms[k])}`).join(", ");
    const lead = !found.results.length
      ? "Hiçbir pasaj bulunamadı."
      : found.stages.fused.length
        ? "Vektör ve kelime araması aynı anda çalışır; iki listede de üstte olan pasaj öne çıkar."
        : "Bu yöntemde kelime araması ve birleştirme yapılmaz.";
    $("smsg").textContent = `${lead} ${times}.`;
    drawFusion(animate);
    $("hits").replaceChildren(...found.results.map(result));
    if (animate) document.querySelectorAll(".hit").forEach((el, i) => anim(el, [{ opacity: 0, translate: "0 26px" }, { opacity: 1, translate: "0 0" }], { duration: 450, delay: 200 + i * 60 }));
  } catch (error) {
    if (id !== run) return;
    found = null;
    $("fusion").replaceChildren();
    $("fusion").setAttribute("height", 0);
    $("hits").replaceChildren();
    $("smsg").textContent = error.status === 404 && error.code !== "collection_not_found"
      ? "Arama incelemesi bu sunucuda kapalı ya da koleksiyon bulunamadı."
      : error.message;
  } finally {
    if (id === run) $("sgo").disabled = false;
  }
}

export function initSearch(client, config) {
  api = client;
  threshold = config.evidence_threshold;
  $("find").addEventListener("submit", (e) => { e.preventDefault(); search(); });
  $("sm").addEventListener("change", () => found && search());
  $("sk").addEventListener("input", () => { $("ko").value = $("sk").value; });
  $("sk").addEventListener("change", () => found && search(false));
}
