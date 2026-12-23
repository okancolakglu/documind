// Ask: the answer, its verdict, the evidence sheets and the threads between them.
import { $, anim, draw, duration, h, heading, num, s, still } from "./dom.js";

const VERDICTS = {
  PASSED: ["ok", "Cevaplandı", "Her alıntı kaynağında bulundu ve doğrulandı."],
  NO_EVIDENCE: ["no", "Reddedildi", "Hiçbir pasaj kanıt eşiğini geçemedi, bu yüzden dil modeli hiç çağrılmadı."],
  NOT_ANSWERABLE: ["no", "Reddedildi", "Dil modeli bulunan pasajları okudu, ama bu sorunun cevabını onlarda bulamadı."],
  CITATION_FAILED: ["no", "Reddedildi", "Cevaptaki alıntılar kaynakta bulunamadı, bu yüzden cevap gösterilmiyor."],
  NUMERIC_MISMATCH: ["no", "Reddedildi", "Cevaptaki sayılar kaynaklarda geçmiyor, bu yüzden cevap gösterilmiyor."],
  BLOCKED_INPUT: ["stop", "Engellendi", "Soru, sistemi yönlendirme girişimine benziyor ya da çok uzun. Arama yapılmadı."],
  OUTPUT_LEAK: ["stop", "Engellendi", "Cevap korunan talimatları içeriyordu ve gösterilmedi."],
  SCHEMA_INVALID: ["no", "Cevap üretilemedi", "Model, onarım denemesinden sonra da geçerli bir çıktı vermedi."],
};
const CACHE = { MISS: "Yok, yeni cevap", EXACT_HIT: "Aynı soru, hazır cevap", SEMANTIC_HIT: "Benzer soru, hazır cevap", BYPASS: "Kullanılmadı" };
const STAGES = { embed: "Gömme", vector: "Vektör", lexical: "Kelime", fusion: "Birleştirme", rerank: "Yeniden sıralama", llm: "Dil modeli", llm_repair: "Onarım" };

function icon(kind) {
  const svg = s("svg", { viewBox: "0 0 58 58", fill: "none", stroke: "currentColor", "stroke-width": 4, "aria-hidden": "true" });
  const paths = {
    ok: ["M29 4a25 25 0 1 1 0 50a25 25 0 1 1 0-50", "M17 30l9 9 17-20"],
    no: ["M8 52V8M50 52V8M4 52h50", "M14 14v32M22 14v32M29 14v32M36 14v32M44 14v32M10 30h38"],
    stop: ["M29 4l22 8v16c0 14-9 22-22 27C16 50 7 42 7 28V12z", "M20 20l18 18M38 20L20 38"],
  };
  svg.append(...paths[kind].map((d) => s("path", { d })));
  return svg;
}

let api;
let threshold = 0.4;
let links = []; // [{ chip, sheet, path }]
let run = 0;
const pages = new Map(); // document id -> page count; one lookup per document

const pagesLabel = (c) => (c.page_end && c.page_end !== c.page_start ? `${c.page_start}-${c.page_end}` : `${c.page_start}`);

async function pageCount(id) {
  if (!pages.has(id)) {
    try {
      pages.set(id, (await api.document(id)).page_count);
    } catch {
      return null;
    }
  }
  return pages.get(id);
}

function focusLink(index) {
  $("threads").classList.toggle("focus", index != null);
  links.forEach((link, i) => [link.chip, link.sheet, link.path].forEach((el) => el?.classList.toggle("on", i === index)));
}

export function drawThreads(animate) {
  const svg = $("threads");
  svg.replaceChildren();
  if ($("v-sor").hidden) return;
  const origin = $("desk").getBoundingClientRect();
  const stacked = innerWidth <= 1000;
  links.forEach((link, i) => {
    const from = link.chip.getBoundingClientRect();
    const to = link.sheet.querySelector(".ruler i").getBoundingClientRect();
    const [x1, y1] = [(stacked ? from.left : from.right) - origin.left, from.top + from.height / 2 - origin.top];
    const [x2, y2] = [to.left - origin.left, to.top + to.height / 2 - origin.top];
    const side = x1 - 14 - i * 4;
    const d = stacked
      ? `M${x1} ${y1}C${side} ${y1} ${side} ${y2} ${x2} ${y2}`
      : `M${x1} ${y1}C${x1 + (x2 - x1) * 0.55} ${y1} ${x1 + (x2 - x1) * 0.35} ${y2} ${x2} ${y2}`;
    link.path = s("path", { d, pathLength: 1 });
    svg.append(link.path, s("circle", { cx: x1, cy: y1, r: 4 }));
    if (animate) draw(link.path, { delay: i * 150 });
  });
}

const fact = (name, value) => h("div", {}, h("dt", { class: "dim" }, name), h("dd", { class: "mono" }, value));

function proof(r, colour) {
  const score = r.top_rerank_score;
  const passed = score != null && score >= threshold;
  const at = Math.min(1, Math.max(0, score ?? 0)) * 100;
  const gate = h("div", { class: "gate", css: { "--c": colour, "--th": `${threshold * 100}%` } },
    h("div", { class: "t" }), h("div", { class: "d d1" }), h("div", { class: "d d2" }),
    score != null && h("div", { class: "p", css: { left: `${at}%` } }),
    h("span", { class: "mono dim l" }, "0"), h("span", { class: "mono dim r" }, "1"));
  const title = score == null
    ? r.guardrail_verdict === "BLOCKED_INPUT" ? "Kanıt kapısına ulaşmadı" : "Kanıt puanı yok"
    : `${passed ? "Kanıt kapısından geçti" : "Kanıt kapısında durdu"}: ${num(score, 2)}`;
  const gateNote = score == null && r.guardrail_verdict !== "BLOCKED_INPUT"
    ? "Bu puanı yalnızca yeniden sıralama üretir."
    : `En iyi pasajın puanı ${num(threshold, 2)} eşiğine ulaşmalı.`;

  const timings = Object.keys(STAGES).filter((k) => r.timings[k] != null).map((k) => [STAGES[k], r.timings[k]]);
  const longest = Math.max(1, ...timings.map(([, ms]) => ms));
  const hit = r.cache_status === "EXACT_HIT" || r.cache_status === "SEMANTIC_HIT";
  const bars = timings.length
    ? h("div", { class: "bars" }, timings.flatMap(([name, ms]) => [
        h("span", {}, name), h("i", { css: { width: `${(ms / longest) * 100}%` } }), h("span", { class: "mono dim" }, duration(ms)),
      ]))
    : h("p", { class: "dim near" }, hit ? "Doğrulanmış cevap önbellekten geldi." : "Arama ve dil modeli çalışmadı.");

  $("proof").replaceChildren(
    h("div", {}, h("h3", {}, title), gate, h("p", { class: "dim near" }, gateNote)),
    h("div", {}, h("h3", {}, `Toplam süre: ${duration(r.timings.total)}`), bars),
    h("div", {}, h("h3", {}, "Kayıt"), h("dl", { class: "facts" },
      fact("Önbellek", CACHE[r.cache_status] || r.cache_status),
      fact("Model", r.usage?.model || (r.llm_called ? "—" : "Çağrılmadı")),
      fact("Token", r.usage ? `${num(r.usage.prompt_tokens)} + ${num(r.usage.completion_tokens)}` : "—"),
      fact("Maliyet", r.est_cost_usd == null ? "Bilinmiyor" : `$${num(r.est_cost_usd, 4)}`),
      fact("İstek", r.request_id || "—"))));
  requestAnimationFrame(() => gate.classList.toggle("open", passed));
  anim(gate.querySelector(".p"), [{ left: 0 }, { left: `${at}%` }], { duration: 900 });
  document.querySelectorAll(".bars i").forEach((bar, i) => anim(bar, [{ transform: "scaleX(0)" }, { transform: "none" }], { delay: i * 60 }));
}

function sheet(citation, index, count) {
  const position = count ? Math.min(96, ((citation.page_start - 1) / count) * 100) : 0;
  return h("article", { class: "sheet", on: { mouseenter: () => focusLink(index), mouseleave: () => focusLink() } },
    h("div", { class: "ruler", "aria-hidden": "true" }, h("i", { css: { top: `${position}%` } })),
    h("h3", {}, citation.document_name || "Adsız belge"),
    h("p", { class: "mono" }, `${citation.source_id}, sayfa ${pagesLabel(citation)}${count ? ` / ${count}` : ""}`),
    h("q", {}, h("span", {}, citation.quote)),
    citation.section_path && h("p", { class: "mono" }, citation.section_path));
}

const emptySheet = (kind, title, text) =>
  h("div", { class: "void", css: { "--c": kind ? `var(--${kind})` : "var(--dim)" } }, kind && icon(kind), h("b", {}, title), text);

async function show(r, id) {
  const [kind, word, why] = VERDICTS[r.guardrail_verdict] || ["no", r.guardrail_verdict, "Bilinmeyen karar."];
  const counts = await Promise.all(r.citations.map((c) => pageCount(c.document_id)));
  if (id !== run) return;
  const chips = r.citations.map((c, i) =>
    h("button", {
      class: "cite", type: "button",
      on: {
        mouseenter: () => focusLink(i), mouseleave: () => focusLink(), focus: () => focusLink(i), blur: () => focusLink(),
        click: () => links[i].sheet.scrollIntoView({ block: "nearest", behavior: still ? "auto" : "smooth" }),
      },
    }, h("span", {}, h("b", {}, `${c.source_id}  `), heading(c.section_path) || c.document_name || "Kaynak"), h("span", { class: "mono dim" }, `s. ${pagesLabel(c)}`)));
  const verdict = h("div", { class: "verdict", css: { "--c": `var(--${kind})` } }, icon(kind), h("b", {}, word));
  const answer = h("p", { class: "answer" }, r.answer);
  $("result").replaceChildren(verdict, h("p", { class: "why" }, why, " ", h("span", { class: "mono" }, r.guardrail_verdict)), answer, h("div", { class: "cites" }, chips));

  const sheets = r.citations.map((c, i) => sheet(c, i, counts[i]));
  links = chips.map((chip, i) => ({ chip, sheet: sheets[i], path: null }));
  const none = kind === "stop"
    ? emptySheet(kind, r.guardrail_verdict === "BLOCKED_INPUT" ? "Belgelere hiç bakılmadı" : "Cevap gösterilmedi", "İstek güvenlik kontrolünde durduruldu.")
    : emptySheet(kind, "Gösterilecek kanıt yok", "DocuMind kaynak gösteremediği bir cevabı sunmaz.");
  $("sheets").replaceChildren(...(sheets.length ? sheets : [none]));
  proof(r, `var(--${kind})`);

  anim(verdict.lastChild, [{ fontStretch: "62%", opacity: 0 }, { fontStretch: "112%", opacity: 1 }]);
  anim(verdict.firstChild, [{ transform: kind === "no" ? "translateY(-26px)" : "scale(.4)" }, { transform: "none" }], { easing: "cubic-bezier(.3,1.6,.5,1)" });
  anim(answer, [{ opacity: 0, transform: "translateY(8px)" }, { opacity: 1, transform: "none" }], { delay: 150 });
  document.querySelectorAll(".sheet q span").forEach((q, i) => anim(q, [{ backgroundSize: "0% 82%" }, { backgroundSize: "100% 82%" }], { duration: 800, delay: 600 + i * 180 }));
  $("threads").replaceChildren();
  await Promise.all(sheets.map((el, i) => anim(el, [{ opacity: 0, translate: "0 50px" }, { opacity: 1, translate: "0 0" }], { delay: i * 140 })));
  if (id === run) drawThreads(true);
}

export async function ask() {
  const question = $("q").value.trim();
  if (!question || !$("qc").value) return void $("q").focus();
  const id = ++run;
  links = [];
  drawThreads();
  $("go").disabled = true;
  $("proof").replaceChildren();
  $("result").replaceChildren(h("p", { class: "dim" }, "Cevap bekleniyor…"));
  const waiting = emptySheet(null, "Kanıt bekleniyor", "Sonuç tek seferde gelir.");
  waiting.classList.add("wait");
  $("sheets").replaceChildren(waiting);
  try {
    const response = await api.query($("qc").value, question, $("qm").value);
    if (id === run) await show(response, id);
  } catch (error) {
    if (id !== run) return;
    $("result").replaceChildren(h("p", { class: "err" }, error.message));
    $("sheets").replaceChildren(emptySheet(null, "Bir karar üretilmedi", "Soru cevaplanmadı ya da reddedilmedi."));
  } finally {
    if (id === run) $("go").disabled = false;
  }
}

/** The state before the first question. */
export function askIntro(hasCollections) {
  if (run) return;
  $("go").disabled = !hasCollections;
  $("result").replaceChildren(h("p", { class: "dim note" }, hasCollections
    ? "Cevap, dayandığı alıntılarla birlikte gelir. Belgelerde kanıt yoksa DocuMind tahmin etmez, reddeder."
    : "Henüz koleksiyon yok. Önce Belgeler ekranında bir koleksiyon oluştur ve belge yükle."));
  $("sheets").replaceChildren(emptySheet(null, "Kanıtlar burada görünür", "Her alıntı, kaynağındaki sayfaya bağlanır."));
}

export function initAsk(client, config) {
  api = client;
  threshold = config.evidence_threshold;
  $("ask").addEventListener("submit", (e) => { e.preventDefault(); ask(); });
  $("q").addEventListener("keydown", (e) => {
    if (e.key === "Enter" && (e.ctrlKey || e.metaKey) && !$("go").disabled) { e.preventDefault(); ask(); }
  });
}
