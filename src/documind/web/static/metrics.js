// Metrics: live aggregates from GET /v1/metrics and the frozen evaluation report.
import { $, anim, countUp, draw, duration, h, num, s } from "./dom.js";

const POLL_MS = 15000;
const WINDOWS = [["1h", "Son 1 saat"], ["24h", "Son 24 saat"], ["7d", "Son 7 gün"]];
const VERDICT = {
  PASSED: ["Cevaplandı", "var(--ok)"], NO_EVIDENCE: ["Kanıt yok", "var(--no)"], NOT_ANSWERABLE: ["Cevap belgede yok", "#c9543a"],
  CITATION_FAILED: ["Alıntı doğrulanamadı", "#8e3d2c"], NUMERIC_MISMATCH: ["Sayı uyuşmadı", "#6d3023"], SCHEMA_INVALID: ["Geçersiz çıktı", "#7b8583"],
  BLOCKED_INPUT: ["Girdi engellendi", "var(--stop)"], OUTPUT_LEAK: ["Çıktı engellendi", "#b9b08c"],
};
const STAGES = [["llm", "Dil modeli"], ["rerank", "Sıralama"], ["vector", "Vektör"], ["embed", "Gömme"], ["lexical", "Kelime"]];
const CONFIGS = [["vector", "Vektör"], ["hybrid", "Hibrit"], ["hybrid_rerank", "Hibrit + sıralama"]];

let api;
let range = "24h";
let current = null;
let report = null;
let timer = 0;
const readings = {}; // window -> p95 values read while this page is open

const visible = () => !$("v-olcum").hidden;

function drawSpark() {
  const svg = $("spark");
  const values = readings[range] || [];
  svg.replaceChildren();
  if (values.length < 2) return null;
  const width = svg.clientWidth;
  const [low, high] = [Math.min(...values), Math.max(...values)];
  const x = (i) => (i / (values.length - 1)) * (width - 12) + 6;
  const y = (v) => (high === low ? 46 : 72 - ((v - low) / (high - low)) * 52);
  svg.setAttribute("viewBox", `0 0 ${width} 90`);
  const line = s("path", { d: values.map((v, i) => `${i ? "L" : "M"}${x(i)} ${y(v)}`).join(""), fill: "none", stroke: "#171b1c", "stroke-width": 2.5, "stroke-linejoin": "round", pathLength: 1 });
  svg.append(line, s("circle", { cx: x(values.length - 1), cy: y(values.at(-1)), r: 5, fill: "#171b1c" }));
  return line;
}

function drawStages() {
  if (!current) return;
  const svg = $("stages");
  const width = svg.clientWidth;
  const [left, right] = [width < 480 ? 84 : 130, width - 64];
  const x = (ms) => left + ((right - left) * Math.log10(Math.min(1e5, Math.max(ms, 1)))) / 5;
  svg.setAttribute("viewBox", `0 0 ${width} 270`);
  svg.replaceChildren();
  for (const ms of [1, 10, 100, 1000, 10000, 100000]) {
    svg.append(s("path", { d: `M${x(ms)} 6V232`, stroke: "#353c3e" }), s("text", { x: x(ms), y: 254, "text-anchor": "middle" }, ms >= 1000 ? `${ms / 1000} sn` : ms));
  }
  STAGES.forEach(([key, name], i) => {
    const p = current.latency_ms[`${key}_ms`];
    const y = 28 + i * 45;
    svg.append(s("text", { x: 0, y: y + 5, class: "v" }, name));
    if (p?.p50 == null) return void svg.append(s("text", { x: left + 8, y: y + 5 }, "Çalışmadı"));
    svg.append(
      s("path", { d: `M${x(p.p50)} ${y}H${x(p.p99)}`, stroke: "#a7b0ae", "stroke-width": 3 }),
      s("circle", { cx: x(p.p50), cy: y, r: 6, fill: "#15181a", stroke: "#eef1ee", "stroke-width": 3 }),
      s("circle", { cx: x(p.p95), cy: y, r: 7, fill: "#eef1ee" }),
      s("path", { d: `M${x(p.p99)} ${y - 9}v18`, stroke: "#eef1ee", "stroke-width": 3 }),
      s("text", { x: Math.min(x(p.p99) + 10, width - 62), y: y + 5, class: "v" }, duration(p.p95)));
  });
}

function drawHits() {
  const svg = $("hit5");
  if (!report || !svg) return;
  const width = svg.clientWidth;
  const narrow = width < 620;
  const [left, right] = [narrow ? 0 : 210, width - 46];
  const x = (v) => left + ((right - left) * (v - 0.2)) / 0.8;
  svg.setAttribute("viewBox", `0 0 ${width} 330`);
  svg.replaceChildren();
  for (const v of [0.2, 0.4, 0.6, 0.8, 1]) {
    svg.append(s("path", { d: `M${x(v)} 12V292`, stroke: "#353c3e" }), s("text", { x: x(v), y: 314, "text-anchor": v === 0.2 && narrow ? "start" : "middle" }, num(v, 1)));
  }
  CONFIGS.forEach(([key, name], i) => {
    const y = 38 + i * 92;
    svg.append(s("text", { x: 0, y: narrow ? y - 14 : y + 16, class: "v" }, name));
    [["qa_v1", y, "#a7b0ae", "bilinen"], ["holdout", y + 30, "#ff7657", "yeni"]].forEach(([set, at, colour, label]) => {
      const { mean, low, high } = report.datasets[set].hit5[key];
      const flip = mean > (narrow ? 0.88 : 0.93);
      svg.append(
        s("path", { d: `M${x(low)} ${at}H${x(high)}`, stroke: colour, "stroke-width": 3, opacity: 0.55 }),
        s("circle", { cx: x(mean), cy: at, r: 9, fill: colour }),
        s("text", { x: x(mean) + (flip ? -15 : 15), y: at + 5, "text-anchor": flip ? "end" : "start", class: "v", stroke: "#15181a", "stroke-width": 5, "paint-order": "stroke" }, `${num(mean, 2)} ${label}`));
    });
  });
}

export function redrawMetrics() {
  if (!visible()) return;
  drawSpark();
  drawStages();
  drawHits();
}

function showEvaluation() {
  const { qa_v1: dev, holdout } = report.datasets;
  const best = "hybrid_rerank";
  const judge = report.judge;
  const on = new Date(report.created).toLocaleDateString("tr-TR", { day: "numeric", month: "long", year: "numeric" });
  $("eval").replaceChildren(
    h("h2", {}, `Kanıtı bulma: bilinen sorularda ${num(dev.hit5[best].mean, 2)}, yeni sorularda ${num(holdout.hit5[best].mean, 2)}`),
    h("p", {}, `Tam yöntemin doğru sayfayı ilk 5 pasaj arasında bulma oranı. Bilinen ${num(dev.hit5[best].n)} soru geliştirmede kullanıldı, ${num(holdout.hit5[best].n)} soru sonradan yazıldı. Örneklem küçük ve güven aralıkları geniş: yöntemler arasında kesin bir üstünlük kanıtlanmadı.`),
    s("svg", { id: "hit5", class: "plot", height: 330, role: "img", "aria-label": "Yöntem ve soru setine göre Hit@5, yüzde 95 güven aralıklarıyla" }),
    h("h3", { class: "sub far" }, "Cevaplama ve reddetme kararının doğruluğu"),
    h("table", {},
      h("thead", {}, h("tr", {}, ["Yöntem", "Bilinen sorular", "Yeni sorular"].map((t) => h("th", { scope: "col" }, t)))),
      h("tbody", {}, CONFIGS.map(([key, name]) => h("tr", {}, h("td", {}, name), h("td", {}, num(dev.abstention[key].mean, 2)), h("td", {}, num(holdout.abstention[key].mean, 2)))))),
    h("div", { class: "judge" }, h("p", { class: "big" }, `${judge.caught} / ${judge.human_against}`),
      h("div", {}, h("h3", { class: "sub" }, `Yapay zekâ hakem, insanın bulduğu ${judge.human_against} hatadan ${judge.caught} tanesini yakaladı`),
        h("p", { class: "dim note" }, `Hakem puanları bu yüzden ek bilgidir ve üst sınır olarak okunmalıdır: sadakat ${num(judge.scores.faithfulness, 2)}, bağlam kapsaması ${num(judge.scores.context_recall, 2)}, cevap ilgisi ${num(judge.scores.answer_relevancy, 2)}. İnsan ${judge.labelled} örneği etiketledi, uyum katsayısı (kappa) ${num(judge.kappa, 2)}.`))),
    h("p", { class: "dim small" }, `Dondurulmuş değerlendirme raporu, ${on}. Çizgiler %95 güven aralığıdır.`));
  drawHits();
}

function show(m, animate) {
  current = m;
  const total = m.latency_ms.total_ms;
  if (total.p95 != null) readings[range] = [...(readings[range] || []), total.p95].slice(-24);
  const big = (v) => {
    if (v == null) $("p95").replaceChildren("—");
    else $("p95").replaceChildren(num(v >= 1000 ? v / 1000 : v, v >= 1000 ? 2 : 0), h("small", {}, v >= 1000 ? "sn" : "ms"));
  };
  if (animate) countUp(total.p95, big);
  else big(total.p95);
  $("p95n").textContent = m.queries ? `p50 ${duration(total.p50)}, p99 ${duration(total.p99)}. ${num(m.queries)} sorgu.` : "Bu aralıkta sorgu yok.";

  const rate = h("p", { class: "big" });
  const setRate = (v) => { rate.textContent = v == null ? "—" : `%${num(v * 100)}`; };
  const c = m.cache;
  const unknown = m.cost.unknown_cost_queries;
  $("side").replaceChildren(
    h("div", { class: "tile" }, h("h2", { class: "sub" }, "Önbellekten gelen"), rate,
      h("p", { class: "dim" }, `${num(c.lookups)} bakışta aynı soru ${num(c.exact_hits)}, benzer soru ${num(c.semantic_hits)} kez bulundu.`,
        c.shadow_lookups > 0 && ` Gözlem modundaki benzer soru önbelleği ${num(c.shadow_would_hits)} kez daha cevap verebilirdi.`)),
    h("div", { class: "tile" }, h("h2", { class: "sub" }, "Dil modeli maliyeti"), h("p", { class: "big" }, `$${num(m.cost.total_usd, 2)}`),
      h("p", { class: "dim" }, `${num(m.cost.llm_calls)} çağrı.`, unknown > 0 && ` ${num(unknown)} sorgunun fiyatı bilinmiyor ve toplama dahil değil.`)));
  if (animate) countUp(c.hit_rate, setRate);
  else setRate(c.hit_rate);

  const verdicts = Object.entries(m.verdicts).sort((a, b) => b[1] - a[1]);
  const swatch = (key, css = {}) => h("i", { class: /BLOCKED|LEAK/.test(key) ? "hatch" : null, css: { "--c": VERDICT[key]?.[1] || "#7b8583", ...css } });
  $("split").replaceChildren(...verdicts.map(([key, n]) => swatch(key, { flex: `${n} 0 0` })));
  $("key").replaceChildren(...verdicts.map(([key, n]) => h("li", {}, swatch(key), VERDICT[key]?.[0] || key, h("b", {}, `${num(n)} (%${num((n / m.queries) * 100)})`))));
  const line = drawSpark();
  drawStages();
  if (animate) {
    if (line) draw(line, { duration: 1100 });
    [...$("split").children].forEach((el, i) => anim(el, [{ transform: "scaleX(0)" }, { transform: "none" }], { delay: i * 70 }));
  }
}

function drawWindows() {
  $("win").replaceChildren(...WINDOWS.map(([key, name]) => h("button", {
    class: "quiet", type: "button", id: `w-${key}`, "aria-pressed": String(key === range),
    on: { click: () => { range = key; drawWindows(); $(`w-${key}`).focus(); showMetrics(); } },
  }, name)));
}

export async function showMetrics(animate = true) {
  clearTimeout(timer);
  const asked = range;
  if (!report) {
    api.evaluation().then((r) => { report = r; showEvaluation(); }, () => {
      $("eval").replaceChildren(h("p", {}, "Değerlendirme raporu bu sunucuda bulunamadı."));
    });
  }
  let again = true;
  try {
    const m = await api.metrics(asked);
    if (asked !== range) return;
    $("mmsg").hidden = true;
    $("live").hidden = false;
    show(m, animate);
  } catch (error) {
    if (asked !== range) return;
    const denied = error.status === 401 || error.status === 403;
    $("mmsg").textContent = denied ? "Canlı metrikler yönetici anahtarı ister. Sunucuda UI_ADMIN_API_KEY ayarlı değil ya da geçersiz." : error.message;
    $("mmsg").hidden = false;
    $("live").hidden = !current;
    again = !denied;
  }
  if (again) timer = setTimeout(() => { if (visible() && !document.hidden) showMetrics(false); }, POLL_MS);
}

export function initMetrics(client) {
  api = client;
  drawWindows();
  document.addEventListener("visibilitychange", () => { if (!document.hidden && visible()) showMetrics(false); });
}
