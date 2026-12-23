// Entry point: picks the live or demo client, wires the four views, handles navigation.
import { api as live } from "./api.js";
import { ask, askIntro, drawThreads, initAsk } from "./ask.js";
import { demo, questions, sampleQuery } from "./demo.js";
import { initDocuments, loadCollections, showDocuments } from "./documents.js";
import { $, demoOnly, h, still } from "./dom.js";
import { startGround } from "./ground.js";
import { initMetrics, redrawMetrics, showMetrics } from "./metrics.js";
import { drawFusion, initSearch, search } from "./search.js";

const VIEWS = ["sor", "belgeler", "arama", "olcum"];
// Demo mode is chosen in the address, or fixed in the static export. A failing API never falls back to it.
const isDemo = demoOnly || new URLSearchParams(location.search).has("demo");
const client = isDemo ? demo : live;
let view = "";

function enter(next) {
  view = next;
  for (const name of VIEWS) $(`v-${name}`).hidden = name !== next;
  document.querySelectorAll("nav a").forEach((a) => {
    if (a.hash === `#${next}`) a.setAttribute("aria-current", "page");
    else a.removeAttribute("aria-current");
  });
  document.title = `${document.querySelector("nav a[aria-current]").textContent} | DocuMind`;
  scrollTo(0, 0);
  if (next === "sor") drawThreads();
  if (next === "belgeler") showDocuments();
  if (next === "arama") drawFusion(true);
  if (next === "olcum") showMetrics();
}

function route() {
  const hash = location.hash.slice(1);
  const next = VIEWS.includes(hash) ? hash : "sor";
  if (next === view) return;
  if (view && document.startViewTransition && !still) document.startViewTransition(() => enter(next));
  else enter(next);
}

function initDemo() {
  $("demo-label").hidden = false;
  $("mode").textContent = demoOnly ? "GitHub'daki kaynak kodu" : "Gerçek verilere dön";
  $("mode").setAttribute("href", demoOnly ? "https://github.com/okancolakglu/documind" : "/");
  $("picks").hidden = false;
  const buttons = questions.map((q) => h("button", {
    class: "quiet", type: "button", "aria-pressed": "false",
    on: {
      click: () => {
        buttons.forEach((b) => b.setAttribute("aria-pressed", String(b === buttons[questions.indexOf(q)])));
        $("q").value = q.question;
        ask();
      },
    },
  }, q.label));
  $("picks").append(...buttons);
  $("sq").value = sampleQuery;
  buttons[0].click();
  search(false);
}

function initMotion() {
  startGround($("bg"), still);
  let frame = 0;
  const redraw = new ResizeObserver(() => {
    cancelAnimationFrame(frame);
    frame = requestAnimationFrame(() => { drawThreads(); drawFusion(); redrawMetrics(); });
  });
  for (const id of ["desk", "fusion", "stages"]) redraw.observe($(id));
  document.fonts.ready.then(() => drawThreads());
  if (still) return;
  const root = document.documentElement.style;
  addEventListener("pointermove", (e) => {
    if (e.pointerType !== "mouse") return;
    root.setProperty("--wd", `${100 + 25 * (1 - e.clientX / innerWidth)}%`);
    root.setProperty("--wg", 620 + 230 * (1 - e.clientY / innerHeight));
  }, { passive: true });
}

async function start() {
  initMotion();
  const config = await client.config().catch(() => ({ evidence_threshold: 0.4, max_upload_mb: 50, poll_seconds: 5 }));
  initAsk(client, config);
  initSearch(client, config);
  initMetrics(client);
  initDocuments(client, config, (items) => askIntro(items.length > 0));
  try {
    askIntro((await loadCollections()).length > 0);
  } catch (error) {
    askIntro(false);
    $("result").replaceChildren(h("p", { class: "err" }, error.message));
    $("dmsg").textContent = error.message;
  }
  addEventListener("hashchange", route);
  route();
  if (isDemo) initDemo();
}

start();
