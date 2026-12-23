// Documents: collections, uploads and ingestion status.
import { $, anim, h, num } from "./dom.js";

const STATUS = { PENDING: "Sırada", PROCESSING: "İşleniyor", READY: "Aranabilir", FAILED: "Başarısız" };
const LANGUAGE = { turkish: "Türkçe arama", english: "İngilizce arama", simple: "Karışık dil" };
const waiting = (d) => d.status === "PENDING" || d.status === "PROCESSING";

let api;
let config;
let collection = null;
let timer = 0;
let shown = "";
const failures = new Map(); // failed document id + updated_at -> its last job
const reprocessing = new Set(); // READY documents with a new version in the queue

const visible = () => !$("v-belgeler").hidden;

export async function loadCollections(select) {
  const { items, next_cursor } = await api.collections();
  if (select) collection = select;
  if (!items.some((c) => c.id === collection)) collection = items[0]?.id ?? null;
  for (const id of ["qc", "sc"]) {
    const keep = $(id).value;
    $(id).replaceChildren(...items.map((c) => h("option", { value: c.id }, c.name)));
    if (items.some((c) => c.id === (select || keep))) $(id).value = select || keep;
  }
  $("folders").replaceChildren(
    ...items.map((c) => h("button", {
      class: "folder", type: "button", "aria-pressed": String(c.id === collection),
      on: { click: async () => { $("dmsg").textContent = ""; await loadCollections(c.id); showDocuments(); } },
    }, h("b", {}, c.name), h("span", { class: "dim" }, LANGUAGE[c.ts_config] || c.ts_config))),
    ...(next_cursor ? [h("p", { class: "dim small" }, "İlk 200 koleksiyon gösteriliyor.")] : []));
  $("pick").disabled = !collection;
  return items;
}

async function failure(d) {
  const key = `${d.id} ${d.updated_at}`;
  if (!failures.has(key)) {
    try {
      failures.set(key, (await api.document(d.id)).latest_job);
    } catch {
      return null;
    }
  }
  return failures.get(key);
}

function steps(status) {
  const active = status === "PENDING" ? 0 : 1;
  const state = (i) => (i < active ? "done" : i === active ? "now" : "");
  // The API reports only the status, so the sub-steps are named but never shown as progress.
  return h("ol", { class: "line" },
    h("li", { class: state(0) }, h("b", {}, "Sırada"), "İşçi bekleniyor"),
    h("li", { class: state(1) }, h("b", {}, "İşleniyor"), "Ayrıştır, parçala, göm, indeksle"),
    h("li", { class: state(2) }, h("b", {}, "Aranabilir"), "Tümü birden yayına girer"));
}

function card(d, job, longest) {
  let detail;
  if (waiting(d)) detail = steps(d.status);
  else if (d.status === "FAILED") {
    detail = h("p", { class: "err" }, job?.last_error || d.error_message || "Neden bildirilmedi.", " ",
      job && h("span", { class: "mono" }, `Deneme ${job.attempts}/${job.max_attempts}`));
  } else {
    detail = [
      h("div", { class: "core", css: { width: `${Math.max(12, ((d.page_count || 0) / longest) * 100)}%`, "--pg": `${100 / (d.page_count || 1)}%` } }),
      h("p", { class: "dim near" }, `${num(d.page_count)} sayfa, ${num(d.chunk_count)} parça`, reprocessing.has(d.id) && ". Yeni sürüm işleniyor, şimdilik eski sürüm aranıyor."),
    ];
  }
  return h("article", { class: "doc" }, h("div", { class: "h" }, h("h3", {}, d.filename), h("span", { class: `st ${d.status}` }, STATUS[d.status] || d.status)), detail);
}

async function checkReprocessing() {
  for (const id of [...reprocessing]) {
    try {
      const job = (await api.document(id)).latest_job;
      if (job && job.status !== "QUEUED" && job.status !== "RUNNING") {
        reprocessing.delete(id);
        if (job.status === "FAILED") $("dmsg").textContent = `Yeni sürüm işlenemedi: ${job.last_error || "neden bildirilmedi"}`;
      }
    } catch {
      return; // try again on the next poll
    }
  }
}

export async function showDocuments(entering = true) {
  clearTimeout(timer);
  if (entering) shown = "";
  const id = collection;
  if (!id) return void $("list").replaceChildren(h("p", { class: "dim empty" }, "Başlamak için soldan bir koleksiyon oluştur."));
  let page;
  let again = true;
  try {
    await checkReprocessing();
    page = await api.documents(id);
    const jobs = await Promise.all(page.items.filter((d) => d.status === "FAILED").slice(0, 5).map(async (d) => [d.id, await failure(d)]));
    if (id !== collection) return;
    const signature = JSON.stringify([id, [...reprocessing], page.items.map((d) => [d.id, d.status, d.version])]);
    if (signature !== shown) {
      const first = shown === "";
      shown = signature;
      const byId = new Map(jobs);
      const longest = Math.max(1, ...page.items.map((d) => d.page_count || 0));
      $("list").replaceChildren(
        ...(page.items.length ? page.items.map((d) => card(d, byId.get(d.id), longest)) : [h("p", { class: "dim empty" }, "Bu koleksiyon boş. İlk belgeni yukarıya bırak.")]),
        ...(page.next_cursor ? [h("p", { class: "dim small" }, "İlk 200 belge gösteriliyor.")] : []));
      if (first) document.querySelectorAll(".core").forEach((el, i) => anim(el, [{ transform: "scaleX(0)" }, { transform: "none" }], { delay: Math.min(i, 8) * 80 }));
    }
    again = page.items.some(waiting) || reprocessing.size > 0;
  } catch (error) {
    if (id !== collection) return;
    $("dmsg").textContent = error.message;
    again = error.status === 429 || error.status >= 500;
  }
  // Every call counts against the API's rate limit, so poll only while something is pending.
  if (again && visible()) timer = setTimeout(() => { if (visible() && !document.hidden) showDocuments(false); }, config.poll_seconds * 1000);
}

async function upload(file) {
  if (!file || !collection) return;
  const message = $("dmsg");
  if (!/\.(pdf|md|markdown)$/i.test(file.name)) return void (message.textContent = "Yalnızca PDF ve Markdown yüklenebilir.");
  if (file.size > config.max_upload_mb * 1024 * 1024) return void (message.textContent = `Dosya ${config.max_upload_mb} MB sınırını aşıyor.`);
  message.textContent = `${file.name} yükleniyor…`;
  $("pick").disabled = true;
  try {
    const accepted = await api.upload(collection, file);
    if (accepted.new_version) reprocessing.add(accepted.document_id);
    message.textContent = accepted.new_version
      ? "Yeni sürüm sıraya alındı."
      : accepted.status === "READY" ? "Bu belge zaten yüklü ve aranabilir." : "Belge sıraya alındı.";
    await showDocuments(false);
  } catch (error) {
    message.textContent = error.message;
  } finally {
    $("pick").disabled = false;
  }
}

export function initDocuments(client, settings, onCollections) {
  api = client;
  config = settings;
  $("limit").textContent = `En fazla ${num(config.max_upload_mb)} MB`;
  $("pick").addEventListener("click", () => $("file").click());
  $("file").addEventListener("change", (e) => { upload(e.target.files[0]); e.target.value = ""; });
  const drop = $("drop");
  for (const type of ["dragenter", "dragover", "dragleave", "drop"]) {
    drop.addEventListener(type, (e) => {
      e.preventDefault();
      drop.classList.toggle("over", type === "dragenter" || type === "dragover");
      if (type === "drop") upload(e.dataTransfer.files[0]);
    });
  }
  $("newc").addEventListener("submit", async (e) => {
    e.preventDefault();
    const name = $("cn").value.trim();
    if (!name) return;
    try {
      const created = await api.createCollection(name, $("ct").value);
      $("newc").reset();
      $("dmsg").textContent = "";
      onCollections(await loadCollections(created.id));
      showDocuments();
    } catch (error) {
      $("dmsg").textContent = error.message;
    }
  });
  document.addEventListener("visibilitychange", () => { if (!document.hidden && visible()) showDocuments(false); });
}
