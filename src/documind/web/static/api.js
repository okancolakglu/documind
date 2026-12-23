// The live API, reached through this page's own server: it adds the API key (ADR-0017).

const BASE = "/api";

const MESSAGES = {
  api_unreachable: "API'ye ulaşılamıyor. Sunucunun çalıştığını kontrol et.",
  api_timeout: "API zamanında yanıt vermedi. Biraz sonra tekrar dene.",
  payload_too_large: "Dosya yükleme sınırını aşıyor.",
};

export class ApiError extends Error {
  constructor(status, code, message) {
    super(message);
    this.status = status;
    this.code = code;
  }
}

function describe(response, error) {
  if (response.status === 429) {
    return `Çok fazla istek gönderildi. ${response.headers.get("Retry-After") || 60} saniye sonra tekrar dene.`;
  }
  if (response.status === 401) return "API anahtarı eksik ya da geçersiz. Sunucudaki UI_API_KEY ayarını kontrol et.";
  if (response.status === 413) return MESSAGES.payload_too_large;
  if (response.status === 415) return "Dosya geçerli bir PDF ya da UTF-8 Markdown değil.";
  return MESSAGES[error?.code] || error?.message || `Sunucu ${response.status} yanıtını verdi.`;
}

async function call(path, options = {}) {
  let response;
  try {
    response = await fetch(BASE + path, options);
  } catch {
    throw new ApiError(0, "offline", "Arayüz sunucusuna ulaşılamıyor.");
  }
  const body = await response.json().catch(() => null);
  if (!response.ok) throw new ApiError(response.status, body?.error?.code, describe(response, body?.error));
  return body;
}

const UI = { "X-DocuMind-UI": "1" };
const post = (path, body) =>
  call(path, { method: "POST", headers: { ...UI, "Content-Type": "application/json" }, body: JSON.stringify(body) });
const id = encodeURIComponent;

export const api = {
  config: () => call("/config"),
  evaluation: () => call("/evaluation"),
  collections: () => call("/v1/collections"),
  createCollection: (name, ts_config) => post("/v1/collections", { name, ts_config }),
  documents: (collection) => call(`/v1/collections/${id(collection)}/documents`),
  document: (document) => call(`/v1/documents/${id(document)}`),
  upload(collection, file) {
    const form = new FormData();
    form.append("file", file);
    return call(`/v1/collections/${id(collection)}/documents`, { method: "POST", headers: UI, body: form });
  },
  query: (collection_id, question, mode) => post("/v1/query", { collection_id, question, mode }),
  search: (collection_id, query, mode, top_k) => post("/v1/search", { collection_id, query, mode, top_k }),
  metrics: (window) => call(`/v1/metrics?window=${id(window)}`),
};
