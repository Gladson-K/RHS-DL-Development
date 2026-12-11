const state = { meta: null, docs: [], files: [] };

const $ = (sel) => document.querySelector(sel);
const el = (tag, props = {}, ...kids) => {
  const node = Object.assign(document.createElement(tag), props);
  for (const kid of kids) node.append(kid);
  return node;
};

async function api(path, params) {
  const url = new URL(path, window.location.origin);
  if (params) for (const [k, v] of Object.entries(params)) url.searchParams.set(k, v);
  const res = await fetch(url, { headers: { accept: "application/json" } });
  if (!res.ok) {
    let detail = res.statusText;
    try { detail = (await res.json()).error || detail; } catch { /* ignore */ }
    throw new Error(`${res.status}: ${detail}`);
  }
  return res.json();
}

function switchView(name) {
  document.querySelectorAll(".tab").forEach((t) => t.classList.toggle("active", t.dataset.view === name));
  document.querySelectorAll(".view").forEach((v) => v.classList.toggle("active", v.id === `view-${name}`));
}

function initTheme() {
  const saved = localStorage.getItem("console-theme");
  if (saved) document.documentElement.dataset.theme = saved;
  $("#theme-toggle").addEventListener("click", () => {
    const next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
    document.documentElement.dataset.theme = next;
    localStorage.setItem("console-theme", next);
  });
}

function renderCards(meta, health) {
  const cards = [
    ["Status", health.status === "ok" ? "Online" : "Offline"],
    ["Version", meta.version || "—"],
    ["Stack", (meta.stack || []).slice(0, 2).join(" · ") || "—"],
    ["Docs", state.docs.length || "—"],
    ["Files", state.files.length || "—"],
  ];
  const host = $("#meta-cards");
  host.replaceChildren();
  for (const [label, value] of cards) {
    host.append(el("div", { className: "card" },
      el("div", { className: "label", textContent: label }),
      el("div", { className: "value", textContent: String(value) })));
  }
}

function renderUseCases(meta) {
  const useCases = meta.use_cases || [];
  const useList = $("#use-case-list");
  useList.replaceChildren();
  if (!useCases.length) {
    useList.append(el("li", { className: "muted", textContent: "No use cases documented yet." }));
  }
  for (const item of useCases) {
    const li = el("li", { className: "use-item" });
    if (typeof item === "string") {
      li.textContent = item;
    } else {
      if (item.title) li.append(el("strong", { textContent: item.title }));
      if (item.description) li.append(el("span", { textContent: item.description }));
    }
    useList.append(li);
  }

  const models = meta.models || [];
  const modelList = $("#model-list");
  modelList.replaceChildren();
  if (!models.length) {
    modelList.append(el("li", { className: "muted", textContent: "No model links configured." }));
  }
  for (const model of models) {
    const li = el("li", { className: "model-item" });
    const link = el("a", {
      href: model.url,
      target: "_blank",
      rel: "noreferrer noopener",
      textContent: model.name,
    });
    li.append(link);
    if (model.license) li.append(el("span", { className: "chip", textContent: model.license }));
    if (model.note) li.append(el("span", { className: "muted small", textContent: model.note }));
    modelList.append(li);
  }

  const quickStart = meta.quick_start;
  $("#quick-start").textContent = Array.isArray(quickStart)
    ? quickStart.join("\n")
    : quickStart || "No quick-start command documented.";
}

function renderOverview(meta) {
  $("#repo-name").textContent = `${meta.name} Console`;
  $("#repo-tagline").textContent = meta.tagline || "Local read-only dashboard";
  $("#repo-description").textContent = meta.description || "No description provided.";
  $("#footer-note").textContent = meta.footer || "Read-only local console · synthetic/demo data only";
  document.title = `${meta.name} Console`;
  if (meta.accent) document.documentElement.style.setProperty("--project-accent", meta.accent);
  renderUseCases(meta);

  const links = $("#repo-links");
  links.replaceChildren();
  for (const [label, href] of Object.entries(meta.links || {})) {
    if (!href) continue;
    links.append(el("a", { href, target: "_blank", rel: "noreferrer noopener", textContent: label }));
  }

  const stack = $("#repo-stack");
  stack.replaceChildren();
  if (meta.domain) stack.append(el("span", { className: "chip", textContent: meta.domain }));
  for (const item of meta.stack || []) stack.append(el("span", { className: "chip", textContent: item }));

  const notice = $("#repo-safety");
  if (meta.safety) {
    notice.hidden = false;
    notice.textContent = meta.safety;
  }

  const checks = $("#check-list");
  checks.replaceChildren();
  for (const cmd of meta.checks || []) checks.append(el("li", { textContent: cmd }));
}

function renderDocsList(filter = "") {
  const list = $("#doc-list");
  list.replaceChildren();
  const q = filter.toLowerCase();
  let shown = 0;
  for (const path of state.docs) {
    if (q && !path.toLowerCase().includes(q)) continue;
    const li = el("li", { textContent: path, title: path });
    li.addEventListener("click", () => openDoc(path, li));
    list.append(li);
    if (++shown >= 400) break;
  }
  if (!shown) list.append(el("li", { className: "muted", textContent: "No documents found." }));
}

async function openDoc(path, node) {
  document.querySelectorAll("#doc-list li").forEach((li) => li.classList.remove("active"));
  node?.classList.add("active");
  $("#doc-title").textContent = path;
  $("#doc-body").textContent = "Loading…";
  try {
    const data = await api("/api/file", { rel: path });
    $("#doc-meta").textContent = `${data.size.toLocaleString()} bytes`;
    $("#doc-body").textContent = data.content;
  } catch (err) {
    $("#doc-body").textContent = String(err);
    $("#doc-body").classList.add("error");
  }
}

function renderFilesList(filter = "") {
  const list = $("#file-list");
  list.replaceChildren();
  const q = filter.toLowerCase();
  let shown = 0;
  for (const path of state.files) {
    if (q && !path.toLowerCase().includes(q)) continue;
    const li = el("li", { textContent: path, title: path });
    li.addEventListener("click", () => openFile(path, li));
    list.append(li);
    if (++shown >= 400) break;
  }
  if (!shown) list.append(el("li", { className: "muted", textContent: "No files found." }));
}

async function openFile(path, node) {
  document.querySelectorAll("#file-list li").forEach((li) => li.classList.remove("active"));
  node?.classList.add("active");
  $("#file-title").textContent = path;
  $("#file-body").textContent = "Loading…";
  try {
    const data = await api("/api/file", { rel: path });
    $("#file-meta").textContent = `${data.size.toLocaleString()} bytes`;
    $("#file-body").textContent = data.content;
  } catch (err) {
    $("#file-body").textContent = String(err);
  }
}

async function runSearch(q) {
  const list = $("#search-results");
  list.replaceChildren();
  if (!q.trim()) return;
  try {
    const data = await api("/api/search", { q });
    if (!data.hits.length) {
      list.append(el("li", { className: "muted", textContent: "No matches." }));
      return;
    }
    for (const hit of data.hits) {
      const li = el("li", { textContent: hit.path });
      li.addEventListener("click", () => { switchView("files"); openFile(hit.path); });
      list.append(li);
    }
  } catch (err) {
    list.append(el("li", { className: "error", textContent: String(err) }));
  }
}

async function boot() {
  initTheme();
  document.querySelectorAll(".tab").forEach((tab) =>
    tab.addEventListener("click", () => switchView(tab.dataset.view)));

  try {
    const [health, meta] = await Promise.all([api("/api/health"), api("/api/meta")]);
    state.meta = meta;
    const badge = $("#health");
    badge.textContent = health.status === "ok" ? "API online" : "API offline";
    badge.className = `pill ${health.status === "ok" ? "ok" : "bad"}`;
    $("#footer-root").textContent = meta.repo || "";
    renderOverview(meta);

    const [docs, tree] = await Promise.all([api("/api/docs"), api("/api/tree")]);
    state.docs = docs.docs;
    state.files = tree.files;
    renderCards(meta, health);
    renderDocsList();
    renderFilesList();
  } catch (err) {
    const badge = $("#health");
    badge.textContent = "API offline";
    badge.className = "pill bad";
    $("#repo-description").textContent = `Could not reach the backend: ${err}`;
  }

  $("#doc-filter").addEventListener("input", (e) => renderDocsList(e.target.value));
  $("#file-filter").addEventListener("input", (e) => renderFilesList(e.target.value));
  let timer;
  $("#search-input").addEventListener("input", (e) => {
    clearTimeout(timer);
    const value = e.target.value;
    timer = setTimeout(() => runSearch(value), 220);
  });
}

boot();
