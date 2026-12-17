// Asset library (game-plan.md section 12, WP-C): search the local catalog, download an asset in the background
// (the server also builds its game data to prove it is playable), then load it into the sandbox.
const PAGE = 60;
const el = (tag, props = {}, ...kids) => { const n = Object.assign(document.createElement(tag), props); n.append(...kids); return n; };

async function api(path, body) {
  const r = await fetch(path, body === undefined ? {} : { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  if (!r.ok) throw new Error(`${r.status} ${r.statusText}`);
  return r.json();
}

export function install(ctx) {
  const { G } = ctx;
  const st = { q: "", rows: [], total: 0, synced: true, job: null, timer: null, token: 0, error: "" };

  const open = el("button", { id: "library-open", textContent: "Library…", title: "Download new objects and load them" });
  const search = el("input", { type: "search", placeholder: "Search by name, e.g. TV", autocomplete: "off" });
  const count = el("span", { className: "lib-count" });
  const status = el("div", { className: "lib-status", role: "status" });
  const list = el("ul", { className: "lib-list" });
  const more = el("button", { className: "lib-more", textContent: "Show more" });
  const close = el("button", { className: "lib-close", textContent: "✕", title: "Close" });
  const dialog = el("dialog", { id: "library-dialog" },
    el("header", {}, el("h2", { textContent: "Object library" }), count, close),
    search, status, list, more);
  document.getElementById("slot-library").append(open);
  document.body.append(dialog);

  const busy = () => G.mode === "loading";
  const jobActive = () => st.job && !["done", "error"].includes(st.job.state);

  function renderStatus() {
    const j = st.job;
    status.className = "lib-status" + (j?.state === "error" || st.error ? " error" : "");
    if (st.error) status.textContent = st.error;
    else if (!j) status.textContent = st.synced ? "" : "The catalog has not been synced yet.";
    else {
      const secs = Math.round(((j.finished ?? Date.now() / 1000) - (j.started ?? j.created ?? Date.now() / 1000)));
      const what = j.kind === "sync" ? "catalog" : j.name;
      status.textContent = j.state === "error" ? `${what}: ${j.message}`
        : j.state === "done" ? `${what}: ${j.kind === "sync" ? j.message : "ready"} (${secs} s)`
        : `${what}: ${j.state}… ${j.state === "queued" ? "" : `${secs} s`}`;
    }
  }

  function renderList() {
    count.textContent = st.synced ? `${st.rows.length} of ${st.total}` : "";
    list.replaceChildren();
    if (!st.synced) {
      const b = el("button", { className: "primary", textContent: "Sync catalog", disabled: jobActive() });
      b.onclick = () => start("/catalog/sync", {});
      list.append(el("li", { className: "lib-empty" },
        el("p", { textContent: "The local catalog (data/catalog.db) is empty. Syncing lists every available object; it takes 1–2 minutes." }), b));
    } else if (!st.rows.length) {
      list.append(el("li", { className: "lib-empty", textContent: "No object matches." }));
    }
    for (const r of st.rows) {
      const thumb = r.downloaded && r.has_thumbnail
        ? el("img", { src: `/thumb/${encodeURIComponent(r.name)}`, loading: "lazy", alt: "", width: 44, height: 44 })
        : el("span", { className: "lib-nothumb" });
      const btn = el("button", { className: r.downloaded ? "primary" : "", textContent: r.downloaded ? "Load" : "Download", disabled: busy() || jobActive() });
      btn.dataset.name = r.name;
      btn.onclick = () => (r.downloaded ? load(r.name) : start("/download", { name: r.name }));
      // a broken / partial download still counts as downloaded: this repairs it (the server re-runs the download)
      const redo = r.downloaded ? el("button", { className: "lib-redo", textContent: "↻", title: "Re-download (repairs a broken asset)", disabled: busy() || jobActive() }) : "";
      if (redo) { redo.dataset.name = r.name; redo.onclick = () => start("/download", { name: r.name }); }
      list.append(el("li", { className: r.downloaded ? "have" : "" },
        thumb, el("span", { className: "lib-name", textContent: r.name, title: r.name }),
        el("span", { className: "lib-size", textContent: `${(r.download_bytes / 1e6).toFixed(r.download_bytes < 1e7 ? 2 : 1)} MB` }),
        el("span", { className: "lib-have", textContent: r.downloaded ? "✓" : "", title: r.downloaded ? "Downloaded" : "" }), redo, btn));
    }
    more.hidden = st.rows.length >= st.total;
  }

  const render = () => { renderStatus(); renderList(); };

  async function fetchRows(append = false) {
    const token = ++st.token;
    try {
      const url = `/catalog.json?q=${encodeURIComponent(st.q)}&limit=${PAGE}&offset=${append ? st.rows.length : 0}`;
      const page = await api(url);
      if (token !== st.token) return;  // a newer search superseded this one
      st.synced = page.synced; st.total = page.total; st.error = "";
      st.rows = append ? st.rows.concat(page.rows) : page.rows;
    } catch (e) { if (token === st.token) st.error = `Could not read the catalog: ${e.message}`; }
    render();
  }

  async function start(path, body) {
    st.error = "";
    try { st.job = (await api(path, body)).job; } catch (e) { st.error = `Request failed: ${e.message}`; render(); return; }
    render();
    poll();
  }

  function poll() {
    clearTimeout(st.timer);
    st.timer = setTimeout(async () => {
      try {
        st.job = await api(`/jobs/${st.job.id}`);
      } catch (e) {
        st.error = `Lost track of the job: ${e.message}`; st.job = null; render(); return;
      }
      if (!jobActive()) {
        if (st.job.state === "done") { await ctx.refreshAssets(); await fetchRows(); }
        render();
        return;
      }
      renderStatus();
      poll();
    }, 1000);
    renderStatus();
  }

  async function load(name) {
    await ctx.refreshAssets();  // the object menu must know the asset before it is selected
    if (!ctx.G.assets.includes(name)) {  // the dialog stays open (it covers the game message line) so the error is visible
      st.error = `${name} is not playable (not found by the server); try Re-download.`;
      ctx.message(st.error, "error"); render(); return;
    }
    dialog.close();
    ctx.ui.asset.value = name;
    await ctx.openSandbox(name);
  }

  let debounce;
  search.addEventListener("input", () => {
    clearTimeout(debounce);
    debounce = setTimeout(() => { st.q = search.value.trim(); fetchRows(); }, 250);
  });
  more.onclick = () => fetchRows(true);
  close.onclick = () => dialog.close();
  dialog.addEventListener("click", (e) => { if (e.target === dialog) dialog.close(); });  // click on the backdrop
  dialog.addEventListener("keydown", (e) => {
    e.stopPropagation();  // typing in the search box must not trigger game keys
    if (e.code === "Escape") { e.preventDefault(); dialog.close(); }  // a search box would only clear its text on the first Esc
  });
  ctx.on("mode", () => { if (dialog.open) renderList(); });
  open.onclick = () => { dialog.showModal(); search.focus(); fetchRows(); renderStatus(); };

  ctx.expose({
    library: {
      open: async () => { open.click(); await fetchRows(); },
      search: async (q) => { search.value = q; st.q = q; await fetchRows(); },
      get rows() { return st.rows; },
      get job() { return st.job; },
    },
  });
}
