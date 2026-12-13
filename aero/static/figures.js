"use strict";
const figureDashboard = (function dashboard(){
  const el = (name) => document.getElementById("fig-" + name);
  const pageSize = 12;
  const filters = [
    ["all", "All visuals", "layers"],
    ["typed", "Type suggested", "chart"],
    ["review", "Needs review", "info"],
    ["scan", "Page scans", "file"],
  ];
  const status = (r) => r.kind === "Unclassified" ? "review" : r.kind === "Page scan" ? "scan" : "typed";
  const title = (r) => r.metadata.caption || r.section || r.filename;
  const pageLabel = (r) => r.page ? "p. " + r.page : "v" + r.version;
  const imageUrl = (r) => "/assets/" + encodeURIComponent(r.asset_id);
  let rows = [], matches = [], group = "all", kind = "", offset = 0, selected = null;
  let version, loading = false;

  async function load(current) {
    if (loading || (current !== undefined && version === current)) return;
    loading = true;
    try {
      const data = await json("/figures");
      const previous = el("document").value;
      rows = data.figures;
      const docs = new Map(rows.map((r) => [r.document_id, r.filename]));
      el("document").replaceChildren(new Option(`All documents (${docs.size})`, ""));
      for (const [id, file] of [...docs].sort((a,b) => a[1].localeCompare(b[1])))
        el("document").add(new Option(file, id));
      if (docs.has(previous)) el("document").value = previous;
      el("status").hidden = !!rows.length;
      el("report").hidden = el("reset").hidden = !rows.length;
      if (!rows.length)
        el("status").innerHTML = 'No indexed visuals yet. <a href="#documents">Add a document or image</a> to explore it here.';
      render();
      version = data.version;
    } catch (err) {
      version = undefined;
      el("status").hidden = false;
      el("status").textContent = "Could not load figures. " + err.message;
      el("report").hidden = el("reset").hidden = true;
    } finally {
      loading = false;
    }
  }

  function render() {
    const query = el("search").value.trim().toLowerCase();
    const doc = el("document").value;
    const scope = rows.filter((r) =>
      (!doc || doc === r.document_id) &&
      [r.filename, r.metadata.caption, r.kind, r.section].some((s) => s.toLowerCase().includes(query))
    );
    const counts = new Map();
    const totals = {all: scope.length, typed: 0, review: 0, scan: 0};
    for (const r of scope) {
      const key = status(r);
      totals[key]++;
      if (key === "typed") counts.set(r.kind, (counts.get(r.kind) || 0) + 1);
    }
    const types = [...counts].sort((a,b) => b[1] - a[1] || a[0].localeCompare(b[0]));
    if (kind && !counts.has(kind)) types.push([kind, 0]);
    // Keep the context totals visible while selecting a subset of this document/search.
    const focus = document.activeElement;
    el("totals").innerHTML = filters.map(([id,label,symbol]) =>
      `<button data-group="${id}" aria-pressed="${group === id}" ${totals[id] ? "" : "disabled"}>
        ${icon(symbol)}<span>${label}</span><strong>${totals[id]}</strong></button>`
    ).join("");
    el("chart").innerHTML = types.map(([type, count]) =>
      escaped`<button data-kind="${type}" aria-pressed="${kind === type}">
        <span>${type}</span><span class="fig-track"><i style="width:${100 * count / Math.max(1, types[0][1])}%"></i></span>
        <b>${count}</b></button>`
    ).join("") || "<p>No suggested types in this selection.</p>";
    if (focus?.dataset.group) el("totals").querySelector(`[data-group="${focus.dataset.group}"]`)?.focus();
    if (focus?.dataset.kind) [...el("chart").children].find(b => b.dataset.kind === focus.dataset.kind)?.focus();
    el("clear").hidden = !kind;
    matches = scope.filter((r) =>
      (group === "all" || status(r) === group) && (!kind || r.kind === kind)
    );
    // Start with captioned suggestions, keeping document order within each group.
    const rank = (r) => (status(r) === "typed" ? 0 : 2) + (r.metadata.caption ? 0 : 1);
    matches.sort((a,b) => rank(a) - rank(b));
    el("matches").textContent = `· ${matches.length}` + (kind ? " · " + kind : "");
    el("export").disabled = !matches.length;
    const index = Math.max(0, matches.findIndex(r => r.id === selected?.id));
    showPage(index);
  }

  function showPage(index) {
    offset = Math.floor(index / pageSize) * pageSize;
    const page = matches.slice(offset, offset + pageSize);
    el("prev").disabled = offset === 0;
    el("next").disabled = offset + pageSize >= matches.length;
    el("range").textContent = `${offset + 1}–${offset + page.length} of ${matches.length}`;
    el("pager").hidden = matches.length <= pageSize;
    el("gallery").innerHTML = page.map((r,i) =>
      escaped`<button data-idx="${offset+i}" title="${title(r)} · ${r.filename}">
        <img loading="lazy" src="${imageUrl(r)}" alt="" />
        <span>${r.kind} · ${pageLabel(r)}</span><small>${title(r)}</small>
      </button>`
    ).join("");
    choose(matches[index]);
  }

  function choose(r) {
    selected = r;
    for (const btn of el("gallery").children)
      btn.setAttribute("aria-pressed", String(matches[+btn.dataset.idx] === r));
    if (!r) {
      el("focus").innerHTML = "<p>No matching visuals. Change the search or reset filters.</p>";
      return;
    }
    const counts = Object.entries(r.counts).filter(([,n]) => n).map(([k,n]) =>
      `${n}${r.limited.includes(k) ? "+" : ""} ${k === "words" ? "OCR words" : k}`
    );
    const info = r.size ? [r.size.join(" × ") + " px", ...counts].join(" · ")
      : "No spatial data · Rebuild from Saved originals to try extraction again.";
    el("focus").innerHTML =
      escaped`<div class="fig-heading"><span class="fig-tag">${r.kind}</span>
        <a class="fig-file" href="${sourceLink(r)}" title="${r.filename}" target="_blank" rel="noopener">${r.filename}</a>
        <small>${pageLabel(r)}</small></div>
        <button id="fig-open" aria-label="Inspect visual and overlays">
          <img alt="${title(r)}" src="${imageUrl(r)}"><span>Inspect ` + icon("outward") + `</span>
        </button>` +
      escaped`<h3 title="${title(r)}">${title(r)}</h3>
        <p>${r.reason}</p><small>${info}</small>`;
    const open = el("open");
    open.onclick = () => inspect(r);
    open.querySelector("img").onerror = () => {
      open.textContent = "Image unavailable. Check the original document.";
      open.disabled = true;
    };
  }

  function inspect(r) {
    $("#preview-body").innerHTML =
      escaped`<div class="eyebrow kicker">${r.kind} · ${pageLabel(r)}</div>
        <h2 id="source-title">${title(r)}</h2><p>${r.reason}</p>
        <a href="${sourceLink(r)}" target="_blank" rel="noopener">${r.filename}</a>` +
      figurePreview(r);
    figureLayers(r, $("#preview-body .figure-tools"));
    $("#preview").showModal();
    $("#preview").scrollTop = 0;
  }

  function download() {
    const records = [
      ["Document", "Version", "Page", "Caption", "Suggested type", "Reason", "Chunk ID"],
      ...matches.map(r => [r.filename,r.version,r.page,r.metadata.caption,r.kind,r.reason,r.id]),
    ];
    const cell = (value) => {
      const s = String(value ?? "");
      const safe = /^[\t\r\n]|^\s*[=+@-]/.test(s) ? "'" + s : s;
      return '"' + safe.replaceAll('"', '""') + '"';
    };
    const csv = records.map(row => row.map(cell).join(",")).join("\r\n");
    const link = document.createElement("a");
    link.href = URL.createObjectURL(new Blob(["\uFEFF", csv], {type:"text/csv;charset=utf-8"}));
    link.download = `aerorag-figures-v${version}.csv`;
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 1000);
  }

  function filter(nextGroup = "all", type = "") {
    group = nextGroup;
    kind = type;
    selected = null;
    render();
  }
  el("totals").onclick = e => {
    const button = e.target.closest("button");
    if (button) filter(button.dataset.group);
  };
  el("chart").onclick = e => {
    const button = e.target.closest("button");
    if (button) filter("typed", kind === button.dataset.kind ? "" : button.dataset.kind);
  };
  el("gallery").onclick = e => {
    const button = e.target.closest("button");
    if (!button) return;
    choose(matches[+button.dataset.idx]);
    if (el("focus").getBoundingClientRect().top < 0) el("focus").scrollIntoView({block:"nearest"});
  };
  el("clear").onclick = () => filter("typed");
  el("prev").onclick = () => showPage(offset - pageSize);
  el("next").onclick = () => showPage(offset + pageSize);
  el("export").onclick = download;
  el("document").onchange = el("search").oninput = () => {
    selected = null;
    render();
  };
  el("reset").onclick = () => {
    el("search").value = el("document").value = "";
    filter();
  };
  return { load };
})();
