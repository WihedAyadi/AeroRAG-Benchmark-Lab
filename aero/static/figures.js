"use strict";
const figureDashboard = (function dashboard(){
  const el = (name) => document.getElementById("fig-" + name);
  const pageSize = 12;
  const filters = [
    ["all", "All visuals", "layers"],
    ["typed", "Type suggested", "chart"],
    ["review", "Needs review", "info"],
    ["scan", "Page scans", "file"],
    ["reviewed", "Reviewed", "check"],
  ];
  const effective = (r) => r.review?.label || r.kind;
  const decision = (r) => {
    if (!r.review) return "Unreviewed";
    if (r.review.suggestion === "Unclassified") return "Labeled";
    return r.review.label === r.review.suggestion ? "Confirmed" : "Corrected";
  };
  const status = (r) => r.review ? "reviewed" : r.kind === "Unclassified" ? "review" : r.kind === "Page scan" ? "scan" : "typed";
  const title = (r) => r.metadata.caption || r.section || r.filename;
  const pageLabel = (r) => r.page ? "p. " + r.page : "v" + r.version;
  const imageUrl = (r) => "/assets/" + encodeURIComponent(r.asset_id);
  let rows = [], matches = [], group = "all", kind = "", offset = 0, selected = null;
  let version, reviewVersion, labels = [], loading = false, saving = false;

  async function load(current, revision) {
    if (loading || saving) return;
    if (current !== undefined && version === current && reviewVersion === revision) return;
    if (current !== undefined && current === version && el("label")?.dataset.dirty === "true") return;
    loading = true;
    try {
      const data = await json("/figures");
      const previous = el("document").value;
      rows = data.figures;
      labels = data.labels || [];
      reviewVersion = data.review_version;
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

  function render(fallback = 0) {
    const query = el("search").value.trim().toLowerCase();
    const doc = el("document").value;
    const scope = rows.filter((r) =>
      (!doc || doc === r.document_id) &&
      [r.filename, r.metadata.caption, effective(r), r.section].some((s) => s.toLowerCase().includes(query))
    );
    const counts = new Map();
    const decisions = { Confirmed: 0, Corrected: 0, Labeled: 0 };
    const chartGroup = group === "typed" || group === "reviewed" ? group : "all";
    el("chart-title").textContent = chartGroup === "reviewed" ? "Reviewed types" :
      chartGroup === "typed" ? "Suggested types" : "All figure types";
    const totals = {all: scope.length, typed: 0, review: 0, scan: 0, reviewed: 0};
    for (const r of scope) {
      const key = status(r);
      totals[key]++;
      const type = effective(r);
      if (r.review) decisions[decision(r)]++;
      if (chartGroup !== "all" && key !== chartGroup) continue;
      if (key !== "review") counts.set(type, (counts.get(type) || 0) + 1);
    }
    const progress = el("progress").querySelector("progress");
    progress.max = scope.length || 1;
    progress.value = totals.reviewed;
    el("progress").querySelector("strong").textContent = totals.reviewed + " / " + scope.length;
    el("decisions").textContent = totals.reviewed
      ? Object.entries(decisions).map(([name,n]) => n + " " + name.toLowerCase()).join(" · ")
      : "Confirm a suggestion or choose a label to start.";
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
    ).join("") || "<p>No labeled figures in this selection.</p>";
    if (focus?.dataset.group) el("totals").querySelector(`[data-group="${focus.dataset.group}"]`)?.focus();
    if (focus?.dataset.kind) [...el("chart").children].find(b => b.dataset.kind === focus.dataset.kind)?.focus();
    el("clear").hidden = !kind;
    matches = scope.filter((r) =>
      (group === "all" || status(r) === group) && (!kind || effective(r) === kind)
    );
    // Start with captioned suggestions, keeping document order within each group.
    const rank = (r) => (r.kind !== "Unclassified" && r.kind !== "Page scan" ? 0 : 2) + (r.metadata.caption ? 0 : 1);
    matches.sort((a,b) => rank(a) - rank(b));
    el("matches").textContent = `· ${matches.length}` + (kind ? " · " + kind : "");
    el("export").disabled = !matches.length;
    const index = matches.findIndex(r => r.id === selected?.id);
    showPage(index < 0 ? Math.max(0, Math.min(fallback, matches.length - 1)) : index);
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
        <span>${r.review ? "✓ " : ""}${effective(r)} · ${pageLabel(r)}</span><small>${title(r)}</small>
      </button>`
    ).join("");
    choose(matches[index]);
  }

  function choose(r) {
    el("feedback").textContent = "";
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
      escaped`<div class="fig-heading"><span class="fig-tag">${effective(r)}</span>
        <a class="fig-file" href="${sourceLink(r)}" title="${r.filename}" target="_blank" rel="noopener">${r.filename}</a>
        <small>${pageLabel(r)}</small></div>
        <button id="fig-open" aria-label="Inspect visual and overlays">
          <img alt="${title(r)}" src="${imageUrl(r)}"><span>Inspect ` + icon("outward") + `</span>
        </button>` +
      escaped`<h3 title="${title(r)}">${title(r)}</h3>
        <p>${explanation(r)}</p><small>${info}</small>`;
    if (labels.length) reviewControls(r);
    const open = el("open");
    open.onclick = () => inspect(r);
    open.querySelector("img").onerror = () => {
      open.textContent = "Image unavailable. Check the original document.";
      open.disabled = true;
      if (el("save")) el("save").disabled = true;
    };
  }

  function explanation(r) {
    if (!r.review) return r.reason;
    const before = r.review.suggestion === r.kind ? "" : "At review · " + r.review.suggestion + ". ";
    return before + "Automatic suggestion · " + r.kind + ". " + r.reason;
  }

  function reviewControls(r) {
    const form = document.createElement("form");
    form.id = "fig-review";
    form.innerHTML = `
      <div class="fig-heading">
        <strong>${r.review ? icon("check") + " " + decision(r) : "Review label"}</strong>
        ${r.review ? '<button type="button" class="link" id="fig-undo">Clear review</button>' : ""}
      </div>
      <div class="row">
        <label><select id="fig-label" aria-label="Human label" required></select></label>
        <button id="fig-save" type="submit"></button>
      </div>`;
    if (r.review) {
      const date = document.createElement("small");
      date.textContent = new Date(r.review.reviewed_at).toLocaleString();
      form.querySelector("strong").after(date);
    }
    el("focus").append(form);
    const select = el("label");
    const save = el("save");
    select.add(new Option("Choose a label", ""));
    labels.forEach(label => select.add(new Option(label, label)));
    const initial = labels.includes(effective(r)) ? effective(r) : "";
    select.value = initial;
    select.onchange = () => {
      select.dataset.dirty = String(select.value !== initial);
      save.disabled = !select.value || select.value === r.review?.label || el("open").disabled || saving;
      save.textContent = saving ? "Saving…" : r.review ? "Update label" :
        select.value === r.kind ? "Confirm label" : "Save label";
    };
    select.onchange();
    form.onsubmit = (e) => {
      e.preventDefault();
      if (!save.disabled) submitReview(r, select.value);
    };
    if (r.review) el("undo").onclick = () => submitReview(r, null);
  }

  async function submitReview(r, label) {
    if (saving || loading) return;
    const previousIndex = matches.indexOf(r);
    saving = true;
    el("report").inert = true;
    el("label").onchange();
    let result;
    try {
      result = await json("/figures/" + encodeURIComponent(r.id) + "/review", {
        method: "PUT",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({ label, expected_revision: r.review?.revision || 0 }),
      });
    } catch (err) {
      warn(err.message);
    } finally {
      el("report").inert = false;
      saving = false;
    }
    if (!result) {
      await load();
      return;
    }
    r.review = result.review;
    // A different browser may have saved decisions on other figures in between.
    if (result.review_version !== reviewVersion + 1) {
      await load();
    } else {
      reviewVersion = result.review_version;
      render(previousIndex);
    }
    const msg = label ? `${decision(r)} · ${label}` : "Review cleared";
    el("feedback").textContent = msg + " · " + title(r);
    if (el("label")) el("label").focus({preventScroll: true});
  }

  async function inspect(r) {
    $("#preview-body").innerHTML =
      escaped`<div class="eyebrow kicker">${effective(r)} · ${pageLabel(r)}</div>
        <h2 id="source-title">${title(r)}</h2><p>${explanation(r)}</p>
        <a href="${sourceLink(r)}" target="_blank" rel="noopener">${r.filename}</a>` +
      figurePreview(r);
    figureLayers(r, $("#preview-body .figure-tools"));
    $("#preview").showModal();
    $("#preview").scrollTop = 0;
    const panel = document.createElement("section");
    panel.setAttribute("aria-live","polite");
    panel.textContent = "Checking spatial evidence…";
    $("#preview-body").append(panel);
    try {
      const {reading} = await json("/figures/" + encodeURIComponent(r.id) + "/reading");
      if (!panel.isConnected) return;
      if (reading) {
        panel.innerHTML = sourceGrid(reading.header, reading.rows, reading.kind + " · Extracted evidence") +
          escaped`<p class="chart-note">${reading.method} Check the original before relying on this reading.</p>`;
        if (reading.circles) addCircleOverlay(reading, panel, r.size);
      } else panel.textContent = "No supported spatial reading for this layout.";
    } catch (error) {
      panel.textContent = "Reading unavailable. " + error.message;
    }
  }

  function addCircleOverlay(reading, panel, size) {
    const ns = "http://www.w3.org/2000/svg";
    const svg = document.createElementNS(ns, "svg");
    svg.setAttribute("viewBox", "0 0 " + size.join(" "));
    svg.setAttribute("aria-hidden", "true");
    svg.style.pointerEvents = "none";
    reading.circles.forEach(([cx,cy,r], i) => {
      const color = ["#125bba", "#973a84", "#04746a"][i];
      const ring = document.createElementNS(ns, "circle");
      for (const [attr, value] of Object.entries({cx,cy,r,stroke:color,fill:"none","stroke-width":4}))
        ring.setAttribute(attr,value);
      const name = document.createElementNS(ns, "text");
      for (const [attr, value] of Object.entries({x:cx,y:cy-r*0.74,fill:color,stroke:"white",
        "stroke-width":5,"paint-order":"stroke","font-size":size[1]*0.05,"font-weight":700}))
        name.setAttribute(attr,value);
      name.textContent = "ABC"[i];
      svg.append(ring,name);
    });
    const toggle = document.createElement("button");
    toggle.className = "link";
    toggle.textContent = "Show fitted circles";
    toggle.setAttribute("aria-pressed","false");
    const view = $("#preview-body .figure-view");
    toggle.onclick = () => {
      if (svg.isConnected) svg.remove();
      else view.append(svg);
      toggle.textContent = svg.isConnected ? "Hide fitted circles" : "Show fitted circles";
      toggle.setAttribute("aria-pressed",String(svg.isConnected));
    };
    panel.prepend(toggle);
  }

  function download() {
    const records = [
      ["Document", "Version", "Page", "Caption", "Suggested type", "Reason", "Chunk ID",
        "Asset ID", "Effective type", "Human label", "Decision", "Suggestion at review", "Reviewed at (UTC)"],
      ...matches.map(r => [r.filename, r.version, r.page, r.metadata.caption, r.kind, r.reason, r.id,
        r.asset_id, effective(r), r.review?.label, decision(r), r.review?.suggestion, r.review?.reviewed_at]),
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
    if (button) filter(group === "typed" || group === "reviewed" ? group : "all",
      kind === button.dataset.kind ? "" : button.dataset.kind);
  };
  el("gallery").onclick = e => {
    const button = e.target.closest("button");
    if (!button) return;
    choose(matches[+button.dataset.idx]);
    if (el("focus").getBoundingClientRect().top < 0) el("focus").scrollIntoView({block:"nearest"});
  };
  el("clear").onclick = () => filter(group);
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
