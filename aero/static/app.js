"use strict";
const $ = (selector) => document.querySelector(selector);
const all = (selector) => [...document.querySelectorAll(selector)];
const paths = {
  search: "M17 10a7 7 0 1 1-14 0 7 7 0 0 1 14 0ZM15 15l6 6",
  download: "M12 3v12M7 10l5 5 5-5M4 16v5h16v-5",
  check: "M4 12l5 5L20 6",
  plus: "M12 5v14M5 12h14",
  menu: "M3 5h18M3 12h18M3 19h18",
  close: "M6 6l12 12M18 6 6 18",
  chat: "M6 4h12q3 0 3 3v9q0 3-3 3h-9l-6 3V7q0-3 3-3ZM8 9h8M8 14h5",
  files: "M3 6q0-2 2-2h5l2 3h7q2 0 2 2v9q0 2-2 2H5q-2 0-2-2ZM3 10h18",
  route:
    "M8 6A3 3 0 1 1 2 6a3 3 0 0 1 6 0ZM22 18a3 3 0 1 1-6 0 3 3 0 0 1 6 0ZM8 6h9a3 3 0 1 1 0 6H7a3 3 0 0 0 0 6h9",
  chart: "M3 3v18h18M8 16v-5M13 16V5M18 16V8",
  upload: "M12 15V3M7 8l5-5 5 5M4 14v4q0 2 2 2h12q2 0 2-2v-4",
  arrow: "M4 12h16M13 5l7 7-7 7",
  outward: "M6 18 18 6M6 6h12v12",
  layers: "M2 7l10-5 10 5-10 5ZM2 12l10 5 10-5M2 17l10 5 10-5",
  chip: "M5 5h14v14H5ZM9 9h6v6H9ZM9 2v3M15 2v3M9 19v3M15 19v3M2 9h3M2 15h3M19 9h3M19 15h3",
  info: "M22 12A10 10 0 1 1 2 12a10 10 0 0 1 20 0ZM12 11v5M12 8h.01",
  image: "M3 3h18v18H3ZM3 18l6-6 4 4 3-4 5 5M17 8a2 2 0 1 1-4 0 2 2 0 1 1 4 0Z",
  table: "M3 4h18v16H3ZM3 9h18M3 14h18M10 9v11",
  file: "M5 2h9l5 5v15H5ZM14 2v6h5M9 12h6M9 16h4",
  trash: "M3 6h18M9 6V3h6v3M6 6l1 15h10l1-15M10 10v7M14 10v7",
  pulse: "M2 12h5l3-8 4 16 3-8h5",
};
function icon(name) {
  return `<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linejoin="round" stroke-linecap="round" aria-hidden="true"><path d="${paths[name]}"/></svg>`;
}
all("[data-icon]").forEach((el) => el.insertAdjacentHTML("afterbegin", icon(el.dataset.icon)));

// No HTML or links supplied by an answer, a document or an event are trusted.
function escapeText(value) {
  return String(value ?? "").replace(
    /[&<>"']/g,
    (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c],
  );
}
// Some templates are partial fragments. Keep this tag distinct from Prettier's HTML tag.
function escaped(strings, ...values) {
  return strings.reduce((str, part, i) => str + part + (i < values.length ? escapeText(values[i]) : ""), "");
}
const modes = [
  "No retrieval",
  "Dense",
  "BM25",
  "Graph",
  "Hybrid",
  "Hybrid + graph",
  "Reranked",
  "Corrective",
  "Multimodal",
];
const demos = [
  ["file", "Part lookup", "What is the serial number of fan AX-410?", "E7"],
  ["table", "Table search", "What mass is listed for housing HX-240?", "E7"],
  ["image", "Diagram search", "Which bay is printed on the Kestrel diagram?", "E8"],
];
const mode = $("#mode"),
  provider = $("#provider"),
  question = $("#question");
modes.forEach((name, i) => mode.add(new Option("E" + i + " · " + name, "E" + i)));
mode.value = "E7";
let docs = [],
  originals = [],
  turns = [],
  active = null,
  pending = null,
  online = false,
  bannerTimer,
  nextPoll;
function warn(message) {
  clearTimeout(bannerTimer);
  $("#alert").textContent = message;
  $("#alert").hidden = false;
  bannerTimer = setTimeout(() => ($("#alert").hidden = true), 7000);
}
async function request(url, init) {
  const response = await fetch(url, init);
  if (!response.ok) {
    const detail = (await response.json().catch(() => ({}))).detail;
    throw Error(
      Array.isArray(detail)
        ? detail.map((x) => x.msg).join(", ")
        : detail || "Request failed (" + response.status + ")",
    );
  }
  return response;
}
async function json(url, init) {
  return (await request(url, init)).json();
}
function go() {
  const nav = all("nav a");
  const target = nav.find((a) => a.hash === location.hash) || nav[0];
  document.body.classList.remove("menu");
  nav.forEach((a) => a.setAttribute("aria-current", a === target ? "page" : "false"));
  $("#title").textContent = target.hash.slice(1, 2).toUpperCase() + target.hash.slice(2);
  all(".page").forEach((page) => (page.hidden = "#" + page.id !== target.hash));
  if (target.hash === "#figures") figureDashboard.load();
  if (target.hash === "#inspector") renderInspector();
  if (target.hash === "#benchmarks") renderBenchmarks();
  window.scrollTo(0, 0);
}
window.onhashchange = go;
$("#open-nav").onclick = () => document.body.classList.add("menu");
$(".scrim").onclick = $("#close-nav").onclick = () => document.body.classList.remove("menu");
$("nav").onclick = () => document.body.classList.remove("menu");
function showTurn(turn) {
  active = turn;
  document.body.classList.remove("menu");
  location.hash = "assistant";
  renderChat();
  question.value = "";
  if (turn) mode.value = turn.config.mode;
  if (!["llama_cpp", "ollama", "ollama_vision"].includes(provider.value)) provider.value = "local";
  updateHint();
  window.scrollTo(0, 0);
  if (!turn) question.focus();
}
$("#new").onclick = () => showTurn(null);

function updateHint() {
  if (provider.value === "ollama_vision") {
    $("#hint").textContent = mode.value === "E8"
      ? "Local vision reads the first retrieved image plus text. Check arrows and small labels against the original."
      : "The local vision model reads text only in this mode. Choose E8 to include an image.";
    return;
  }
  if (provider.value === "llama_cpp") {
    $("#hint").textContent = "llama.cpp runs locally with text, captions and OCR. No images are sent.";
    return;
  }
  if (provider.value === "ollama") {
    $("#hint").textContent = mode.value === "E8"
      ? "Ollama reads captions and OCR text only. No images are sent."
      : "Ollama runs on the AeroRAG host with a 4,096-token context.";
    return;
  }
  $("#hint").textContent =
    provider.value !== "local"
      ? "Cloud mode sends this question and selected evidence to the provider and may incur charges."
      : mode.value === "E0"
        ? "E0 requires Ollama or a configured cloud model."
        : mode.value === "E8"
          ? "Local image retrieval uses captions and OCR. No model interprets pixels."
          : "";
}
mode.onchange = provider.onchange = updateHint;
function renderStarters() {
  const files = ["fan.md", "parts.csv", "map.png"];
  const hasDemo = files.some((name) => docs.some((d) => d.filename === name));
  if (docs.length && !hasDemo) {
    $("#starters").innerHTML =
      '<h2>In your index</h2><div class="cards">' +
      docs
        .slice(0, 3)
        .map(
          (d) =>
            escaped`<a class="card demo" href="${sourceLink(d)}" target="_blank" rel="noopener"><span class="row">` +
            icon("file") +
            escaped`${d.pages} pages · ${d.chunks} chunks` +
            icon("outward") +
            "</span>" +
            escapeText(d.filename) +
            "</a>",
        )
        .join("") +
      "</div>";
    return;
  }
  $("#starters").innerHTML = docs.length
    ? '<h2>Try a demo question</h2><div class="cards">' +
      demos
        .map(([svg, name, q], i) =>
          !docs.some((d) => d.filename === files[i])
            ? ""
            : `<button class="card demo" data-demo="${i}"><span class="row">${icon(svg)}${name}${icon("outward")}</span>${q}</button>`,
        )
        .join("") +
      "</div>"
    : online
      ? '<div class="empty">No files indexed yet. <a href="#documents">Add a document</a> to start searching.</div>'
      : "";
}
function sourceLink(c) {
  const page = c.page && /\.pdf$/i.test(c.filename) ? "#page=" + Number(c.page) : "";
  return "/sources/" + encodeURIComponent(c.document_id || c.id) + "?version=" + Number(c.version) + page;
}
function detail(c) {
  const location = c.metadata?.chart_number
    ? "Figure " + c.metadata.chart_number + (c.metadata.chart_role === "discussion" ? " discussion" : "")
    : c.metadata?.table_number ? "Table " + c.metadata.table_number : c.section;
  return [location, c.page ? "p. " + c.page : null, c.modality, "v" + c.version].filter(Boolean).join(" · ");
}
function evidenceText(c) {
  const { header, rows, caption, ranking, bar_chart: chart } = c.metadata || {};
  if (ranking?.rows?.length && c.text.endsWith(ranking.rows.map(row => row.join(" | ")).join("\n"))) {
    return sourceGrid(ranking.header, ranking.rows, caption || ranking.heading) +
      '<p class="chart-note">OCR paired each label with the value on the same line. Verify the pairs against the screenshot above.</p>';
  }
  if (chart?.series?.length && chart.rows?.length) {
    const title = caption || "Grouped bar chart";
    return sourceGrid(["Category", ...chart.series], chart.rows, title) +
      '<p class="chart-note">Values read from printed labels by OCR. Check the original before relying on them.</p>';
  }
  if (c.modality !== "table" || !header?.length || !rows?.length)
    return escaped`<div class="excerpt">${c.text}</div>`;
  const lines = [header, ...rows].map((row) => row.join(" | ")).join("\n");
  // A shortened model context may include only part of a row or a header.
  if (!c.text.endsWith(lines)) return escaped`<div class="excerpt">${c.text}</div>`;
  return sourceGrid(header, rows, caption);
}
function sourceGrid(header, rows, caption) {
  return (
    '<div class="scroll source-grid" tabindex="0" role="region" aria-label="Table evidence"><table>' +
    (caption ? escaped`<caption>${caption}</caption>` : "") +
    "<thead><tr>" + header.map((cell) => escaped`<th scope="col">${cell}</th>`).join("") +
    "</tr></thead><tbody>" +
    rows.map((row) => "<tr>" + row.map((cell) => escaped`<td>${cell}</td>`).join("") + "</tr>").join("") +
    "</tbody></table></div>"
  );
}
function figurePreview(c) {
  if (!c.asset_id) return "";
  const full = c.metadata?.detail_id || c.asset_id;
  return escaped`<div class="figure-view">
    <img alt="Retrieved visual evidence" src="/assets/${encodeURIComponent(c.asset_id)}" />
    <svg aria-hidden="true"></svg>
  </div>
  <div class="figure-tools">
    <a href="/assets/${encodeURIComponent(full)}" target="_blank" rel="noopener">Open full resolution</a>
  </div>`;
}

async function figureLayers(c, tools) {
  const id = c.metadata?.geometry_id;
  if (!id || !tools) return;
  const svg = tools.previousElementSibling.querySelector("svg");
  const url = "/assets/" + encodeURIComponent(id);
  try {
    const data = await json(url);
    if (!tools.isConnected || data.asset_id !== c.asset_id) return;
    svg.setAttribute("viewBox", "0 0 " + data.size.join(" "));
    const layers = [
      ["OCR words", data.words, data.words_truncated],
      ["Straight lines", data.lines, data.lines_truncated],
      ["Fill regions", data.regions, data.regions_truncated],
      ["PDF paths", data.paths, data.paths_truncated],
    ];
    const select = document.createElement("select");
    select.setAttribute("aria-label", "Figure overlay");
    select.add(new Option("No overlay", ""));
    layers.forEach(([name, items, limited], i) => {
      if (items?.length) select.add(new Option(`${name} (${items.length}${limited ? "+" : ""})`, i));
    });
    select.onchange = () => {
      svg.replaceChildren();
      if (!select.value) return;
      for (const item of layers[Number(select.value)][1]) {
        const [x, y, right, bottom] = item.bbox || item;
        const box = document.createElementNS(svg.namespaceURI, "rect");
        box.setAttribute("x", x);
        box.setAttribute("y", y);
        box.setAttribute("width", Math.max(1, right - x));
        box.setAttribute("height", Math.max(1, bottom - y));
        if (item.text) {
          const title = document.createElementNS(svg.namespaceURI, "title");
          title.textContent = `${item.text} · OCR confidence ${item.confidence}`;
          box.append(title);
        }
        svg.append(box);
      }
    };
    if (select.options.length > 1) tools.prepend(select);
    tools.insertAdjacentHTML("beforeend", escaped`<a href="${url}" download>Geometry JSON</a>`);
  } catch {
    tools.append("Figure geometry unavailable");
  }
}
function preview(i) {
  const c = active.result.evidence[i].chunk;
  $("#preview-body").innerHTML =
    escaped`<div class="eyebrow kicker">Source ${i + 1}</div>
      <h2 id="source-title">${c.filename}</h2>
      <p>${detail(c)}</p>
      <a class="button" href="${sourceLink(c)}" target="_blank" rel="noopener">Open original ` + icon("outward") + "</a>" +
    figurePreview(c) +
    evidenceText(c) + escaped`<small>Chunk ${c.id}</small>` +
    (c.origin
      ? escaped`<details class="origin"><summary>Source details</summary>
          <p>Record ${c.origin.record} · Parser v${c.origin.parser_version} · ${c.origin.method === "ocr" ? "OCR" : c.origin.method}</p>
          <small>Original file SHA-256</small><code>${c.origin.source_sha256}</code>
        </details>`
      : "");
  figureLayers(c, $("#preview-body .figure-tools"));
  $("#preview").showModal();
  $("#preview").scrollTop = 0;
}
function sourceButton(i) {
  const c = active.result.evidence[i].chunk;
  return (
    escaped`<button class="source" data-source="${i}"><b>[${i + 1}]</b>` +
    (c.asset_id ? escaped`<img alt="" src="/assets/${encodeURIComponent(c.asset_id)}" />` : "") +
    escaped`<span>${c.filename}<small>${detail(c)}</small></span>` +
    icon("outward") +
    "</button>"
  );
}
function inlineCites(result) {
  return result.answer
    .split(/(\[[^\]\n]+\])/g)
    .map((text, n) => {
      if (n % 2) {
        const id = text.slice(1, -1);
        const i = result.evidence.findIndex((e) => e.chunk.id === id);
        if (i >= 0 && result.citations.includes(id))
          return escaped`<button class="cite" data-source="${i}">[${i + 1}]</button>`;
      }
      return escapeText(text);
    })
    .join("");
}
function renderChat() {
  $("#starters").hidden = $("#intro").hidden = !!active;
  $("#assistant").classList.toggle("has-answer", !!active);
  $("#history").innerHTML = turns.length
    ? turns
        .map(
          (turn, i) =>
            escaped`<button
              class="${active === turn ? "selected" : ""}"
              data-turn="${i}"
              title="${turn.config.question}"
            >
              ${turn.config.question}
            </button>`,
        )
        .join("")
    : "<p>Your questions will appear here during this session.</p>";
  const box = $("#conversation");
  if (!active) {
    box.replaceChildren();
    return;
  }
  const { config, result: r, error } = active;
  box.innerHTML = escaped`<div class="eyebrow kicker">
      ${config.mode} · ${modes[+config.mode[1]]} · ${config.provider}
    </div>
    <h1>${config.question}</h1>`;
  if (active.stopped) {
    box.innerHTML += escaped`<article class="card">
      <span role="status">Generation stopped.</span>
      ${active.partial ? "Partial answer · citations unverified" : ""}
      <div class="excerpt">${active.partial}</div>
      <button class="link" id="reuse">Reuse question</button>
    </article>`;
    return;
  }
  if (error) {
    box.innerHTML += escaped`<p role="alert" class="error">${error}</p>`;
    return;
  }
  if (!r) {
    box.innerHTML += escaped`<div id="stream" class="excerpt" role="status">${active.partial || "Searching…"}</div>`;
    return;
  }
  const cited = r.evidence.flatMap((e, i) => (r.citations.includes(e.chunk.id) ? [i] : []));
  const linked = r.evidence.findIndex((e, i) => ["chart", "figure"].includes(e.chunk.metadata?.chart_role) && !cited.includes(i));
  const related = r.evidence[linked]?.chunk.metadata.chart_role === "chart" ? "Related chart" : "Related figure";
  box.innerHTML += `<article class="card">
    <div class="row"><span class="badge ${r.status === "answered" ? "ok" : ""}">${escapeText(r.status)}</span>
    ${escaped`<small>${r.model} · Index v${r.index_version} · ${ms(r.timings.answer_ms)}</small>`}</div>
    ${config.provider === "ollama_vision" && config.mode === "E8" && r.status === "answered"
      ? (r.images_sent ? "<small>Local vision · 1 image sent</small>" : "<small>Text evidence only · No image sent</small>")
      : ""}
    <div class="excerpt">${inlineCites(r)}</div>
    ${r.reason && r.answer !== r.reason ? escaped`<p>${r.reason}</p>` : ""}
    ${cited.length ? "<h3>Sources</h3>" + cited.map(sourceButton).join("") : ""}
    ${linked >= 0 ? "<h3>" + related + "</h3>" + sourceButton(linked) : ""}
    <div class="row actions"><a href="#inspector">${icon("route")}Inspect retrieval</a>
    <button class="link" id="reuse">Reuse question</button></div></article>`;
}
async function* readStream(response) {
  let buffer = "";
  for await (const part of response.body.pipeThrough(new TextDecoderStream())) {
    const lines = (buffer + part).split("\n");
    buffer = lines.pop();
    for (const line of lines) if (line.startsWith("data:")) yield JSON.parse(line.slice(5));
  }
  if (buffer.startsWith("data:")) yield JSON.parse(buffer.slice(5));
}
function stopGeneration() {
  const turn = pending;
  if (!turn || turn.stopped || turn.result) return;
  turn.stopped = true;
  // Send an explicit cancellation in case a forwarding proxy keeps the stream open.
  if (turn.streamId) {
    fetch("/query/stream/" + encodeURIComponent(turn.streamId), { method: "DELETE" })
      .catch(() => {}); // The server also cancels on disconnect.
  }
  turn.controller.abort();
}
$("#stop").onclick = stopGeneration;
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape" && !e.isComposing && !$("#preview").open && !$("#assistant").hidden)
    stopGeneration();
});

function setGenerating(busy) {
  $("#send").disabled = busy;
  $("#send").hidden = busy;
  $("#stop").hidden = !busy;
}

async function ask() {
  if (pending) return warn("Wait for the current response to finish.");
  const config = { question: question.value.trim(), mode: mode.value, provider: provider.value };
  if (!config.question) {
    question.focus();
    return;
  }
  const turn = { config, controller: new AbortController(), partial: "" };
  turns.unshift(turn);
  turns.length = Math.min(turns.length, 20);
  pending = turn;
  setGenerating(true);
  active = turn;
  renderChat();
  question.value = "";
  window.scrollTo(0, 0);
  try {
    const response = await request("/query/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(config),
      signal: turn.controller.signal,
    });
    turn.streamId = response.headers.get("X-Stream-Id");
    for await (const event of readStream(response)) {
      if (turn.stopped || event.type === "stopped") {
        turn.stopped = true;
        break;
      }
      if (event.type === "token") {
        turn.partial += event.text;
        if (active === turn) {
          const output = $("#stream");
          const atEnd = output.scrollHeight - output.scrollTop - output.clientHeight < 24;
          output.textContent = turn.partial;
          if (atEnd) output.scrollTop = output.scrollHeight;
        }
      }
      if (event.type === "error") throw Error(event.error);
      if (event.type === "final") turn.result = event.result;
    }
    if (!turn.stopped && !turn.result) throw Error("The stream closed before validation.");
  } catch (err) {
    if (!turn.stopped) turn.error = err.message;
  } finally {
    pending = null;
    setGenerating(false);
    delete turn.controller;
    if (active === turn && !turn.result && !question.value) question.value = config.question;
    if (active === turn) {
      renderChat();
      if (!$("#inspector").hidden) renderInspector();
    }
  }
}
$("#composer").onsubmit = (e) => {
  e.preventDefault();
  ask();
};
question.onkeydown = (e) => {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
    e.preventDefault();
    ask();
  }
};
function number(v, places = 2) {
  return v == null || v === "" || !Number.isFinite(+v) ? "—" : (+v).toFixed(places);
}
function ms(v) {
  return v == null || v === "" ? "—" : number(v, 1) + " ms";
}
function timingRows(timings) {
  return Object.entries(timings)
    .map(
      ([name, v]) =>
        escaped`<div class="pair">
          <span>${name.replace(/_ms$/, "").replaceAll("_", " ")}</span><b>${ms(v)}</b>
        </div>`,
    )
    .join("");
}
function renderInspector() {
  const container = $("#inspector");
  container.innerHTML = '<div class="eyebrow kicker">Query trace</div><h1>Retrieval inspector</h1>';
  if (!active?.result) {
    container.innerHTML +=
      '<div class="empty">No completed query selected. <a href="#assistant">Ask a question</a> or select a previous one.</div>';
    return;
  }
  const { config, result: r } = active;
  const imageSource = config.provider === "ollama_vision" && r.images_sent
    ? r.evidence.findIndex((e) => e.chunk.asset_id)
    : -1;
  const rows = r.evidence
    .map((e, i) => {
      const ranks = Object.entries(e.ranks)
        .map(
          ([k, rank]) =>
            escaped`<tr>
              <td>${k}</td>
              <td>#${rank}</td>
              <td>${number(e.scores[k], 4)}</td>
              <td>${number(1 / (60 + rank), 5)}</td>
            </tr>`,
        )
        .join("");
      return (
        '<div class="card evidence">' +
        sourceButton(i) +
        (i === imageSource ? "<p>Image sent to local vision model</p>" : "") +
        escaped`<p>${e.chunk.text.slice(0, 235)}${e.chunk.text.length > 235 ? "…" : ""}</p>
          <b>Fused ${number(e.fused, 5)} &nbsp; · &nbsp; Reranked ${number(e.rerank, 4)}</b>` +
        '<div class="scroll"><table><thead><tr><th>Engine</th><th>Rank</th><th>Raw</th><th>1 / (60 + rank)</th></tr></thead><tbody>' +
        ranks +
        "</tbody></table></div>" +
        (e.paths.length
          ? "<h3>Graph paths</h3>" + e.paths.map((path) => escaped`<p>${path}</p>`).join("")
          : "") +
        "</div>"
      );
    })
    .join("");
  container.innerHTML +=
    escaped`<p>${config.question}</p>
      <div class="chips">
        <span>${config.mode} · ${modes[+config.mode[1]]}</span><span>${r.model}</span
        ><span>Index v${r.index_version}</span><span>${r.images_sent} ${r.images_sent === 1 ? "image" : "images"} sent</span
        ><span>Estimate ${r.estimated_usd == null ? "—" : "$" + number(r.estimated_usd, 6)}</span
        ><span>Reported ${r.actual_usd == null ? "—" : "$" + number(r.actual_usd, 6)}</span>
      </div>` +
    '<div class="split"><div><h2>Evidence checks</h2>' +
    (r.attempts
      .map(
        (a, i) =>
          escaped`<div class="card">
            <div class="row"><span class="badge">Pass ${i + 1} · ${a.decision}</span>${ms(a.ms)}</div>
            <h3>${a.query}</h3>
            <p>${a.reason}</p>
            <small>${(a.chunk_ids || []).join(" · ")}</small>
          </div>`,
      )
      .join("") || escaped`<p>${r.reason || "No evidence check"}</p>`) +
    '</div><div><h2>Timings</h2><div class="card">' +
    timingRows(r.timings) +
    "</div></div></div>" +
    "<h2>Selected evidence</h2><p>Compare ranks across engines. Raw scores use different scales.</p>" +
    (rows || '<div class="empty">No evidence returned.</div>');
}

function chunkCounts(counts) {
  return Object.entries(counts || {}).map(([kind, count]) => count + " " + kind).join(" · ");
}

function renderDocs() {
  $("#count").textContent = docs.length;
  $("#index").innerHTML =
    icon("files") + escaped`${docs.length} ${docs.length === 1 ? "document" : "documents"}`;
  $("#library").innerHTML =
    "<h2>Indexed files</h2>" +
    (docs.length
      ? '<div class="card files">' +
        docs
          .map(
            (d, i) =>
              '<div class="file row">' +
              icon("file") +
              escaped`<div>
                  <a href="${sourceLink(d)}" target="_blank" rel="noopener">${d.filename}</a>
                  <small>v${d.version} · ${d.pages} pages · ${d.chunks} chunks</small
                  ><small>${chunkCounts(d.modality_counts)}</small><small class="error">${d.warnings.join(" · ")}</small>
                </div>
                <span class="badge ok">Ready</span>
                <button class="icon" data-delete="${i}" aria-label="Delete ${d.filename}">` +
              icon("trash") +
              "</button></div>",
          )
          .join("") +
        "</div>"
      : '<div class="empty">No documents indexed.</div>');
  renderStarters();
}
function renderOriginals() {
  $("#saved").hidden = !originals.length;
  $("#originals").innerHTML = '<div class="card files">' + originals.map((raw) => {
    const action = raw.active ? "Rebuild" : raw.history.length ? "Restore" : "Transform";
    const status = raw.active ? "In index" : raw.history.length ? "Earlier source" : "Saved only";
    const history = raw.history.map((run) => {
      const settings = run.chunking ? run.chunking.chunk_tokens + " tokens · " + run.chunking.overlap + " overlap" : "Legacy settings";
      return escaped`<small>v${run.version} · Parser v${run.parser_version} · ${settings} · ${run.chunks} chunks</small>`;
    }).join("");
    return escaped`<div class="file row original"><div>
              <b>${raw.filename}</b><small>${status} · ${new Date(raw.loaded_at).toLocaleString()}</small>
              <details><summary>Source history (${raw.history.length})</summary>
              <small>SHA-256 · ${raw.content_hash}</small>` +
      history + "</details></div>" +
      escaped`<button class="button" data-transform="${raw.id}">${action}</button>` +
      (raw.active ? "" : escaped`<button class="icon" data-discard="${raw.id}" aria-label="Discard saved ${raw.filename}">` +
        icon("trash") + "</button>") + "</div>";
  }).join("") + "</div>";
}

$("#chunking").onsubmit = (e) => e.preventDefault();

async function originalAction(button) {
  const id = button.dataset.transform || button.dataset.discard;
  const raw = originals.find((r) => r.id === id);
  if (!raw) return;
  const url = "/originals/" + encodeURIComponent(id);
  button.disabled = true;
  try {
    if (button.dataset.discard) {
      if (!confirm("Discard this saved revision of " + raw.filename + " and its history?")) return;
      await request(url, { method: "DELETE" });
    } else {
      if (!$("#chunking").reportValidity()) return;
      if (!raw.active && docs.some((d) => d.id === raw.document_id) &&
          !confirm("Replace the searchable version of " + raw.filename + " with this saved original?")) return;
      const options = {};
      if ($("#chunk-size").value) options.chunk_tokens = $("#chunk-size").valueAsNumber;
      if ($("#overlap").value) options.overlap = $("#overlap").valueAsNumber;
      await request(url + "/transform", {
        method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(options),
      });
    }
    refresh();
  } catch (err) {
    warn(err.message);
  } finally {
    button.disabled = false;
  }
}

function jobStatus(j) {
  if (j.error) return j.phase ? "Failed during " + j.phase : "Failed";
  if (!j.outcome) {
    const step = j.phase && j.phase !== j.stage ? j.phase + " / " + j.stage : j.stage;
    return step + " · " + j.progress + "%";
  }
  const labels = { indexed: "Indexed", replaced: "Replaced", rebuilt: "Rebuilt", unchanged: "Unchanged" };
  return (labels[j.outcome] || j.stage) + " · v" + j.document_version;
}

let previousJobs = "";
function renderJobs(jobs) {
  const recent = jobs.filter(
    (j) => j.progress < 100 || j.error || Date.now() - Date.parse(j.timestamp) < 60000,
  );
  const serialized = JSON.stringify(recent);
  if (serialized === previousJobs) return;
  previousJobs = serialized;
  $("#jobs").innerHTML = recent.length
    ? "<h2>Ingestion</h2>" +
      recent
        .map(
          (j) =>
            escaped`<div class="card job">
              <div class="row"><b>${j.filename}</b><span>${jobStatus(j)}</span></div>` +
            (j.error
              ? escaped`<p class="error">${j.error}</p>`
              : escaped`<progress value="${j.progress}" max="100"></progress>`) +
            (Object.keys(j.timings).length
              ? "<details><summary>Stage timings</summary>" +
                timingRows(j.timings) + "<small>Phase totals include the individual steps.</small></details>"
              : "") +
            "</div>",
        )
        .join("")
    : "";
}
let polling = false,
  fastPoll = false;
async function refresh() {
  if (polling) {
    fastPoll = true;
    return;
  }
  clearTimeout(nextPoll);
  polling = true;
  let delay = 5000;
  try {
    const [health, documents, jobs, saved] = await Promise.all(
      ["/health", "/documents", "/ingestion", "/originals"].map((url) => json(url)),
    );
    $("#system").innerHTML =
      "<strong><i></i>System online</strong>" +
      escaped`<small>Index v${health.version} · OCR ${health.ocr ? "on" : "off"}</small>`;
    $("#system").title = health.engine;
    const options = health.providers;
    const names = {
      local: "Extracts",
      llama_cpp: "llama.cpp · " + health.llama_cpp_model,
      ollama: health.ollama_model,
      ollama_vision: "Vision · " + health.ollama_vision_model,
      openai: "OpenAI",
      mistral: "Mistral",
    };
    if (
      all("#provider option")
        .map((o) => o.value)
        .join() !== options.join()
    ) {
      provider.replaceChildren(
        ...options.map(
          (p) => new Option(names[p] || p, p),
        ),
      );
      provider.value = "local";
      updateHint();
    }
    if (!online || JSON.stringify(documents) !== JSON.stringify(docs)) {
      online = true;
      docs = documents;
      renderDocs();
    }
    if (JSON.stringify(saved) !== JSON.stringify(originals)) {
      originals = saved;
      renderOriginals();
    }
    if (!$("#figures").hidden) figureDashboard.load(health.version, health.review_version);
    renderJobs(jobs);
    if (jobs.some((j) => j.progress < 100 && !j.error)) delay = 600;
  } catch (err) {
    $("#system").textContent = "Offline · " + err.message;
    online = false;
  } finally {
    polling = false;
    nextPoll = setTimeout(refresh, fastPoll ? 50 : delay);
    fastPoll = false;
  }
}
async function upload(files) {
  if (!files.length) return;
  location.hash = "documents";
  const endpoint = $("#pipeline").value === "elt" ? "/originals" : "/documents";
  for (const file of files) {
    const body = new FormData();
    body.append("file", file);
    try {
      await request(endpoint, { method: "POST", body });
      refresh();
    } catch (err) {
      warn(file.name + " — " + err.message);
    }
  }
}
$("#upload").onchange = (e) => {
  upload([...e.target.files]);
  e.target.value = "";
};
const drop = $(".drop");
drop.ondragover = (e) => {
  e.preventDefault();
  drop.classList.add("hover");
};
drop.ondragleave = () => drop.classList.remove("hover");
drop.ondrop = (e) => {
  e.preventDefault();
  drop.classList.remove("hover");
  upload([...e.dataTransfer.files]);
};
async function removeDocument(doc) {
  if (!confirm("Delete " + doc.filename + " and all its saved originals and transformation history?")) return;
  try {
    await request("/documents/" + encodeURIComponent(doc.id), { method: "DELETE" });
    turns = [];
    active = null;
    renderChat();
    refresh();
  } catch (err) {
    warn(err.message);
  }
}

document.addEventListener("click", (e) => {
  const button = e.target.closest("button");
  if (!button) return;
  const d = button.dataset;
  if ("upload" in d) $("#upload").click();
  if ("transform" in d || "discard" in d) originalAction(button);
  if ("delete" in d) removeDocument(docs[+d.delete]);
  if ("turn" in d) showTurn(turns[+d.turn]);
  if ("demo" in d) {
    const item = demos[+d.demo];
    question.value = item[2];
    mode.value = item[3];
    if (!["llama_cpp", "ollama", "ollama_vision"].includes(provider.value)) provider.value = "local";
    updateHint();
    ask();
  }
  if ("source" in d) preview(+d.source);
  if (button.id === "reuse") {
    question.value = active.config.question;
    question.focus();
  }
});
function percent(v) {
  return v == null || v === "" ? "—" : number(+v * 100, 1) + "%";
}
function average(rows, key) {
  return rows.length ? rows.reduce((sum, row) => sum + Number(row[key]), 0) / rows.length : null;
}
function renderSlice(rows) {
  const ready = rows.filter((r) => r.success != null);
  const categories = [...new Set(ready.map((r) => r.category))];
  const stages = [...new Set(ready.flatMap((r) => Object.keys(r.timings)))];
  const timings = {};
  for (const k of stages)
    timings[k] = average(
      ready.map((r) => r.timings).filter((t) => t[k] != null),
      k,
    );
  const failed = ready.filter((r) => !r.success);
  const div = $("#slice");
  if (!ready.length) {
    div.innerHTML = escaped`<div class="empty">${rows[0]?.reason || "No scored cases for this mode."}</div>`;
    return;
  }
  div.innerHTML =
    '<div class="split"><div><h2>Success by category</h2><div class="card">' +
    categories
      .map((category) => {
        const group = ready.filter((r) => r.category === category);
        const success = average(group, "success");
        return escaped`<div class="pair">
            <span>${category} · ${group.length}</span><b>${percent(success)}</b>
          </div>
          <progress max="1" value="${success}"></progress>`;
      })
      .join("") +
    '</div></div><div><h2>Mean stage times</h2><div class="card">' +
    timingRows(timings) +
    "</div></div></div>" +
    escaped`<h2>Failed cases · ${failed.length}</h2>` +
    (failed
      .map(
        (r) =>
          escaped`<details class="card">
            <summary>${r.id} · ${r.question}</summary>
            <p>Expected — ${r.reference || "Abstention"}</p>
            <p>${r.status} — ${r.answer || r.reason}</p>
          </details>`,
      )
      .join("") || "<p>No failed cases.</p>");
}
async function renderBenchmarks() {
  const container = $("#benchmarks");
  container.innerHTML =
    '<div class="eyebrow kicker">Evaluation</div><h1>Benchmarks</h1><p>Loading latest run…</p>';
  try {
    const { summary, queries, manifest } = await json("/benchmark");
    if (!summary.length) throw Error("No results yet.");
    const select = document.createElement("select");
    select.setAttribute("aria-label", "Inspect benchmark mode");
    const rows = summary
      .map((row) => {
        const name = row.mode + " · " + modes[+row.mode[1]];
        select.add(new Option(name, row.mode));
        return escaped`<tr>
          <td>${name}</td>
          <td>${row.n}</td>
          <td>${percent(row.success)}</td>
          <td>${percent(row.recall)}</td>
          <td>${number(row.mrr)}</td>
          <td>${ms(row.search_p50_ms)}</td>
          <td>${ms(row.answer_p50_ms)}</td>
          <td>${number(row.usd_per_query, 5)}</td>
        </tr>`;
      })
      .join("");
    container.querySelector("p")?.remove();
    container.insertAdjacentHTML(
      "beforeend",
      escaped`<div class="row actions">
          <p>Synthetic corpus · ${manifest.started_utc?.slice(0, 10)}</p>
          <a class="button" href="/benchmark/summary.csv" download>Export CSV ↓</a>
        </div>
        <div class="scroll card">
          <table>
            <thead>
              <tr>
                <th>Mode</th>
                <th>Scored</th>
                <th>Success</th>
                <th>Recall</th>
                <th>MRR</th>
                <th>Search</th>
                <th>Answer</th>
                <th>USD / query</th>
              </tr>
            </thead>
            <tbody>` +
        rows +
        '</tbody></table></div><p>Times are medians. Costs are estimated. A dash means unavailable or inapplicable.</p><div class="row actions"><h2>Mode details</h2><label id="filter"></label></div><div id="slice"></div>',
    );
    $("#filter").append(select);
    if (summary.some((r) => r.mode === "E7")) select.value = "E7";
    select.onchange = () => renderSlice(queries.filter((row) => row.mode === select.value));
    select.onchange();
  } catch (err) {
    container.innerHTML = escaped`<h1>Benchmarks</h1>
      <p></p>`;
    container.querySelector("p").textContent =
      err.message + " Run python -m evaluation.run to generate a report.";
  }
}
go();
refresh();
