/**
 * RAG-AI Studio Frontend Controller
 * Handles PDF ingestion SSE, streaming RAG chat, Pipeline Visualizer, and Document Inspector.
 */

const state = {
  documents: [],
  chatHistory: [],
  isStreaming: false,
  isIngesting: false,
  inspectorData: null,
};

// DOM References
const el = {
  ollamaPill: document.getElementById("ollamaPill"),
  ollamaPillText: document.getElementById("ollamaPillText"),
  statDocs: document.getElementById("statDocs"),
  statChunks: document.getElementById("statChunks"),
  modelWarning: document.getElementById("modelWarning"),
  refreshBtn: document.getElementById("refreshBtn"),
  dropzone: document.getElementById("dropzone"),
  pdfInput: document.getElementById("pdfInput"),
  ingestBanner: document.getElementById("ingestBanner"),
  ingestSpinner: document.getElementById("ingestSpinner"),
  ingestStageText: document.getElementById("ingestStageText"),
  ingestDetailText: document.getElementById("ingestDetailText"),
  docList: document.getElementById("docList"),
  docFilterSelect: document.getElementById("docFilterSelect"),
  inspectorDocSelect: document.getElementById("inspectorDocSelect"),
  settingsToggle: document.getElementById("settingsToggle"),
  settingsBody: document.getElementById("settingsBody"),
  llmModelInput: document.getElementById("llmModelInput"),
  embedModelInput: document.getElementById("embedModelInput"),
  ollamaModelsList: document.getElementById("ollamaModelsList"),
  chunkSizeInput: document.getElementById("chunkSizeInput"),
  chunkOverlapInput: document.getElementById("chunkOverlapInput"),
  topKInput: document.getElementById("topKInput"),
  topKVal: document.getElementById("topKVal"),
  tempInput: document.getElementById("tempInput"),
  tempVal: document.getElementById("tempVal"),
  chatScroll: document.getElementById("chatScroll"),
  chatWelcome: document.getElementById("chatWelcome"),
  chatMessages: document.getElementById("chatMessages"),
  chatForm: document.getElementById("chatForm"),
  chatInput: document.getElementById("chatInput"),
  sendBtn: document.getElementById("sendBtn"),
  clearChatBtn: document.getElementById("clearChatBtn"),
  pipelineLog: document.getElementById("pipelineLog"),
  clearLogBtn: document.getElementById("clearLogBtn"),
  markdownViewer: document.getElementById("markdownViewer"),
  chunksList: document.getElementById("chunksList"),
  chunkSearchInput: document.getElementById("chunkSearchInput"),
  visibleChunkCount: document.getElementById("visibleChunkCount"),
  inspectorStats: document.getElementById("inspectorStats"),
  copyMarkdownBtn: document.getElementById("copyMarkdownBtn"),
  toastContainer: document.getElementById("toastContainer"),
};

// ============================================================================
// Utilities
// ============================================================================

function showToast(message, type = "info") {
  const toast = document.createElement("div");
  toast.className = `toast ${type}`;
  toast.textContent = message;
  el.toastContainer.appendChild(toast);
  setTimeout(() => toast.remove(), 4200);
}

function escapeHtml(str) {
  return String(str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function renderMarkdownLite(text) {
  if (!text) return "";
  let html = escapeHtml(text);

  // Code blocks
  html = html.replace(/```([\s\S]*?)```/g, (_, code) => `<pre><code>${code.trim()}</code></pre>`);
  // Inline code
  html = html.replace(/`([^`]+)`/g, "<code>$1</code>");
  // Bold
  html = html.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
  // Inline citations like [1], [2]
  html = html.replace(/\[(\d{1,2})\]/g, `<span class="cite-badge">[$1]</span>`);

  // Split paragraphs & lists
  const lines = html.split("\n");
  const out = [];
  let inList = false;

  for (const line of lines) {
    const trimmed = line.trim();
    if (/^[-*•]\s+/.test(trimmed)) {
      if (!inList) {
        out.push("<ul>");
        inList = true;
      }
      out.push(`<li>${trimmed.replace(/^[-*•]\s+/, "")}</li>`);
    } else {
      if (inList) {
        out.push("</ul>");
        inList = false;
      }
      if (trimmed.startsWith("### ")) {
        out.push(`<p><strong>${trimmed.slice(4)}</strong></p>`);
      } else if (trimmed.startsWith("## ")) {
        out.push(`<p><strong>${trimmed.slice(3)}</strong></p>`);
      } else if (trimmed.length > 0) {
        out.push(`<p>${trimmed}</p>`);
      }
    }
  }
  if (inList) out.push("</ul>");
  return out.join("");
}

function addPipelineLog(stage, message, isError = false) {
  const empty = el.pipelineLog.querySelector(".log-empty");
  if (empty) empty.remove();

  const time = new Date().toLocaleTimeString([], { hour12: false });
  const entry = document.createElement("div");
  entry.className = `log-entry ${isError ? "error" : ""}`;
  entry.innerHTML = `
    <span class="log-time">${time}</span>
    <span class="log-stage">[${escapeHtml(stage.toUpperCase())}]</span>
    <span class="log-msg">${escapeHtml(message)}</span>
  `;
  el.pipelineLog.appendChild(entry);
  el.pipelineLog.scrollTop = el.pipelineLog.scrollHeight;
}

function setNodeState(nodeId, status) {
  const node = document.getElementById(nodeId);
  if (!node) return;
  node.classList.remove("active", "done", "error");
  if (status) node.classList.add(status);
}

function resetIngestNodes() {
  ["node-pdf", "node-converting", "node-chunking", "node-embedding", "node-indexing"].forEach(
    (id) => setNodeState(id, null)
  );
}

function resetQueryNodes() {
  [
    "node-query-input",
    "node-query-embedding",
    "node-query-retrieval",
    "node-query-generating",
    "node-query-response",
  ].forEach((id) => setNodeState(id, null));
}

// ============================================================================
// Health & Documents
// ============================================================================

async function fetchHealth() {
  try {
    const res = await fetch("/api/health");
    const data = await res.json();

    const online = data.ollama?.online;
    el.ollamaPill.className = `status-pill ${online ? "online" : "offline"}`;
    el.ollamaPillText.textContent = online ? "Online" : "Offline";

    el.statDocs.textContent = data.vectordb?.document_count ?? 0;
    el.statChunks.textContent = data.vectordb?.chunk_count ?? 0;

    // Populate datalist of installed Ollama models
    const models = data.ollama?.models || [];
    el.ollamaModelsList.innerHTML = models
      .map((m) => `<option value="${escapeHtml(m)}"></option>`)
      .join("");

    // Show helpful setup guidance if Ollama is offline or required models aren't pulled
    if (!online) {
      el.modelWarning.classList.remove("hidden");
      el.modelWarning.innerHTML =
        "Ollama is not reachable at <code>localhost:11434</code>. Start Ollama to embed &amp; query documents.";
    } else {
      const missing = [];
      if (!data.ollama.has_default_llm) missing.push(data.defaults.llm_model);
      if (!data.ollama.has_default_embedding) missing.push(data.defaults.embedding_model);
      if (missing.length > 0) {
        el.modelWarning.classList.remove("hidden");
        el.modelWarning.innerHTML = `Missing Ollama model(s): ${missing
          .map((m) => `<code>ollama pull ${escapeHtml(m)}</code>`)
          .join(" ")}`;
      } else {
        el.modelWarning.classList.add("hidden");
      }
    }
  } catch (err) {
    el.ollamaPill.className = "status-pill offline";
    el.ollamaPillText.textContent = "Error";
  }
}

async function fetchDocuments() {
  try {
    const res = await fetch("/api/documents");
    const data = await res.json();
    state.documents = data.documents || [];
    el.statDocs.textContent = data.stats?.document_count ?? state.documents.length;
    el.statChunks.textContent = data.stats?.chunk_count ?? 0;
    renderDocumentLists();
  } catch (err) {
    showToast("Failed to load indexed documents.", "error");
  }
}

function renderDocumentLists() {
  // Sidebar list
  if (state.documents.length === 0) {
    el.docList.innerHTML = `<div class="empty-docs">No PDFs indexed yet.</div>`;
  } else {
    el.docList.innerHTML = state.documents
      .map(
        (doc) => `
      <div class="doc-item" data-doc-id="${escapeHtml(doc.doc_id)}">
        <div class="doc-info" title="Click to inspect ${escapeHtml(doc.source)}">
          <div class="doc-name">${escapeHtml(doc.source)}</div>
          <div class="doc-meta">${doc.chunk_count} chunks · ${(doc.total_chars / 1000).toFixed(1)}k chars</div>
        </div>
        <div class="doc-actions">
          <button class="doc-action-btn inspect-doc" title="Inspect Markdown &amp; Chunks" aria-label="Inspect">
            <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
              <path d="M1 12s4-8 11-8 11 8 11 8-4 8-11 8-11-8-11-8z"></path>
              <circle cx="12" cy="12" r="3"></circle>
            </svg>
          </button>
          <button class="doc-action-btn danger delete-doc" title="Delete from ChromaDB" aria-label="Delete">
            <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
              <polyline points="3 6 5 6 21 6"></polyline>
              <path d="M19 6l-1 14a2 2 0 0 1-2 2H8a2 2 0 0 1-2-2L5 6"></path>
              <path d="M10 11v6"></path>
              <path d="M14 11v6"></path>
            </svg>
          </button>
        </div>
      </div>
    `
      )
      .join("");

    el.docList.querySelectorAll(".doc-item").forEach((item) => {
      const docId = item.dataset.docId;
      item.querySelector(".doc-info").addEventListener("click", () => openDocumentInspector(docId));
      item.querySelector(".inspect-doc").addEventListener("click", () => openDocumentInspector(docId));
      item.querySelector(".delete-doc").addEventListener("click", () => deleteDocument(docId));
    });
  }

  // Scope dropdown & Inspector dropdown
  const currentFilter = el.docFilterSelect.value;
  const currentInspector = el.inspectorDocSelect.value;

  el.docFilterSelect.innerHTML =
    `<option value="">All Indexed Documents (${state.documents.length})</option>` +
    state.documents
      .map((d) => `<option value="${escapeHtml(d.doc_id)}">${escapeHtml(d.source)}</option>`)
      .join("");
  el.docFilterSelect.value = currentFilter;

  el.inspectorDocSelect.innerHTML =
    `<option value="">Select an indexed PDF...</option>` +
    state.documents
      .map((d) => `<option value="${escapeHtml(d.doc_id)}">${escapeHtml(d.source)}</option>`)
      .join("");
  if (currentInspector && state.documents.some((d) => d.doc_id === currentInspector)) {
    el.inspectorDocSelect.value = currentInspector;
  }
}

async function deleteDocument(docId) {
  try {
    const res = await fetch(`/api/documents/${encodeURIComponent(docId)}`, { method: "DELETE" });
    if (!res.ok) throw new Error("Delete failed");
    showToast("Document removed from ChromaDB.", "success");
    addPipelineLog("vectordb", `Deleted document '${docId}' from ChromaDB.`);
    await fetchDocuments();
    if (state.inspectorData?.doc_id === docId) {
      state.inspectorData = null;
      el.markdownViewer.textContent = "Select a document to inspect its Docling-extracted Markdown.";
      el.chunksList.innerHTML = `<div class="log-empty">Select a document to inspect its stored chunks.</div>`;
      el.inspectorStats.textContent = "";
      el.visibleChunkCount.textContent = "0";
    }
  } catch (err) {
    showToast("Could not delete document.", "error");
  }
}

// ============================================================================
// PDF Upload & SSE Ingestion
// ============================================================================

async function handlePdfUpload(file) {
  if (!file || !file.name.toLowerCase().endsWith(".pdf")) {
    showToast("Please select a valid PDF (.pdf) file.", "error");
    return;
  }
  if (state.isIngesting) {
    showToast("Another document is currently being ingested.", "error");
    return;
  }

  state.isIngesting = true;
  el.ingestBanner.classList.remove("hidden");
  el.ingestSpinner.classList.remove("hidden");
  el.ingestStageText.textContent = "Uploading PDF...";
  el.ingestDetailText.textContent = file.name;

  resetIngestNodes();
  setNodeState("node-pdf", "done");
  addPipelineLog("upload", `Started ingestion for '${file.name}' (${(file.size / 1024).toFixed(1)} KB)`);

  const formData = new FormData();
  formData.append("file", file);
  formData.append("chunk_size", el.chunkSizeInput.value || "1000");
  formData.append("chunk_overlap", el.chunkOverlapInput.value || "200");
  formData.append("embedding_model", el.embedModelInput.value.trim() || "qwen3-embedding");

  try {
    const res = await fetch("/api/ingest", { method: "POST", body: formData });
    if (!res.ok) {
      const errData = await res.json().catch(() => ({}));
      throw new Error(errData.detail || `HTTP ${res.status}`);
    }

    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const parts = buffer.split("\n\n");
      buffer = parts.pop() || "";

      for (const part of parts) {
        const line = part.trim();
        if (!line.startsWith("data:")) continue;
        const event = JSON.parse(line.slice(5).trim());
        handleIngestEvent(event);
      }
    }
  } catch (err) {
    el.ingestStageText.textContent = "Ingestion Failed";
    el.ingestDetailText.textContent = err.message;
    el.ingestSpinner.classList.add("hidden");
    addPipelineLog("error", err.message, true);
    showToast(`Ingestion failed: ${err.message}`, "error");
  } finally {
    state.isIngesting = false;
    el.pdfInput.value = "";
    await fetchDocuments();
    await fetchHealth();
  }
}

function handleIngestEvent(event) {
  const { stage, status, message } = event;
  const stageNodeMap = {
    converting: "node-converting",
    chunking: "node-chunking",
    embedding: "node-embedding",
    indexing: "node-indexing",
  };

  if (stage === "error") {
    el.ingestStageText.textContent = "Error";
    el.ingestDetailText.textContent = message;
    el.ingestSpinner.classList.add("hidden");
    addPipelineLog("error", message, true);
    showToast(message, "error");
    return;
  }

  if (stage === "complete") {
    setNodeState("node-indexing", "done");
    el.ingestStageText.textContent = "Indexed Successfully";
    el.ingestDetailText.textContent = message;
    el.ingestSpinner.classList.add("hidden");
    addPipelineLog("complete", message);
    showToast(message, "success");
    setTimeout(() => {
      if (!state.isIngesting) el.ingestBanner.classList.add("hidden");
    }, 5000);
    return;
  }

  el.ingestStageText.textContent = stage.charAt(0).toUpperCase() + stage.slice(1);
  el.ingestDetailText.textContent = message;
  addPipelineLog(stage, message);

  const nodeId = stageNodeMap[stage];
  if (nodeId) {
    setNodeState(nodeId, status === "done" ? "done" : "active");
  }
}

// ============================================================================
// Streaming RAG Chat
// ============================================================================

async function sendQuery(questionText) {
  const question = questionText.trim();
  if (!question || state.isStreaming) return;

  if (state.documents.length === 0) {
    showToast("Please upload and index at least one PDF document first.", "error");
    return;
  }

  state.isStreaming = true;
  el.sendBtn.disabled = true;
  el.chatWelcome.classList.add("hidden");

  // Render user bubble
  appendUserMessage(question);
  el.chatInput.value = "";
  autoResizeTextarea();

  // Create assistant placeholder bubble
  const assistantUI = appendAssistantPlaceholder();
  resetQueryNodes();
  setNodeState("node-query-input", "done");
  addPipelineLog("query", `User query: "${question.slice(0, 80)}${question.length > 80 ? "..." : ""}"`);

  let accumulatedText = "";
  let retrievedSources = [];

  try {
    const res = await fetch("/api/query", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        question,
        history: state.chatHistory.slice(-6),
        top_k: Number(el.topKInput.value) || 5,
        temperature: Number(el.tempInput.value) || 0.2,
        llm_model: el.llmModelInput.value.trim() || "llama3.2",
        embedding_model: el.embedModelInput.value.trim() || "qwen3-embedding",
        doc_id: el.docFilterSelect.value || null,
      }),
    });

    if (!res.ok) {
      const errData = await res.json().catch(() => ({}));
      throw new Error(errData.detail || `HTTP ${res.status}`);
    }

    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const parts = buffer.split("\n\n");
      buffer = parts.pop() || "";

      for (const part of parts) {
        const line = part.trim();
        if (!line.startsWith("data:")) continue;
        const event = JSON.parse(line.slice(5).trim());

        if (event.type === "stage") {
          assistantUI.contentEl.innerHTML = `<div class="thinking-stage"><span class="spinner"></span>${escapeHtml(
            event.message
          )}</div>`;
          addPipelineLog(event.stage, event.message);
          if (event.stage === "embedding") setNodeState("node-query-embedding", "active");
          if (event.stage === "retrieval") {
            setNodeState("node-query-embedding", "done");
            setNodeState("node-query-retrieval", "active");
          }
          if (event.stage === "generating") {
            setNodeState("node-query-retrieval", "done");
            setNodeState("node-query-generating", "active");
          }
        } else if (event.type === "sources") {
          retrievedSources = event.sources || [];
          renderSourcesDrawer(assistantUI.sourcesEl, retrievedSources);
          addPipelineLog(
            "retrieval",
            `Retrieved ${retrievedSources.length} chunks (embed ${event.metrics.embed_ms}ms, search ${event.metrics.retrieval_ms}ms)`
          );
        } else if (event.type === "token") {
          accumulatedText += event.token;
          assistantUI.contentEl.innerHTML = renderMarkdownLite(accumulatedText);
          scrollToBottom();
        } else if (event.type === "done") {
          setNodeState("node-query-generating", "done");
          setNodeState("node-query-response", "done");
          const m = event.metrics;
          assistantUI.metricsEl.textContent = `${m.llm_model} · Embed ${m.embed_ms}ms · Search ${m.retrieval_ms}ms · Gen ${(
            m.generation_ms / 1000
          ).toFixed(1)}s`;
          addPipelineLog(
            "response",
            `Completed answer via ${m.llm_model} in ${(m.total_ms / 1000).toFixed(2)}s`
          );
        } else if (event.type === "error") {
          throw new Error(event.message);
        }
      }
    }

    if (accumulatedText) {
      state.chatHistory.push({ role: "user", content: question });
      state.chatHistory.push({ role: "assistant", content: accumulatedText });
    }
  } catch (err) {
    setNodeState("node-query-generating", "error");
    assistantUI.contentEl.innerHTML = `<p style="color:#fca5a5;">Error: ${escapeHtml(err.message)}</p>`;
    addPipelineLog("error", err.message, true);
    showToast(err.message, "error");
  } finally {
    state.isStreaming = false;
    el.sendBtn.disabled = false;
    scrollToBottom();
  }
}

function appendUserMessage(text) {
  const msg = document.createElement("div");
  msg.className = "message user";
  msg.innerHTML = `<div class="message-bubble">${escapeHtml(text).replace(/\n/g, "<br>")}</div>`;
  el.chatMessages.appendChild(msg);
  scrollToBottom();
}

function appendAssistantPlaceholder() {
  const msg = document.createElement("div");
  msg.className = "message assistant";
  msg.innerHTML = `
    <div class="message-bubble">
      <div class="msg-header">
        <span class="msg-role">RAG Assistant</span>
        <span class="msg-metrics"></span>
      </div>
      <div class="msg-content">
        <div class="thinking-stage"><span class="spinner"></span>Preparing retrieval...</div>
      </div>
      <div class="sources-drawer hidden"></div>
    </div>
  `;
  el.chatMessages.appendChild(msg);
  scrollToBottom();
  return {
    contentEl: msg.querySelector(".msg-content"),
    metricsEl: msg.querySelector(".msg-metrics"),
    sourcesEl: msg.querySelector(".sources-drawer"),
  };
}

function renderSourcesDrawer(container, sources) {
  if (!sources || sources.length === 0) return;
  container.classList.remove("hidden");

  const listId = `src-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`;
  container.innerHTML = `
    <button type="button" class="sources-toggle" data-target="${listId}">
      <span>Retrieved Context (${sources.length} chunks)</span>
    </button>
    <div class="sources-list hidden" id="${listId}">
      ${sources
        .map(
          (s) => `
        <div class="source-card">
          <div class="source-card-top">
            <div class="source-meta">
              <span class="cite-badge">[${s.rank}]</span>
              <strong>${escapeHtml(s.source)}</strong>
              <span>· ${escapeHtml(s.section)}</span>
              <span>· Chunk #${s.chunk_index}</span>
            </div>
            <span class="source-score">${Math.round(s.score * 100)}% match</span>
          </div>
          <div class="source-excerpt">${escapeHtml(s.text)}</div>
        </div>
      `
        )
        .join("")}
    </div>
  `;

  const toggleBtn = container.querySelector(".sources-toggle");
  const listEl = container.querySelector(`#${listId}`);
  toggleBtn.addEventListener("click", () => {
    listEl.classList.toggle("hidden");
  });
}

function scrollToBottom() {
  el.chatScroll.scrollTop = el.chatScroll.scrollHeight;
}

function autoResizeTextarea() {
  el.chatInput.style.height = "auto";
  el.chatInput.style.height = Math.min(el.chatInput.scrollHeight, 140) + "px";
}

// ============================================================================
// Document Inspector
// ============================================================================

async function openDocumentInspector(docId) {
  switchTab("inspector");
  el.inspectorDocSelect.value = docId;
  await loadInspectorDocument(docId);
}

async function loadInspectorDocument(docId) {
  if (!docId) {
    state.inspectorData = null;
    el.markdownViewer.textContent = "Select a document to inspect its Docling-extracted Markdown.";
    el.chunksList.innerHTML = `<div class="log-empty">Select a document to inspect its stored chunks.</div>`;
    el.inspectorStats.textContent = "";
    el.visibleChunkCount.textContent = "0";
    return;
  }

  el.markdownViewer.textContent = "Loading Docling Markdown...";
  el.chunksList.innerHTML = `<div class="log-empty">Loading LangChain chunks...</div>`;

  try {
    const res = await fetch(`/api/documents/${encodeURIComponent(docId)}/inspect`);
    if (!res.ok) throw new Error("Document not found");
    const data = await res.json();
    state.inspectorData = data;
    el.markdownViewer.textContent = data.markdown || "(No cached Markdown available)";
    el.inspectorStats.textContent = `${data.chunk_count} chunks · ${data.markdown.length.toLocaleString()} chars`;
    renderInspectorChunks();
  } catch (err) {
    showToast("Failed to inspect document.", "error");
  }
}

function renderInspectorChunks() {
  if (!state.inspectorData) return;
  const query = el.chunkSearchInput.value.trim().toLowerCase();
  const chunks = state.inspectorData.chunks || [];

  const filtered = query
    ? chunks.filter(
        (c) =>
          c.text.toLowerCase().includes(query) ||
          (c.metadata?.section || "").toLowerCase().includes(query)
      )
    : chunks;

  el.visibleChunkCount.textContent = filtered.length;

  if (filtered.length === 0) {
    el.chunksList.innerHTML = `<div class="log-empty">No chunks match "${escapeHtml(query)}".</div>`;
    return;
  }

  el.chunksList.innerHTML = filtered
    .map(
      (c) => `
    <div class="chunk-card">
      <div class="chunk-card-header">
        <span class="chunk-section-tag">#${c.metadata?.chunk_index ?? 0} · ${escapeHtml(
          c.metadata?.section || "General"
        )}</span>
        <span>${c.metadata?.char_count ?? c.text.length} chars (~${c.metadata?.token_estimate ?? 0} tok)</span>
      </div>
      <div class="chunk-text">${escapeHtml(c.text)}</div>
    </div>
  `
    )
    .join("");
}

// ============================================================================
// Tabs & Event Listeners
// ============================================================================

function switchTab(tabName) {
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.tab === tabName);
  });
  document.querySelectorAll(".tab-panel").forEach((panel) => {
    panel.classList.toggle("active", panel.id === `panel-${tabName}`);
  });
}

document.querySelectorAll(".tab-btn").forEach((btn) => {
  btn.addEventListener("click", () => switchTab(btn.dataset.tab));
});

// Drag & drop PDF upload
el.pdfInput.addEventListener("change", (e) => {
  if (e.target.files?.[0]) handlePdfUpload(e.target.files[0]);
});

["dragenter", "dragover"].forEach((evt) => {
  el.dropzone.addEventListener(evt, (e) => {
    e.preventDefault();
    el.dropzone.classList.add("dragover");
  });
});

["dragleave", "drop"].forEach((evt) => {
  el.dropzone.addEventListener(evt, (e) => {
    e.preventDefault();
    el.dropzone.classList.remove("dragover");
  });
});

el.dropzone.addEventListener("drop", (e) => {
  const file = e.dataTransfer?.files?.[0];
  if (file) handlePdfUpload(file);
});

// Settings sliders & toggle
el.topKInput.addEventListener("input", () => {
  el.topKVal.textContent = el.topKInput.value;
});
el.tempInput.addEventListener("input", () => {
  el.tempVal.textContent = Number(el.tempInput.value).toFixed(2);
});
el.settingsToggle.addEventListener("click", () => {
  el.settingsToggle.classList.toggle("collapsed");
  el.settingsBody.classList.toggle("collapsed");
});

// Chat form
el.chatForm.addEventListener("submit", (e) => {
  e.preventDefault();
  sendQuery(el.chatInput.value);
});

el.chatInput.addEventListener("input", autoResizeTextarea);
el.chatInput.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    sendQuery(el.chatInput.value);
  }
});

document.querySelectorAll(".starter-card").forEach((card) => {
  card.addEventListener("click", () => sendQuery(card.dataset.prompt));
});

el.clearChatBtn.addEventListener("click", () => {
  state.chatHistory = [];
  el.chatMessages.innerHTML = "";
  el.chatWelcome.classList.remove("hidden");
});

el.refreshBtn.addEventListener("click", async () => {
  await Promise.all([fetchHealth(), fetchDocuments()]);
  showToast("Status refreshed.", "success");
});

el.clearLogBtn.addEventListener("click", () => {
  el.pipelineLog.innerHTML = `<div class="log-empty">Waiting for ingestion or query events...</div>`;
});

el.inspectorDocSelect.addEventListener("change", (e) => {
  loadInspectorDocument(e.target.value);
});

el.chunkSearchInput.addEventListener("input", renderInspectorChunks);

el.copyMarkdownBtn.addEventListener("click", async () => {
  if (!state.inspectorData?.markdown) return;
  await navigator.clipboard.writeText(state.inspectorData.markdown);
  showToast("Docling Markdown copied to clipboard.", "success");
});

// Initial bootstrap
(async function init() {
  await Promise.all([fetchHealth(), fetchDocuments()]);
})();
