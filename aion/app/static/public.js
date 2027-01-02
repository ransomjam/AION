"use strict";

(function () {
  const stage = document.getElementById("stage");
  const hero = document.getElementById("hero");
  const thread = document.getElementById("thread");
  const modelSelect = document.getElementById("modelSelect");
  const newChatBtn = document.getElementById("newChatBtn");
  const brandReset = document.getElementById("brandReset");
  const aboutBtn = document.getElementById("aboutBtn");
  const aboutModal = document.getElementById("aboutModal");
  const closeAboutBtn = document.getElementById("closeAboutBtn");
  const modalModels = document.getElementById("modalModels");
  const composerForm = document.getElementById("composerForm");
  const promptInput = document.getElementById("promptInput");
  const sendBtn = document.getElementById("sendBtn");
  const stopBtn = document.getElementById("stopBtn");
  const starterPrompts = document.getElementById("starterPrompts");

  function makeSessionId() {
    if (window.crypto && crypto.randomUUID) return "pub-" + crypto.randomUUID().slice(0, 12);
    return "pub-" + Math.random().toString(36).slice(2, 10) + Date.now().toString(36).slice(-4);
  }

  const state = {
    models: [],
    modelId: "",
    sessionId: makeSessionId(),
    messages: [],
    streaming: false,
    requestId: null,
    abortController: null,
  };

  function fmtParams(n) {
    if (!n) return "";
    if (n >= 1e9) return (n / 1e9).toFixed(2) + "B";
    if (n >= 1e6) return (n / 1e6).toFixed(1) + "M";
    if (n >= 1e3) return (n / 1e3).toFixed(0) + "K";
    return String(n);
  }

  function escapeHtml(s) {
    return String(s || "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function renderMarkdown(md) {
    const src = String(md || "");
    const chunks = src.split(/(```[\s\S]*?```)/g);
    return chunks.map((chunk) => {
      if (chunk.startsWith("```") && chunk.endsWith("```")) {
        const inner = chunk.slice(3, -3).replace(/^[a-zA-Z0-9_-]*\n/, "");
        return `<pre><code>${escapeHtml(inner)}</code></pre>`;
      }
      const blocks = chunk.split(/\n{2,}/);
      return blocks.map((block) => {
        const trimmed = block.trim();
        if (!trimmed) return "";
        const lines = trimmed.split("\n");
        if (lines.every((l) => /^[-*]\s+/.test(l.trim()))) {
          const items = lines.map((l) => `<li>${inlineFmt(l.trim().replace(/^[-*]\s+/, ""))}</li>`).join("");
          return `<ul>${items}</ul>`;
        }
        if (lines.every((l) => /^\d+\.\s+/.test(l.trim()))) {
          const items = lines.map((l) => `<li>${inlineFmt(l.trim().replace(/^\d+\.\s+/, ""))}</li>`).join("");
          return `<ol>${items}</ol>`;
        }
        return `<p>${lines.map(inlineFmt).join("<br>")}</p>`;
      }).join("");
    }).join("");
  }

  function inlineFmt(line) {
    let h = escapeHtml(line);
    h = h.replace(/`([^`\n]+)`/g, "<code>$1</code>");
    h = h.replace(/\*\*([^*\n]+)\*\*/g, "<strong>$1</strong>");
    h = h.replace(/\*([^*\n]+)\*/g, "<em>$1</em>");
    return h;
  }

  async function streamSSE(url, payload, onEvent, signal) {
    const res = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
      signal,
    });
    if (!res.ok) {
      let msg = `HTTP ${res.status}`;
      try { msg = (await res.json()).error || msg; } catch (_) {}
      throw new Error(msg);
    }
    const reader = res.body.getReader();
    const decoder = new TextDecoder("utf-8");
    let buf = "";
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += decoder.decode(value, { stream: true });
      const frames = buf.split("\n\n");
      buf = frames.pop() || "";
      for (const frame of frames) {
        if (!frame.trim()) continue;
        let ev = "message";
        const dataLines = [];
        for (const line of frame.split("\n")) {
          if (line.startsWith("event:")) ev = line.slice(6).trim();
          else if (line.startsWith("data:")) dataLines.push(line.slice(5).trim());
        }
        if (dataLines.length) {
          try { onEvent(ev, JSON.parse(dataLines.join("\n"))); } catch (_) {}
        }
      }
    }
  }

  function scrollToBottom() {
    stage.scrollTop = stage.scrollHeight;
  }

  function autoResize() {
    promptInput.style.height = "auto";
    promptInput.style.height = Math.min(promptInput.scrollHeight, 160) + "px";
    sendBtn.disabled = state.streaming || !promptInput.value.trim() || !state.modelId;
  }

  function resetChat() {
    if (state.streaming) stopGeneration();
    state.sessionId = makeSessionId();
    state.messages = [];
    thread.innerHTML = "";
    thread.classList.add("hidden");
    hero.classList.remove("hidden");
    promptInput.focus();
    autoResize();
  }

  function appendUserBubble(text) {
    const wrap = document.createElement("div");
    wrap.className = "msg user";
    const body = document.createElement("div");
    body.className = "msg-body";
    body.textContent = text;
    wrap.appendChild(body);
    thread.appendChild(wrap);
    scrollToBottom();
  }

  function createAssistantBubble() {
    const wrap = document.createElement("div");
    wrap.className = "msg assistant";

    const avatar = document.createElement("div");
    avatar.className = "asst-avatar";
    avatar.textContent = "◆";

    const col = document.createElement("div");
    col.className = "asst-col";

    const body = document.createElement("div");
    body.className = "asst-body";
    const cursor = document.createElement("span");
    cursor.className = "cursor";
    body.appendChild(cursor);

    const extras = document.createElement("div");
    extras.className = "asst-extras hidden";

    const meta = document.createElement("div");
    meta.className = "msg-meta hidden";

    col.append(body, extras, meta);
    wrap.append(avatar, col);
    thread.appendChild(wrap);
    scrollToBottom();
    return { wrap, body, extras, meta, cursor };
  }

  function setStreaming(active) {
    state.streaming = active;
    sendBtn.classList.toggle("hidden", active);
    stopBtn.classList.toggle("hidden", !active);
    modelSelect.disabled = active;
    autoResize();
  }

  function stopGeneration() {
    if (state.requestId) {
      fetch("/api/public/chat/stop", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ request_id: state.requestId }),
      }).catch(() => {});
    }
    if (state.abortController) {
      state.abortController.abort();
    }
  }

  async function sendMessage(textOverride) {
    const text = (textOverride != null ? textOverride : promptInput.value).trim();
    if (!text || state.streaming || !state.modelId) return;

    hero.classList.add("hidden");
    thread.classList.remove("hidden");
    promptInput.value = "";
    autoResize();

    state.messages.push({ role: "user", content: text });
    appendUserBubble(text);

    const slot = createAssistantBubble();
    setStreaming(true);
    state.abortController = new AbortController();

    let acc = "";
    let finalMeta = null;
    try {
      await streamSSE(
        "/api/public/chat/stream",
        {
          model_id: state.modelId,
          session_id: state.sessionId,
          messages: state.messages,
          temperature: 0.3,
          max_new_tokens: 224,
        },
        (ev, data) => {
          if (ev === "start") {
            state.requestId = data.request_id;
          } else if (ev === "token") {
            acc += data.token || "";
            slot.body.innerHTML = renderMarkdown(acc) + '<span class="cursor"></span>';
            scrollToBottom();
          } else if (ev === "done") {
            if (data.content) acc = data.content;
            finalMeta = data;
          } else if (ev === "error") {
            slot.body.innerHTML = `<div class="err-banner">${escapeHtml(data.error || "Generation failed.")}</div>`;
          }
        },
        state.abortController.signal
      );
    } catch (err) {
      if (err.name !== "AbortError") {
        slot.body.innerHTML = `<div class="err-banner">${escapeHtml(err.message)}</div>`;
      }
    } finally {
      if (acc) {
        const isAbstained = Boolean(finalMeta && finalMeta.abstained);
        const cal = (finalMeta && finalMeta.calibration) || null;
        slot.body.innerHTML = renderMarkdown(acc);
        if (isAbstained) {
          slot.wrap.classList.add("is-abstained");
        }
        state.messages.push({ role: "assistant", content: acc, abstained: isAbstained });

        // Render clickable domain suggestions & optional raw-probe inspection for abstained turns
        slot.extras.replaceChildren();
        let rawBox = null;
        if (isAbstained && cal && Array.isArray(cal.suggestions) && cal.suggestions.length) {
          const chips = document.createElement("div");
          chips.className = "suggest-chips";
          for (const item of cal.suggestions) {
            const btn = document.createElement("button");
            btn.type = "button";
            btn.className = "suggest-chip";
            btn.textContent = item.label || item.prompt;
            btn.title = item.prompt || "";
            btn.onclick = () => sendMessage(item.prompt);
            chips.appendChild(btn);
          }
          slot.extras.appendChild(chips);
          slot.extras.classList.remove("hidden");
        }
        if (isAbstained && finalMeta && finalMeta.raw_preview) {
          rawBox = document.createElement("div");
          rawBox.className = "raw-probe hidden";
          const stats = [];
          if (cal && cal.mean_raw_entropy != null) stats.push(`entropy ${cal.mean_raw_entropy}`);
          if (cal && cal.mean_raw_top1 != null) stats.push(`top-1 ${Math.round(cal.mean_raw_top1 * 100)}%`);
          rawBox.innerHTML =
            `<div class="raw-probe-head">Raw model probe (withheld by self-awareness guard${stats.length ? " · " + escapeHtml(stats.join(", ")) : ""})</div>` +
            `<div class="raw-probe-text">${escapeHtml(finalMeta.raw_preview)}</div>`;
          slot.extras.appendChild(rawBox);
          slot.extras.classList.remove("hidden");
        }

        const copyBtn = document.createElement("button");
        copyBtn.type = "button";
        copyBtn.className = "copy-btn";
        copyBtn.textContent = "Copy";
        copyBtn.onclick = () => {
          navigator.clipboard && navigator.clipboard.writeText(acc);
          copyBtn.textContent = "Copied";
          setTimeout(() => { copyBtn.textContent = "Copy"; }, 1400);
        };
        slot.meta.replaceChildren();
        if (isAbstained && cal && cal.badge) {
          const badge = document.createElement("span");
          badge.className = "guard-badge";
          badge.textContent = cal.badge;
          slot.meta.appendChild(badge);
          if (rawBox) {
            const inspectBtn = document.createElement("button");
            inspectBtn.type = "button";
            inspectBtn.className = "copy-btn";
            inspectBtn.textContent = "Inspect raw output";
            inspectBtn.onclick = () => {
              const hidden = rawBox.classList.toggle("hidden");
              inspectBtn.textContent = hidden ? "Inspect raw output" : "Hide raw output";
              scrollToBottom();
            };
            slot.meta.appendChild(inspectBtn);
          }
        } else if (finalMeta && finalMeta.metrics) {
          const m = finalMeta.metrics;
          const info = document.createElement("span");
          const ragTag = Array.isArray(finalMeta.citations) && finalMeta.citations.length
            ? " · Grounded RAG"
            : "";
          info.textContent = `${finalMeta.model_name || "AION"} · ${fmtParams(finalMeta.param_count)} · ${m.tokens_per_sec || 0} tok/s${ragTag}`;
          slot.meta.appendChild(info);
        }
        slot.meta.appendChild(copyBtn);
        if (finalMeta && finalMeta.record_id) {
          const recId = finalMeta.record_id;
          let currentRating = null;
          const upBtn = document.createElement("button");
          upBtn.type = "button";
          upBtn.className = "copy-btn rate-btn";
          upBtn.title = "Helpful response";
          upBtn.textContent = "👍";
          const downBtn = document.createElement("button");
          downBtn.type = "button";
          downBtn.className = "copy-btn rate-btn";
          downBtn.title = "Needs improvement";
          downBtn.textContent = "👎";

          const sendRating = (val) => {
            const next = currentRating === val ? null : val;
            currentRating = next;
            upBtn.classList.toggle("active-up", next === "up");
            downBtn.classList.toggle("active-down", next === "down");
            fetch("/api/public/chat/feedback", {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({ record_id: recId, rating: next }),
            }).catch(() => {});
          };
          upBtn.onclick = () => sendRating("up");
          downBtn.onclick = () => sendRating("down");
          slot.meta.append(upBtn, downBtn);
        }
        slot.meta.classList.remove("hidden");
      } else {
        if (slot.cursor && slot.cursor.parentNode) slot.cursor.remove();
        if (!slot.body.textContent.trim()) {
          slot.wrap.remove();
          if (state.messages.length && state.messages[state.messages.length - 1].role === "user") {
            state.messages.pop();
          }
        }
      }
      state.requestId = null;
      state.abortController = null;
      setStreaming(false);
      promptInput.focus();
      scrollToBottom();
    }
  }

  async function boot() {
    try {
      const res = await fetch("/api/public/models");
      const data = await res.json();
      state.models = data.models || [];
      if (!state.models.length) {
        modelSelect.innerHTML = '<option value="">No models loaded</option>';
        sendBtn.disabled = true;
        return;
      }
      state.modelId = data.default_model_id || state.models[0].id;
      modelSelect.replaceChildren(
        ...state.models.map((m) => {
          const opt = document.createElement("option");
          opt.value = m.id;
          opt.textContent = `${m.name} · ${fmtParams(m.param_count)}`;
          opt.selected = m.id === state.modelId;
          return opt;
        })
      );
      modalModels.replaceChildren(
        ...state.models.map((m) => {
          const row = document.createElement("div");
          row.className = "modal-model-row";
          row.innerHTML = `<strong>${escapeHtml(m.name)}</strong><span>${fmtParams(m.param_count)} · ctx ${m.context_length} · vocab ${m.vocab_size.toLocaleString()}</span>`;
          return row;
        })
      );
      autoResize();
    } catch (err) {
      modelSelect.innerHTML = '<option value="">Offline</option>';
    }
  }

  modelSelect.addEventListener("change", () => { state.modelId = modelSelect.value; });
  newChatBtn.addEventListener("click", resetChat);
  brandReset.addEventListener("click", (e) => { e.preventDefault(); resetChat(); });
  aboutBtn.addEventListener("click", () => aboutModal.classList.remove("hidden"));
  closeAboutBtn.addEventListener("click", () => aboutModal.classList.add("hidden"));
  aboutModal.addEventListener("click", (e) => { if (e.target === aboutModal) aboutModal.classList.add("hidden"); });
  document.addEventListener("keydown", (e) => { if (e.key === "Escape") aboutModal.classList.add("hidden"); });

  starterPrompts.addEventListener("click", (e) => {
    const btn = e.target.closest(".prompt-card");
    if (btn && btn.dataset.prompt) sendMessage(btn.dataset.prompt);
  });

  composerForm.addEventListener("submit", (e) => { e.preventDefault(); sendMessage(); });
  stopBtn.addEventListener("click", stopGeneration);
  promptInput.addEventListener("input", autoResize);
  promptInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      sendMessage();
    }
  });

  boot();
})();
