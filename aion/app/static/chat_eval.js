"use strict";

// ── Inference Lab (Streaming Chat) & Evaluation Lab (Benchmarks + Arena) ─────
(function () {
  const { el, apiPost, main, toast, state, stat, requireProject } = window.AION;

  function fmtParams(n) {
    if (!n) return "—";
    if (n >= 1e9) return (n / 1e9).toFixed(2) + "B";
    if (n >= 1e6) return (n / 1e6).toFixed(2) + "M";
    if (n >= 1e3) return (n / 1e3).toFixed(1) + "K";
    return String(n);
  }

  function escapeHtml(s) {
    return String(s || "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  // Safe zero-dependency Markdown renderer (fenced code blocks, inline code, bold, lists)
  function renderMarkdown(md) {
    const src = String(md || "");
    const parts = src.split(/(```[\s\S]*?```)/g);
    return parts.map((chunk) => {
      if (chunk.startsWith("```") && chunk.endsWith("```")) {
        const inner = chunk.slice(3, -3).replace(/^[a-zA-Z0-9_-]*\n/, "");
        return `<pre><code>${escapeHtml(inner)}</code></pre>`;
      }
      let html = escapeHtml(chunk);
      html = html.replace(/`([^`\n]+)`/g, "<code>$1</code>");
      html = html.replace(/\*\*([^*\n]+)\*\*/g, "<strong>$1</strong>");
      html = html.replace(/\*([^*\n]+)\*/g, "<em>$1</em>");
      const paras = html.split(/\n{2,}/).map((p) => `<p>${p.replace(/\n/g, "<br>")}</p>`);
      return paras.join("");
    }).join("");
  }

  // Parse SSE stream frames from a fetch() ReadableStream
  async function streamSSE(url, payload, onEvent, abortSignal) {
    const res = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
      signal: abortSignal,
    });
    if (!res.ok) {
      let msg = `HTTP ${res.status}`;
      try { msg = (await res.json()).error || msg; } catch (_) {}
      throw new Error(msg);
    }
    const reader = res.body.getReader();
    const decoder = new TextDecoder("utf-8");
    let buffer = "";
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const frames = buffer.split("\n\n");
      buffer = frames.pop() || "";
      for (const frame of frames) {
        if (!frame.trim()) continue;
        let eventName = "message";
        const dataLines = [];
        for (const line of frame.split("\n")) {
          if (line.startsWith("event:")) eventName = line.slice(6).trim();
          else if (line.startsWith("data:")) dataLines.push(line.slice(5).trim());
        }
        if (dataLines.length) {
          try {
            onEvent(eventName, JSON.parse(dataLines.join("\n")));
          } catch (_) {}
        }
      }
    }
  }

  // ═══════════════════════════════════════════════════════════════════════════
  // INFERENCE LAB — ChatGPT / Claude-style Interactive Chat
  // ═══════════════════════════════════════════════════════════════════════════
  const chatState = {
    models: [],
    sessions: [],
    activeSession: null,
    selectedModelId: "",
    useRag: false,
    useTools: false,
    enableThinking: false,
    temperature: 0.5,
    topP: 0.9,
    maxNewTokens: 256,
    streaming: false,
    activeRequestId: null,
    abortController: null,
  };

  window.PANELS.inference = async function () {
    const m = main();
    if (!state.project) return requireProject(m, "Inference Lab");
    const pid = state.project.id;
    m.replaceChildren(
      el("div", { class: "panel-head" },
        el("h1", {}, "Inference Lab — Chat with AION"),
        el("p", {}, "Live streaming multi-turn chat powered 100% by your own AION weights, tokenizer, RAG, and tools."))
    );

    try {
      const [mRes, sRes] = await Promise.all([
        apiPost("/api/models/list", { project_id: pid }),
        apiPost("/api/chat/sessions/list", { project_id: pid }),
      ]);
      chatState.models = mRes.models || [];
      chatState.sessions = sRes.sessions || [];
    } catch (e) {
      toast("Failed to load Inference Lab: " + e.message);
      return;
    }

    if (!chatState.models.length) {
      m.append(el("div", { class: "notice" },
        el("div", { style: "font-size:15px;color:var(--text);margin-bottom:8px" }, "No trained models in this project yet."),
        el("div", {}, "Train your own sovereign model from random initialization with:"),
        el("pre", { style: "text-align:left;max-width:620px;margin:12px auto" },
          "python scripts/train_aion_chat.py --preset nano")));
      return;
    }

    if (!chatState.selectedModelId || !chatState.models.some((x) => x.id === chatState.selectedModelId)) {
      chatState.selectedModelId = chatState.models[0].id;
    }

    if (chatState.sessions.length) {
      const targetId = chatState.activeSession && chatState.sessions.some((s) => s.id === chatState.activeSession.id)
        ? chatState.activeSession.id
        : chatState.sessions[0].id;
      chatState.activeSession = (await apiPost("/api/chat/sessions/get", { project_id: pid, session_id: targetId })).session;
    } else {
      chatState.activeSession = (await apiPost("/api/chat/sessions/create", {
        project_id: pid, model_id: chatState.selectedModelId,
      })).session;
      chatState.sessions = (await apiPost("/api/chat/sessions/list", { project_id: pid })).sessions;
    }

    renderChatShell(m, pid);
  };

  function renderChatShell(container, pid) {
    const existing = container.querySelector(".chat-shell");
    if (existing) existing.remove();

    // ── Left sidebar: Threads + Flywheel Export ──────────────────────────────
    const threadsBox = el("div", { class: "chat-threads" });
    const flywheelStatus = el("div", { class: "pill" });

    async function refreshThreads() {
      const r = await apiPost("/api/chat/sessions/list", { project_id: pid });
      chatState.sessions = r.sessions || [];
      threadsBox.replaceChildren(...chatState.sessions.map((s) =>
        el("div", {
          class: "chat-thread-row" + (chatState.activeSession && s.id === chatState.activeSession.id ? " active" : ""),
          onclick: async () => {
            if (chatState.streaming) return;
            chatState.activeSession = (await apiPost("/api/chat/sessions/get", { project_id: pid, session_id: s.id })).session;
            if (chatState.activeSession.model_id && chatState.models.some((x) => x.id === chatState.activeSession.model_id)) {
              chatState.selectedModelId = chatState.activeSession.model_id;
              modelSel.value = chatState.selectedModelId;
            }
            sysInput.value = chatState.activeSession.system_prompt || "";
            refreshThreads();
            renderMessages();
          },
        },
          el("div", { class: "chat-thread-title", title: s.title }, s.title || "New chat"),
          el("button", {
            class: "chat-thread-del",
            title: "Delete conversation",
            onclick: async (ev) => {
              ev.stopPropagation();
              if (chatState.streaming) return;
              await apiPost("/api/chat/sessions/delete", { project_id: pid, session_id: s.id });
              if (chatState.activeSession && chatState.activeSession.id === s.id) {
                chatState.activeSession = null;
              }
              const list = (await apiPost("/api/chat/sessions/list", { project_id: pid })).sessions || [];
              if (!list.length) {
                chatState.activeSession = (await apiPost("/api/chat/sessions/create", {
                  project_id: pid, model_id: chatState.selectedModelId,
                })).session;
              } else if (!chatState.activeSession) {
                chatState.activeSession = (await apiPost("/api/chat/sessions/get", {
                  project_id: pid, session_id: list[0].id,
                })).session;
              }
              sysInput.value = chatState.activeSession.system_prompt || "";
              refreshThreads();
              renderMessages();
            },
          }, "×"))
      ));
    }

    const newChatBtn = el("button", {
      class: "run",
      style: "width:100%",
      onclick: async () => {
        if (chatState.streaming) return;
        chatState.activeSession = (await apiPost("/api/chat/sessions/create", {
          project_id: pid, model_id: chatState.selectedModelId,
        })).session;
        sysInput.value = chatState.activeSession.system_prompt || "";
        await refreshThreads();
        renderMessages();
      },
    }, "+ New Chat");

    const exportBtn = el("button", {
      class: "ghost",
      style: "width:100%;font-size:12px",
      onclick: async () => {
        try {
          const r = await apiPost("/api/chat/flywheel/export", { project_id: pid });
          flywheelStatus.textContent = `Exported ${r.sft_count} SFT & ${r.dpo_count} DPO records to exports/`;
        } catch (e) { toast(e.message); }
      },
    }, "Export SFT / DPO Flywheel");

    const sidebar = el("div", { class: "chat-sidebar" },
      newChatBtn,
      el("div", { class: "pill" }, "Conversations"),
      threadsBox,
      exportBtn,
      flywheelStatus
    );

    // ── Right stage: Top bar, Settings drawer, Message feed, Composer ────────
    const modelSel = el("select", {
      onchange: () => { chatState.selectedModelId = modelSel.value; },
    }, ...chatState.models.map((mod) =>
      el("option", { value: mod.id, selected: mod.id === chatState.selectedModelId },
        `${mod.name} (${mod.stage || "base"} · ${fmtParams(mod.param_count)} · ${mod.architecture})`)
    ));

    function makeToggle(label, key) {
      const btn = el("button", {
        class: "toggle-pill" + (chatState[key] ? " on" : ""),
        type: "button",
        onclick: () => {
          chatState[key] = !chatState[key];
          btn.className = "toggle-pill" + (chatState[key] ? " on" : "");
        },
      }, label);
      return btn;
    }

    const settingsDrawer = el("div", { class: "chat-settings-drawer hidden" });
    const settingsBtn = el("button", {
      class: "toggle-pill",
      type: "button",
      onclick: () => settingsDrawer.classList.toggle("hidden"),
    }, "⚙ Settings");

    const sysInput = el("textarea", { rows: "2" }, chatState.activeSession?.system_prompt || "");
    const tempVal = el("span", { class: "pill" }, String(chatState.temperature));
    const tempSlider = el("input", {
      type: "range", min: "0", max: "1.5", step: "0.05", value: String(chatState.temperature),
      oninput: () => { chatState.temperature = parseFloat(tempSlider.value); tempVal.textContent = tempSlider.value; },
    });
    const topPInput = el("input", {
      type: "number", min: "0.1", max: "1.0", step: "0.05", value: String(chatState.topP),
      onchange: () => { chatState.topP = parseFloat(topPInput.value) || 0.9; },
    });
    const maxTokInput = el("input", {
      type: "number", min: "16", max: "2048", step: "16", value: String(chatState.maxNewTokens),
      onchange: () => { chatState.maxNewTokens = parseInt(maxTokInput.value, 10) || 256; },
    });

    settingsDrawer.append(
      el("label", {}, "System Prompt"),
      sysInput,
      el("div", { class: "row" },
        el("div", {}, el("label", {}, "Temperature: ", tempVal), tempSlider),
        el("div", {}, el("label", {}, "Top-P"), topPInput),
        el("div", {}, el("label", {}, "Max New Tokens"), maxTokInput),
        el("div", {}, el("button", {
          class: "ghost",
          onclick: async () => {
            if (!chatState.activeSession || chatState.streaming) return;
            chatState.activeSession = (await apiPost("/api/chat/sessions/clear", {
              project_id: pid, session_id: chatState.activeSession.id,
            })).session;
            renderMessages();
            refreshThreads();
          },
        }, "Clear Thread")))
    );

    const topbar = el("div", { class: "chat-topbar" },
      modelSel,
      el("div", { class: "chat-toggles" },
        makeToggle("📚 RAG", "useRag"),
        makeToggle("🛠 Tools", "useTools"),
        makeToggle("🧠 Think", "enableThinking"),
        settingsBtn)
    );

    const feed = el("div", { class: "chat-feed" });

    function renderMessageNode(msg, index) {
      if (msg.role === "tool") return null;
      const isUser = msg.role === "user";
      const bubble = el("div", { class: "msg-bubble" });

      if (!isUser && msg.citations && msg.citations.length) {
        bubble.append(el("div", { class: "cite-row" }, ...msg.citations.map((c) =>
          el("span", { class: "cite-pill", title: c.excerpt }, `📄 ${c.dataset_id}#${c.doc_id}`)
        )));
      }
      if (!isUser && msg.tool_calls && msg.tool_calls.length) {
        for (const tc of msg.tool_calls) {
          bubble.append(el("div", { class: "tool-card" },
            `🛠 ${tc.name || "tool"}(${JSON.stringify(tc.arguments || {})}) → ${JSON.stringify(tc.result || {})}`));
        }
      }
      if (!isUser && msg.thinking) {
        bubble.append(el("details", { class: "think-box" },
          el("summary", {}, "Reasoning trace"),
          el("div", { style: "white-space:pre-wrap;margin-top:6px" }, msg.thinking)));
      }
      bubble.append(el("div", { html: renderMarkdown(msg.content || "") }));

      const wrap = el("div", { class: "msg-wrap " + (isUser ? "user" : "assistant") },
        el("div", { class: "msg-role" }, isUser ? "You" : "◆ AION"),
        bubble);

      if (!isUser) {
        const dpoSlot = el("div", {});
        const met = msg.metrics || {};
        const foot = el("div", { class: "msg-foot" });
        if (met.generated_tokens != null) {
          foot.append(el("span", {}, `${met.generated_tokens} tok · ${met.tokens_per_sec || 0} tok/s · ${met.stopped_by || ""}`));
        }
        foot.append(el("button", {
          class: "fb-btn",
          onclick: () => navigator.clipboard && navigator.clipboard.writeText(msg.content || ""),
        }, "Copy"));
        foot.append(el("button", {
          class: "fb-btn" + (msg.feedback === "up" ? " active-up" : ""),
          onclick: async () => {
            chatState.activeSession = (await apiPost("/api/chat/feedback", {
              project_id: pid, session_id: chatState.activeSession.id,
              message_index: index, rating: msg.feedback === "up" ? null : "up",
            })).session;
            renderMessages();
          },
        }, "👍"));
        foot.append(el("button", {
          class: "fb-btn" + (msg.feedback === "down" ? " active-down" : ""),
          onclick: () => {
            const idealArea = el("textarea", {
              rows: "2", placeholder: "Write the ideal AION reply to create a DPO training pair…",
            }, msg.ideal_reply || "");
            dpoSlot.replaceChildren(el("div", { class: "dpo-box" },
              el("label", {}, "Teach AION (saves as a DPO chosen/rejected pair)"),
              idealArea,
              el("div", { class: "inline-actions", style: "margin-top:8px" },
                el("button", {
                  class: "run",
                  style: "padding:6px 12px;font-size:12px",
                  onclick: async () => {
                    chatState.activeSession = (await apiPost("/api/chat/feedback", {
                      project_id: pid, session_id: chatState.activeSession.id,
                      message_index: index, rating: "down", ideal_reply: idealArea.value,
                    })).session;
                    renderMessages();
                  },
                }, "Save Correction"),
                el("button", {
                  class: "ghost", style: "padding:5px 10px;font-size:12px",
                  onclick: () => dpoSlot.replaceChildren(),
                }, "Cancel"))));
          },
        }, "👎"));
        wrap.append(foot, dpoSlot);
      }
      return wrap;
    }

    function renderMessages() {
      const msgs = chatState.activeSession?.messages || [];
      if (!msgs.length) {
        const starters = [
          "Who are you and how were you trained?",
          "Analyze this SMS: MTN MoMo alert! Your account is blocked, verify PIN at bit.ly/momo-fix",
          "What are common signs of a phishing attack?",
          "Bonjour AION, comment protéger mon compte Mobile Money ?",
        ];
        feed.replaceChildren(el("div", { class: "chat-empty" },
          el("div", { style: "font-size:32px;color:var(--accent);margin-bottom:8px" }, "◆"),
          el("h2", {}, "Start a conversation with AION"),
          el("p", {}, "100% sovereign weights running locally in your AION workspace. Rate replies with 👍/👎 to build your own SFT & DPO flywheel."),
          el("div", { class: "starter-chips" }, ...starters.map((q) =>
            el("button", {
              class: "starter-chip",
              onclick: () => { promptBox.value = q; sendMessage(); },
            }, q)
          ))));
        return;
      }
      feed.replaceChildren(...msgs.map((msg, idx) => renderMessageNode(msg, idx)).filter(Boolean));
      feed.scrollTop = feed.scrollHeight;
    }

    const promptBox = el("textarea", {
      rows: "1",
      placeholder: "Message AION… (Enter to send, Shift+Enter for newline)",
      onkeydown: (e) => {
        if (e.key === "Enter" && !e.shiftKey) {
          e.preventDefault();
          sendMessage();
        }
      },
    });
    const sendBtn = el("button", { class: "run", onclick: () => sendMessage() }, "Send");
    const stopBtn = el("button", {
      class: "stop-btn",
      style: "display:none",
      onclick: async () => {
        if (chatState.activeRequestId) {
          apiPost("/api/chat/stop", { request_id: chatState.activeRequestId }).catch(() => {});
        }
        if (chatState.abortController) chatState.abortController.abort();
      },
    }, "⏹ Stop");

    async function sendMessage() {
      const text = promptBox.value.trim();
      if (!text || chatState.streaming || !chatState.activeSession) return;
      promptBox.value = "";

      // Remove empty state if present and append live user + streaming assistant nodes
      const empty = feed.querySelector(".chat-empty");
      if (empty) empty.remove();

      feed.append(renderMessageNode({ role: "user", content: text }, -1));
      const citeBox = el("div", { class: "cite-row" });
      const toolBox = el("div", {});
      const streamText = el("div", {});
      const cursor = el("span", { class: "stream-cursor" });
      const liveBubble = el("div", { class: "msg-bubble" }, citeBox, toolBox, streamText, cursor);
      const liveWrap = el("div", { class: "msg-wrap assistant" },
        el("div", { class: "msg-role" }, "◆ AION"),
        liveBubble);
      feed.append(liveWrap);
      feed.scrollTop = feed.scrollHeight;

      chatState.streaming = true;
      chatState.abortController = new AbortController();
      sendBtn.style.display = "none";
      stopBtn.style.display = "inline-block";

      let acc = "";
      try {
        await streamSSE(
          "/api/chat/stream",
          {
            project_id: pid,
            session_id: chatState.activeSession.id,
            model_id: chatState.selectedModelId,
            message: text,
            temperature: chatState.temperature,
            top_p: chatState.topP,
            max_new_tokens: chatState.maxNewTokens,
            system_prompt: sysInput.value,
            use_rag: chatState.useRag,
            use_tools: chatState.useTools,
            enable_thinking: chatState.enableThinking,
          },
          (ev, data) => {
            if (ev === "start") {
              chatState.activeRequestId = data.request_id;
            } else if (ev === "citations" && data.citations) {
              citeBox.replaceChildren(...data.citations.map((c) =>
                el("span", { class: "cite-pill", title: c.excerpt }, `📄 ${c.dataset_id}#${c.doc_id}`)));
            } else if (ev === "tool_result") {
              toolBox.append(el("div", { class: "tool-card" },
                `🛠 ${data.name}(${JSON.stringify(data.arguments)}) → ${JSON.stringify(data.result)}`));
            } else if (ev === "token") {
              acc += data.token || "";
              streamText.innerHTML = renderMarkdown(acc);
              feed.scrollTop = feed.scrollHeight;
            } else if (ev === "done" && data.session) {
              chatState.activeSession = data.session;
            } else if (ev === "error") {
              toast("Generation error: " + (data.error || "unknown"));
            }
          },
          chatState.abortController.signal
        );
      } catch (err) {
        if (err.name !== "AbortError") toast("Stream error: " + err.message);
        // Reload session state in case server persisted partial turn
        try {
          chatState.activeSession = (await apiPost("/api/chat/sessions/get", {
            project_id: pid, session_id: chatState.activeSession.id,
          })).session;
        } catch (_) {}
      } finally {
        chatState.streaming = false;
        chatState.activeRequestId = null;
        chatState.abortController = null;
        sendBtn.style.display = "inline-block";
        stopBtn.style.display = "none";
        await refreshThreads();
        renderMessages();
      }
    }

    const composer = el("div", { class: "chat-composer" }, promptBox, sendBtn, stopBtn);
    const stage = el("div", { class: "chat-stage" }, topbar, settingsDrawer, feed, composer);
    container.append(el("div", { class: "chat-shell" }, sidebar, stage));
    refreshThreads();
    renderMessages();
  }

  // ═══════════════════════════════════════════════════════════════════════════
  // EVALUATION LAB — Dataset BPC/Perplexity + Side-by-Side Model Arena
  // ═══════════════════════════════════════════════════════════════════════════
  window.PANELS.evaluation = async function () {
    const m = main();
    if (!state.project) return requireProject(m, "Evaluation Lab");
    const pid = state.project.id;
    m.replaceChildren(
      el("div", { class: "panel-head" },
        el("h1", {}, "Evaluation Lab"),
        el("p", {}, "Measure bits-per-character (BPC), perplexity, and compare your AION checkpoints side by side."))
    );

    let models = [], datasets = [], evals = [];
    try {
      const [mR, dR, eR] = await Promise.all([
        apiPost("/api/models/list", { project_id: pid }),
        apiPost("/api/datasets/list", { project_id: pid }),
        apiPost("/api/eval/list", { project_id: pid }),
      ]);
      models = mR.models || [];
      datasets = dR.datasets || [];
      evals = eR.evaluations || [];
    } catch (e) { toast(e.message); return; }

    if (!models.length) {
      m.append(el("div", { class: "notice" }, "No trained models in this project yet. Train a model first to benchmark it."));
      return;
    }

    const tabBench = el("button", { class: "tab active" }, "Dataset Benchmark");
    const tabArena = el("button", { class: "tab" }, "Side-by-Side Arena");
    const body = el("div", {});
    m.append(el("div", { class: "tabs" }, tabBench, tabArena), body);

    function showBenchmark() {
      tabBench.className = "tab active"; tabArena.className = "tab";
      const modSel = el("select", {}, ...models.map((x) =>
        el("option", { value: x.id }, `${x.name} (${x.stage || "base"} · ${fmtParams(x.param_count)})`)));
      const dsSel = el("select", {}, ...datasets.map((d) =>
        el("option", { value: d.id }, `${d.name} (${d.document_count} docs)`)));
      const chunksIn = el("input", { type: "number", value: "24", min: "1", max: "200" });
      const latestOut = el("div", {});
      const historyCard = el("div", { class: "card" });

      function renderHistory() {
        historyCard.replaceChildren(
          el("h2", {}, `Recorded Evaluations (${evals.length})`),
          evals.length
            ? el("div", { class: "tablewrap" }, el("table", {},
                el("thead", {}, el("tr", {},
                  el("th", {}, "Model"), el("th", {}, "Dataset"),
                  el("th", {}, "BPC ↓"), el("th", {}, "Perplexity ↓"),
                  el("th", {}, "Loss ↓"), el("th", {}, "Tokens"), el("th", {}, "Date"))),
                el("tbody", {}, ...evals.map((ev) => el("tr", {},
                  el("td", {}, ev.model_name),
                  el("td", {}, ev.dataset_id),
                  el("td", { style: "color:var(--accent);font-weight:700" }, String(ev.bits_per_char)),
                  el("td", {}, String(ev.perplexity)),
                  el("td", {}, String(ev.loss)),
                  el("td", {}, String(ev.tokens_evaluated)),
                  el("td", {}, (ev.created_at || "").slice(0, 16)))))))
            : el("div", { class: "pill" }, "No evaluations recorded yet.")
        );
      }

      const runBtn = el("button", {
        class: "run",
        onclick: async () => {
          if (!datasets.length) { toast("Create or import a dataset first."); return; }
          runBtn.disabled = true; runBtn.textContent = "Evaluating…";
          try {
            const r = await apiPost("/api/eval/run", {
              project_id: pid, model_id: modSel.value, dataset_id: dsSel.value,
              max_chunks: parseInt(chunksIn.value, 10) || 24,
            });
            const ev = r.evaluation;
            evals.unshift(ev);
            latestOut.replaceChildren(el("div", { class: "card" },
              el("h2", {}, `Result — ${ev.model_name} on ${ev.dataset_id}`),
              el("div", { class: "stats" },
                stat(ev.bits_per_char, "Bits / Char ↓"),
                stat(ev.perplexity, "Perplexity ↓"),
                stat(ev.loss, "Cross-Entropy ↓"),
                stat(ev.chars_per_token, "Chars / Token"),
                stat(ev.tokens_evaluated, "Tokens Eval'd"))));
            renderHistory();
          } catch (e) { toast(e.message); }
          finally { runBtn.disabled = false; runBtn.textContent = "Run Benchmark"; }
        },
      }, "Run Benchmark");

      body.replaceChildren(
        el("div", { class: "card" },
          el("h2", {}, "Run Perplexity & Bits-Per-Character Evaluation"),
          el("div", { class: "row" },
            el("div", {}, el("label", {}, "Model"), modSel),
            el("div", {}, el("label", {}, "Dataset"), dsSel),
            el("div", {}, el("label", {}, "Max Chunks"), chunksIn),
            el("div", {}, runBtn))),
        latestOut,
        historyCard
      );
      renderHistory();
    }

    function showArena() {
      tabBench.className = "tab"; tabArena.className = "tab active";
      const selA = el("select", {}, ...models.map((x) =>
        el("option", { value: x.id }, `${x.name} (${x.stage || "base"} · ${fmtParams(x.param_count)})`)));
      const selB = el("select", {}, ...models.map((x, i) =>
        el("option", { value: x.id, selected: i === Math.min(1, models.length - 1) },
          `${x.name} (${x.stage || "base"} · ${fmtParams(x.param_count)})`)));
      const promptIn = el("textarea", { rows: "3" }, "Analyze this SMS: Urgent! Your MTN MoMo account is blocked. Verify PIN at bit.ly/momo-fix");
      const tempIn = el("input", { type: "number", value: "0.0", min: "0", max: "1.5", step: "0.1" });
      const out = el("div", {});

      const cmpBtn = el("button", {
        class: "run",
        onclick: async () => {
          cmpBtn.disabled = true; cmpBtn.textContent = "Generating…";
          try {
            const r = await apiPost("/api/eval/compare", {
              project_id: pid, model_a_id: selA.value, model_b_id: selB.value,
              prompt: promptIn.value, temperature: parseFloat(tempIn.value) || 0.0,
              max_new_tokens: 160,
            });
            const card = (label, item) => el("div", { class: "card" },
              el("h2", {}, `${label}: ${item.model_name} (${item.stage} · ${fmtParams(item.param_count)})`),
              el("div", { class: "msg-bubble", style: "background:var(--bg);border:1px solid var(--border)", html: renderMarkdown(item.output || "(empty)") }),
              el("div", { class: "hint" }, `${item.metrics.generated_tokens} tok · ${item.metrics.tokens_per_sec} tok/s · ${item.metrics.generation_time_s}s`));
            out.replaceChildren(el("div", { class: "arena-grid" }, card("Model A", r.a), card("Model B", r.b)));
          } catch (e) { toast(e.message); }
          finally { cmpBtn.disabled = false; cmpBtn.textContent = "Compare Side-by-Side"; }
        },
      }, "Compare Side-by-Side");

      body.replaceChildren(
        el("div", { class: "card" },
          el("h2", {}, "Side-by-Side Model Arena"),
          el("div", { class: "row" },
            el("div", {}, el("label", {}, "Model A"), selA),
            el("div", {}, el("label", {}, "Model B"), selB),
            el("div", {}, el("label", {}, "Temperature"), tempIn)),
          el("div", { style: "margin-top:12px" }, el("label", {}, "Test Prompt"), promptIn),
          el("div", { class: "row" }, el("div", {}, cmpBtn))),
        out
      );
    }

    tabBench.onclick = showBenchmark;
    tabArena.onclick = showArena;
    showBenchmark();
  };
})();
