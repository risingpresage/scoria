(() => {
  const chatEl = document.getElementById("chat");
  const formEl = document.getElementById("composer");
  const promptEl = document.getElementById("prompt");
  const sendBtn = document.getElementById("send-btn");
  const stopBtn = document.getElementById("stop-btn");
  const clearBtn = document.getElementById("clear-btn");
  const modelBadge = document.getElementById("model-badge");
  const statusDot = document.getElementById("status-dot");
  const systemEl = document.getElementById("system-prompt");
  const tempEl = document.getElementById("temp");
  const maxEl = document.getElementById("max-tokens");

  const history = [];
  let modelId = "scoria";
  let controller = null;

  async function loadModel() {
    try {
      const res = await fetch("/v1/models");
      if (!res.ok) throw new Error("HTTP " + res.status);
      const data = await res.json();
      const first = data.data && data.data[0];
      if (first) {
        modelId = first.id;
        const arch = first.architecture ? " | " + first.architecture : "";
        const dev = first.backend ? " | " + first.backend : "";
        modelBadge.textContent = first.id + arch + dev;
      }
      statusDot.className = "dot ok";
    } catch (e) {
      modelBadge.textContent = "offline";
      statusDot.className = "dot err";
    }
  }

  function addMessage(role, content) {
    const wrap = document.createElement("div");
    wrap.className = "msg " + role;
    const label = document.createElement("div");
    label.className = "msg-role";
    label.textContent = role;
    const body = document.createElement("div");
    body.className = "msg-body";
    body.textContent = content;
    const meta = document.createElement("div");
    meta.className = "msg-meta";
    meta.hidden = true;
    wrap.append(label, body, meta);
    chatEl.appendChild(wrap);
    chatEl.scrollTop = chatEl.scrollHeight;
    return { body, meta };
  }

  function setBusy(busy) {
    sendBtn.hidden = busy;
    stopBtn.hidden = !busy;
    promptEl.disabled = busy;
  }

  clearBtn.addEventListener("click", () => {
    if (controller) controller.abort();
    history.length = 0;
    chatEl.innerHTML = "";
  });

  stopBtn.addEventListener("click", () => {
    if (controller) controller.abort();
  });

  promptEl.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      formEl.requestSubmit();
    }
  });

  formEl.addEventListener("submit", async (e) => {
    e.preventDefault();
    const text = promptEl.value.trim();
    if (!text) return;
    promptEl.value = "";

    addMessage("user", text);
    history.push({ role: "user", content: text });

    const msgs = [];
    const sys = systemEl.value.trim();
    if (sys) msgs.push({ role: "system", content: sys });
    msgs.push(...history);

    const out = addMessage("assistant", "");
    let full = "";
    let tokens = 0;
    const t0 = performance.now();
    let tFirst = null;

    controller = new AbortController();
    setBusy(true);

    try {
      const res = await fetch("/v1/chat/completions", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        signal: controller.signal,
        body: JSON.stringify({
          model: modelId,
          messages: msgs,
          stream: true,
          temperature: parseFloat(tempEl.value) || 0.0,
          max_tokens: parseInt(maxEl.value, 10) || 512
        })
      });
      if (!res.ok || !res.body) throw new Error("HTTP " + res.status);

      const reader = res.body.getReader();
      const dec = new TextDecoder();
      let buf = "";

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buf += dec.decode(value, { stream: true });
        let nl;
        while ((nl = buf.indexOf("\n")) >= 0) {
          const line = buf.slice(0, nl).trim();
          buf = buf.slice(nl + 1);
          if (!line.startsWith("data:")) continue;
          const payload = line.slice(5).trim();
          if (payload === "[DONE]") continue;
          const chunk = JSON.parse(payload);
          const delta = chunk.choices && chunk.choices[0] && chunk.choices[0].delta && chunk.choices[0].delta.content;
          if (delta) {
            if (tFirst === null) tFirst = performance.now();
            tokens += 1;
            full += delta;
            out.body.textContent = full;
            chatEl.scrollTop = chatEl.scrollHeight;
          }
          if (chunk.usage && typeof chunk.usage.completion_tokens === "number") {
            const dt = (performance.now() - (tFirst || t0)) / 1000;
            const ttft = tFirst ? Math.round(tFirst - t0) : 0;
            const tps = dt > 0 ? (chunk.usage.completion_tokens / dt).toFixed(1) : "0.0";
            out.meta.hidden = false;
            out.meta.textContent = `${chunk.usage.completion_tokens} tok | ${tps} tok/s | ttft ${ttft} ms`;
          }
        }
      }
      if (out.meta.hidden && tokens > 0) {
        const dt = (performance.now() - (tFirst || t0)) / 1000;
        const ttft = tFirst ? Math.round(tFirst - t0) : 0;
        const tps = dt > 0 ? (tokens / dt).toFixed(1) : "0.0";
        out.meta.hidden = false;
        out.meta.textContent = `${tokens} tok | ${tps} tok/s | ttft ${ttft} ms`;
      }
      if (full) history.push({ role: "assistant", content: full });
    } catch (err) {
      if (err.name !== "AbortError") {
        out.body.textContent = full ? full + "\n[error: " + err.message + "]" : "[error: " + err.message + "]";
      } else if (full) {
        history.push({ role: "assistant", content: full });
      }
    } finally {
      controller = null;
      setBusy(false);
      promptEl.focus();
    }
  });

  loadModel();
})();
