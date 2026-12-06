function initChat(id) {
  const log = $("#chatLog");
  const q = $("#q");
  const send = $("#send");
  const clearBtn = $("#clearChat");
  const history = [];

  const add = (cls, html) => {
    const welcome = log.querySelector(".chat-welcome");
    if (welcome) welcome.remove();
    const d = document.createElement("div");
    d.className = "msg " + cls;
    d.innerHTML = html;
    log.appendChild(d);
    log.scrollTop = log.scrollHeight;
    return d;
  };

  function renderWelcome() {
    log.innerHTML = `
      <div class="chat-welcome">
        <div style="font-size:2rem" aria-hidden="true">💬</div>
        <h3>${esc(t("chatWelcomeTitle"))}</h3>
        <p class="muted">${esc(t("chatWelcomeDesc"))}</p>
        <div class="starter-chips">
          <button type="button" class="starter-chip">${esc(t("starter1"))}</button>
          <button type="button" class="starter-chip">${esc(t("starter2"))}</button>
          <button type="button" class="starter-chip">${esc(t("starter3"))}</button>
        </div>
      </div>`;
    log.querySelectorAll(".starter-chip").forEach(b => {
      b.onclick = () => {
        q.value = b.textContent;
        ask();
      };
    });
  }

  function typeTag(ct) {
    if (ct === "table") return " · 📊 Table";
    if (ct === "image_description") return " · 🖼️ Figure";
    return "";
  }

  async function ask() {
    const text = q.value.trim();
    if (!text) return;
    q.value = "";
    send.disabled = true;
    add("user", esc(text));
    const wait = add("bot", `<span class="loading">${esc(t("working"))}</span>`);
    try {
      const r = await api.chat(id, text, LANG, history.slice(-10));
      const insufficient = r.insufficient_context || r.grounded === false;
      const srcs = r.sources || [];
      const pages = [...new Set(srcs.map(s => s.page_number))];
      wait.className = "msg bot" + (insufficient ? " warn" : "");
      wait.innerHTML = `<div>${esc(r.answer || t("noinfo"))}</div>` +
        (pages.length && !insufficient
          ? `<div class="cites">${pages.map(p => `<span class="cite">📄 ${esc(t("page"))} ${esc(p)}</span>`).join("")}</div>` +
            `<details><summary>${esc(t("sources"))} (${srcs.length})</summary>${srcs.map(s =>
              `<div class="cite-text"><strong>${esc(t("page"))} ${esc(s.page_number)}${esc(typeTag(s.content_type))}</strong>` +
              `${s.score != null ? ` · ${Math.round(s.score * 100)}%` : ""}<br>${esc(s.content)}</div>`
            ).join("")}</details>`
          : "");
      history.push({ role: "user", content: text }, { role: "assistant", content: r.answer || "" });
    } catch (e) {
      wait.remove();
      showErr(add("bot", ""), e);
    }
    send.disabled = false;
    q.focus();
  }

  send.onclick = ask;
  q.onkeydown = e => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      ask();
    }
  };
  if (clearBtn) {
    clearBtn.onclick = () => {
      history.length = 0;
      renderWelcome();
    };
  }
  document.addEventListener("langchange", () => {
    if (!history.length) renderWelcome();
  });
  renderWelcome();
}
