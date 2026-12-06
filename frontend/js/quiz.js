function initQuiz(id) {
  const out = $("#quizOut");
  const setup = $("#quizSetup");
  const btn = $("#mkQuiz");
  const numInput = $("#num");
  const pastBox = $("#pastQuizzes");

  document.querySelectorAll(".preset-btn").forEach(b => {
    b.onclick = () => {
      numInput.value = b.dataset.n;
      document.querySelectorAll(".preset-btn").forEach(x => x.classList.toggle("active", x === b));
    };
  });
  numInput.oninput = () => {
    document.querySelectorAll(".preset-btn").forEach(x => x.classList.toggle("active", x.dataset.n === numInput.value));
  };

  async function loadPastQuizzes() {
    if (!pastBox) return;
    try {
      const res = await api.lectureQuizzes(id);
      const items = (res && res.quizzes) || [];
      if (!items.length) { pastBox.hidden = true; return; }
      pastBox.hidden = false;
      pastBox.innerHTML = `
        <h3 style="margin:0 0 10px;font-size:1rem">${esc(t("pastQuizzes"))}</h3>
        <ul class="list">${items.map(q => {
          const lr = q.latest_result;
          return `<li class="item-row">
            <div>
              <div class="item-title">${esc(q.title)}</div>
              <div class="item-meta">
                <span class="badge">${esc(q.question_count)} ${esc(t("questionsWord"))}</span>
                ${lr ? `<span class="badge ${lr.percentage >= 90 ? "ok" : lr.percentage >= 70 ? "accent" : "bad"}">${esc(Math.round(lr.percentage))}% (${esc(lr.score)}/${esc(lr.total)})</span>` : ""}
              </div>
            </div>
            <div class="row">
              <button type="button" class="btn btn-sm primary" data-retake="${esc(q.id)}">${esc(t("retake"))}</button>
              ${lr ? `<a class="btn btn-sm" href="results.html?quiz=${encodeURIComponent(q.id)}&result=${encodeURIComponent(lr.result_id)}">${esc(t("viewAnalysis"))}</a>` : ""}
            </div>
          </li>`;
        }).join("")}</ul>`;

      pastBox.querySelectorAll("[data-retake]").forEach(b => {
        b.onclick = async () => {
          b.disabled = true;
          out.innerHTML = `<p class="loading">${esc(t("working"))}</p>`;
          try {
            const qdata = await api.getQuiz(b.dataset.retake);
            render(qdata);
          } catch (e) {
            showErr(out, e);
          }
          b.disabled = false;
        };
      });
    } catch {
      pastBox.hidden = true;
    }
  }

  btn.onclick = async () => {
    const types = [$("#tMCQ").checked && "MCQ", $("#tTF").checked && "TF"].filter(Boolean);
    if (!types.length) return showErr(out, new Error(t("pickType")));
    const n = Math.min(20, Math.max(3, +numInput.value || 5));
    const title = ($("#qtitle") && $("#qtitle").value.trim()) || null;
    btn.disabled = true;
    out.innerHTML = `<p class="loading">${esc(t("working"))}</p>`;
    try {
      const quiz = await api.makeQuiz(id, n, types, LANG, title);
      render(quiz);
    } catch (e) {
      showErr(out, e);
    }
    btn.disabled = false;
  };

  function render(quiz) {
    setup.hidden = true;
    const total = (quiz.questions || []).length;
    const letters = ["A", "B", "C", "D", "E", "F"];

    out.innerHTML = `
      <div class="quiz-progress-bar">
        <div class="row" style="justify-content:space-between">
          <div>
            <strong>${esc(quiz.title || t("quiz"))}</strong>
            <span class="meta" id="qProgText"> · ${esc(t("answeredProgress"))}: 0 / ${esc(total)}</span>
          </div>
          <button type="button" class="btn btn-sm" id="cancelQuizBtn">${esc(t("cancelQuiz"))}</button>
        </div>
        <div class="bar"><i id="qProgFill" style="width:0%"></i></div>
      </div>
      <form id="qf">
        ${quiz.questions.map((q, i) => {
          const opts = q.type === "TF"
            ? [["True", t("tt")], ["False", t("ff")]]
            : (q.options || []).map((o, idx) => [o, o, letters[idx] || ""]);
          return `
            <fieldset class="card q q-card">
              <div class="q-head">
                <h3>${i + 1}. ${esc(q.text)}</h3>
                <div class="row" style="gap:6px">
                  ${q.topic ? `<span class="badge accent">${esc(q.topic)}</span>` : ""}
                  ${q.source_page ? `<span class="badge">${esc(t("page"))} ${esc(q.source_page)}</span>` : ""}
                </div>
              </div>
              ${opts.map(([v, label, ltr]) => `
                <label class="opt">
                  <input type="radio" name="q${q.id}" value="${esc(v)}">
                  ${ltr ? `<span class="opt-letter">${esc(ltr)}</span>` : ""}
                  <span>${esc(label)}</span>
                </label>
              `).join("")}
            </fieldset>`;
        }).join("")}
        <div class="row">
          <button class="btn primary" type="submit" id="submitQuizBtn">${esc(t("submit"))}</button>
        </div>
        <div id="qerr"></div>
      </form>`;

    function updateProgress() {
      const answered = quiz.questions.filter(q => document.querySelector(`input[name=q${q.id}]:checked`)).length;
      const pct = total ? Math.round((answered / total) * 100) : 0;
      const txt = $("#qProgText");
      const fill = $("#qProgFill");
      if (txt) txt.textContent = ` · ${t("answeredProgress")}: ${answered} / ${total}`;
      if (fill) fill.style.width = `${pct}%`;
    }
    out.querySelectorAll('input[type="radio"]').forEach(r => { r.onchange = updateProgress; });

    $("#cancelQuizBtn").onclick = () => {
      out.innerHTML = "";
      setup.hidden = false;
      loadPastQuizzes();
    };

    $("#qf").onsubmit = async e => {
      e.preventDefault();
      const submitBtn = $("#submitQuizBtn");
      submitBtn.disabled = true;
      const quizId = quiz.id || quiz.quiz_id;
      const answersMap = {};
      const answersList = [];
      quiz.questions.forEach(q => {
        const c = document.querySelector(`input[name=q${q.id}]:checked`);
        if (c) {
          answersMap[String(q.id)] = c.value;
          answersList.push({ question_id: q.id, answer: c.value });
        }
      });
      try {
        let r;
        try {
          r = await api.submit(quizId, answersMap);
        } catch (err) {
          if (err && err.status === 422 && /list/i.test(err.message || "")) {
            r = await api.submit(quizId, answersList);
          } else {
            throw err;
          }
        }
        sessionStorage.setItem("sm_result", JSON.stringify({ lecture: id, quiz: quizId, result: r }));
        location.href = `results.html?quiz=${encodeURIComponent(quizId)}&result=${encodeURIComponent(r.result_id)}`;
      } catch (x) {
        showErr($("#qerr"), x);
        submitBtn.disabled = false;
      }
    };
  }

  loadPastQuizzes();
  document.addEventListener("langchange", () => { if (!setup.hidden) loadPastQuizzes(); });
}
