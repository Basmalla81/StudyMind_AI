// Theme toggle shared by every page. Runs inside <header>, so the button already exists.
(function () {
  const root = document.documentElement;
  const btn = document.getElementById("theme-toggle");
  const get = () => { try { return localStorage.getItem("sm_theme"); } catch { return null; } };
  const sys = () => matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
  function apply(m) {
    root.setAttribute("data-theme", m);
    if (btn) btn.textContent = m === "dark" ? "☀️" : "🌙";
  }
  apply(get() || sys());
  if (btn) {
    btn.onclick = () => {
      const m = root.getAttribute("data-theme") === "dark" ? "light" : "dark";
      try { localStorage.setItem("sm_theme", m); } catch {}
      apply(m);
    };
  }
})();
