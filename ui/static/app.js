/* RecSys Lab demo — vanilla JS, без сборки и зависимостей. */

const state = {
  meta: null,
  mode: "basket",
  basket: new Map(),
  userId: null,
  userProfile: null,
  algorithm: "a3",
  n: 10,
  metric: null,
  last: null,
  compare: null,
  busy: false,
};

const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));

const esc = (v) =>
  String(v ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

const fmtNum = (v, digits = 4) => {
  if (v === null || v === undefined || Number.isNaN(Number(v))) return "—";
  return Number(v).toFixed(digits);
};

const fmtPct = (v, digits = 1) => (v === null || v === undefined ? "—" : `${(Number(v) * 100).toFixed(digits)}%`);

const kindColor = { pure: "#f59e0b", classic: "#22d3ee", spec: "#a78bfa", mix: "#f472b6" };

const SHORT = {
  fpg_pure: "FP-Growth (pure)",
  one_r: "1R (pure)",
  popularity: "Popularity",
  item_cf: "Item-CF",
  user_cf: "User-CF",
  svd: "SVD",
  A1: "A1",
  A2: "A2",
  A3: "A3",
  hybrid: "Гибрид",
};

const titleOf = (id) => {
  const a = state.meta?.algorithms?.find((x) => x.id === id);
  if (a) return a.title;
  return id;
};

/* ---------------- api ---------------- */

async function api(path, { method = "GET", body = null } = {}) {
  const opts = { method, headers: {} };
  if (body !== null) {
    opts.headers["Content-Type"] = "application/json";
    opts.body = JSON.stringify(body);
  }
  const res = await fetch(path, opts);
  const ct = res.headers.get("Content-Type") || "";
  const data = ct.includes("application/json") ? await res.json() : await res.text();
  if (!res.ok) {
    const msg = typeof data === "object" && data?.error ? data.error : res.statusText;
    throw new Error(msg || `HTTP ${res.status}`);
  }
  return data;
}

let toastTimer = null;
function toast(message, isError = false) {
  const el = $("#toast");
  el.textContent = message;
  el.classList.toggle("error", isError);
  el.classList.add("show");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => el.classList.remove("show"), 3200);
}

/* ---------------- charts ---------------- */

function hBarChart(container, rows, opts = {}) {
  const el = typeof container === "string" ? $(container) : container;
  if (!rows.length) {
    el.innerHTML = '<p class="muted">Нет данных</p>';
    return;
  }
  const rowH = opts.rowH || 27;
  const pad = 10;
  const labelW = opts.labelW || 170;
  const valueW = 96;
  const W = 980;
  const barMax = W - labelW - valueW;
  const H = rows.length * rowH + pad * 2;
  const max = opts.max || Math.max(...rows.map((r) => Number(r.value) || 0), 1e-9);
  const ticks = 4;
  let svg = `<svg viewBox="0 0 ${W} ${H}" role="img">`;
  for (let t = 0; t <= ticks; t++) {
    const x = labelW + (barMax * t) / ticks;
    svg += `<line class="grid-line" x1="${x}" y1="0" x2="${x}" y2="${H}"></line>`;
  }
  rows.forEach((r, i) => {
    const y = pad + i * rowH;
    const value = Number(r.value) || 0;
    const w = Math.max((value / max) * barMax, value > 0 ? 2 : 0);
    const label = String(r.label).length > 26 ? String(r.label).slice(0, 25) + "…" : String(r.label);
    const color = r.color || "#6366f1";
    const text = opts.fmt ? opts.fmt(value) : fmtNum(value);
    svg += `<text class="lbl" x="0" y="${y + rowH / 2 + 4}">${esc(label)}</text>`;
    svg += `<rect class="bar" x="${labelW}" y="${y + 6}" width="${w}" height="${rowH - 13}" rx="4" fill="${color}" opacity="0.9"><title>${esc(r.label)}: ${esc(text)}</title></rect>`;
    svg += `<text class="val" x="${labelW + w + 8}" y="${y + rowH / 2 + 4}">${esc(text)}</text>`;
  });
  svg += "</svg>";
  el.innerHTML = svg;
}

function kChart(container, rows) {
  const el = typeof container === "string" ? $(container) : container;
  if (!rows.length) {
    el.innerHTML = '<p class="muted">Нет данных</p>';
    return;
  }
  const W = 460;
  const H = 220;
  const padL = 34;
  const padB = 40;
  const padT = 16;
  const n = rows.length;
  const slot = (W - padL - 10) / n;
  const precKey = Object.keys(rows[0]).find((k) => k.startsWith("precision@")) || "precision@N_val";
  const silhouetteKey = "silhouette";
  const maxP = Math.max(...rows.map((r) => Number(r[precKey]) || 0), 1e-9);
  const maxS = Math.max(...rows.map((r) => Number(r[silhouetteKey]) || 0), 1e-9);
  let svg = `<svg viewBox="0 0 ${W} ${H}" role="img">`;
  for (let t = 0; t <= 4; t++) {
    const y = padT + ((H - padT - padB) * t) / 4;
    svg += `<line class="grid-line" x1="${padL}" y1="${y}" x2="${W - 8}" y2="${y}"></line>`;
  }
  rows.forEach((r, i) => {
    const x = padL + i * slot;
    const p = Number(r[precKey]) || 0;
    const s = Number(r[silhouetteKey]) || 0;
    const hp = ((H - padT - padB) * p) / maxP;
    const hs = ((H - padT - padB) * s) / maxS;
    const bw = slot * 0.3;
    svg += `<rect x="${x + slot * 0.14}" y="${H - padB - hp}" width="${bw}" height="${hp}" rx="4" fill="#6366f1" opacity="0.9"><title>k=${r.k}: precision ${p.toFixed(5)}</title></rect>`;
    svg += `<rect x="${x + slot * 0.14 + bw + 3}" y="${H - padB - hs}" width="${bw}" height="${hs}" rx="4" fill="#22d3ee" opacity="0.75"><title>k=${r.k}: silhouette ${s.toFixed(4)}</title></rect>`;
    svg += `<text class="lbl" x="${x + slot / 2}" y="${H - padB + 15}" text-anchor="middle">k=${r.k}</text>`;
    svg += `<text class="lbl" x="${x + slot / 2}" y="${H - padB + 29}" text-anchor="middle" style="font-size:9px">sil ${s.toFixed(3)}</text>`;
  });
  svg += `<rect x="${padL}" y="2" width="9" height="9" rx="2" fill="#6366f1"></rect>`;
  svg += `<text class="lbl" x="${padL + 14}" y="10">Precision@N (норм.)</text>`;
  svg += `<rect x="${padL + 136}" y="2" width="9" height="9" rx="2" fill="#22d3ee"></rect>`;
  svg += `<text class="lbl" x="${padL + 150}" y="10">Silhouette (норм.)</text>`;
  svg += "</svg>";
  el.innerHTML = svg;
}

/* ---------------- init ---------------- */

async function init() {
  bindTabs();
  bindModeSwitch();
  bindSearch();
  bindBasketActions();
  bindRun();

  try {
    const meta = await api("/api/meta");
    state.meta = meta;
    state.n = Number(meta.stats.n_recommendations) || 10;
    $("#nInput").value = state.n;
    renderTopStats(meta);
    renderAlgorithms(meta);
    renderBenchmark(meta);
    renderExplainers(meta);
    renderUsers(meta);
    await preloadBasket();
    await applyUrlParams();
    runRecommend(true);
  } catch (err) {
    toast(`Не удалось загрузить данные: ${err.message}`, true);
    console.error(err);
  }
}

async function applyUrlParams() {
  const params = new URLSearchParams(location.search);
  const alg = params.get("alg");
  if (alg && state.meta.algorithms.some((a) => a.id === alg)) {
    state.algorithm = alg;
    $$(".algo").forEach((b) => b.classList.toggle("active", b.dataset.alg === alg));
  }
  const n = Number(params.get("n"));
  if (n) {
    state.n = Math.max(1, Math.min(20, n));
    $("#nInput").value = state.n;
  }
  if (params.get("mode") === "user") {
    state.mode = "user";
    $$("#modeSwitch .seg").forEach((b) => b.classList.toggle("active", b.dataset.mode === "user"));
    $("#basketMode").classList.add("hidden");
    $("#userMode").classList.remove("hidden");
  }
  const user = Number(params.get("user"));
  if (user) await loadUser(user);
}

function bindTabs() {
  const activate = (name) => {
    const tab = $(`#tabs .tab[data-tab="${name}"]`);
    if (!tab) return;
    $$("#tabs .tab").forEach((t) => t.classList.toggle("active", t === tab));
    $$(".tab-panel").forEach((p) => p.classList.toggle("active", p.id === `tab-${name}`));
  };
  $$("#tabs .tab").forEach((tab) => {
    tab.addEventListener("click", () => {
      activate(tab.dataset.tab);
      history.replaceState(null, "", `#${tab.dataset.tab}`);
    });
  });
  const initial = (location.hash || "").replace("#", "").trim();
  if (initial) activate(initial);
}

function renderTopStats(meta) {
  const s = meta.stats;
  const items = [
    [s.users.toLocaleString("ru-RU"), "пользователей"],
    [s.catalog.toLocaleString("ru-RU"), "товаров"],
    [s.rules.toLocaleString("ru-RU"), "правил"],
    [s.clusters, "кластеров"],
  ];
  $("#topStats").innerHTML = items
    .map(([v, k]) => `<div class="top-stat"><div class="v">${esc(v)}</div><div class="k">${esc(k)}</div></div>`)
    .join("");
}

function renderAlgorithms(meta) {
  const grid = $("#algoGrid");
  grid.innerHTML = meta.algorithms
    .map(
      (a) => `
      <button class="algo ${a.id === state.algorithm ? "active" : ""}" data-alg="${esc(a.id)}" title="${esc(a.about)}">
        <div class="algo-name"><span class="dot ${esc(a.kind)}"></span>${esc(a.title)}</div>
        <div class="algo-sub">${esc(a.short)}</div>
      </button>`
    )
    .join("");
  $$(".algo", grid).forEach((btn) => {
    btn.addEventListener("click", () => {
      state.algorithm = btn.dataset.alg;
      $$(".algo", grid).forEach((b) => b.classList.toggle("active", b === btn));
    });
  });
}

/* ---------------- basket ---------------- */

async function preloadBasket() {
  const items = await api("/api/products?limit=5");
  items.forEach(addToBasket);
  renderBasket();
}

function addToBasket(product) {
  state.basket.set(product.id, product);
  renderBasket();
}

function renderBasket() {
  const wrap = $("#basketChips");
  const count = state.basket.size;
  $("#basketCount").textContent = count;
  if (!count) {
    wrap.innerHTML = '<div class="chips-empty">Добавьте 3–5 товаров, как в задании: «накидал в корзину — что посоветует».</div>';
    return;
  }
  wrap.innerHTML = Array.from(state.basket.values())
    .map(
      (p) => `
      <span class="chip" title="${esc(p.aisle || "")} · ${esc(p.department || "")}">
        <span class="chip-name">${esc(p.name)}</span>
        <button class="chip-x" data-remove="${p.id}" aria-label="Удалить">×</button>
      </span>`
    )
    .join("");
  $$(".chip-x", wrap).forEach((btn) => {
    btn.addEventListener("click", () => {
      state.basket.delete(Number(btn.dataset.remove));
      renderBasket();
    });
  });
}

function bindBasketActions() {
  $("#btnPopular").addEventListener("click", async () => {
    const items = await api("/api/products?limit=5");
    items.forEach(addToBasket);
  });
  $("#btnRandom").addEventListener("click", async () => {
    const items = await api("/api/random?n=5");
    items.forEach(addToBasket);
  });
  $("#btnClear").addEventListener("click", () => {
    state.basket.clear();
    renderBasket();
  });
}

function bindModeSwitch() {
  $$("#modeSwitch .seg").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.mode = btn.dataset.mode;
      $$("#modeSwitch .seg").forEach((b) => b.classList.toggle("active", b === btn));
      $("#basketMode").classList.toggle("hidden", state.mode !== "basket");
      $("#userMode").classList.toggle("hidden", state.mode !== "user");
    });
  });
}

/* ---------------- search ---------------- */

function bindSearch() {
  const input = $("#searchInput");
  const drop = $("#searchResults");
  let timer = null;
  let index = -1;
  let items = [];

  const hide = () => {
    drop.classList.add("hidden");
    drop.innerHTML = "";
    index = -1;
    items = [];
  };

  const open = (query) => {
    api(`/api/products?q=${encodeURIComponent(query)}&limit=20`)
      .then((rows) => {
        items = rows;
        index = -1;
        if (!rows.length) {
          drop.innerHTML = '<div class="drop-empty">Ничего не найдено</div>';
        } else {
          drop.innerHTML = rows
            .map(
              (p, i) => `
              <div class="drop-item" data-i="${i}">
                <span class="drop-name">${esc(p.name)}</span>
                <span class="drop-meta">${esc(p.department)}</span>
              </div>`
            )
            .join("");
        }
        drop.classList.remove("hidden");
        $$(".drop-item", drop).forEach((row) => {
          row.addEventListener("mousedown", (ev) => {
            ev.preventDefault();
            pick(Number(row.dataset.i));
          });
        });
      })
      .catch((err) => toast(err.message, true));
  };

  const pick = (i) => {
    const p = items[i];
    if (!p) return;
    addToBasket(p);
    input.value = "";
    hide();
    input.focus();
  };

  input.addEventListener("input", () => {
    clearTimeout(timer);
    const q = input.value.trim();
    if (!q) {
      open("");
      return;
    }
    timer = setTimeout(() => open(q), 180);
  });
  input.addEventListener("focus", () => open(input.value.trim()));
  input.addEventListener("keydown", (ev) => {
    if (drop.classList.contains("hidden")) return;
    const rows = $$(".drop-item", drop);
    if (ev.key === "ArrowDown" || ev.key === "ArrowUp") {
      ev.preventDefault();
      index = Math.max(0, Math.min(rows.length - 1, index + (ev.key === "ArrowDown" ? 1 : -1)));
      rows.forEach((r, i) => r.classList.toggle("active", i === index));
    } else if (ev.key === "Enter") {
      ev.preventDefault();
      if (index >= 0) pick(index);
      else if (rows.length) pick(0);
    } else if (ev.key === "Escape") {
      hide();
    }
  });
  document.addEventListener("click", (ev) => {
    if (!ev.target.closest(".search-wrap")) hide();
  });
}

/* ---------------- users ---------------- */

async function renderUsers(meta) {
  const suggest = $("#userSuggest");
  try {
    const rows = await api("/api/users?limit=8&lucky=1");
    suggest.innerHTML = rows
      .map((u) => `<button class="user-pill" data-uid="${u.user_id}">#${u.user_id} · ${u.history_size} тов.</button>`)
      .join("");
    $$(".user-pill", suggest).forEach((btn) => {
      btn.addEventListener("click", () => loadUser(Number(btn.dataset.uid)));
    });
    if (rows.length) loadUser(rows[0].user_id);
  } catch (err) {
    console.warn(err);
  }
  $("#btnLoadUser").addEventListener("click", () => {
    const id = Number($("#userInput").value);
    if (!id) return toast("Введите ID пользователя", true);
    loadUser(id);
  });
  $("#userInput").addEventListener("keydown", (ev) => {
    if (ev.key === "Enter") $("#btnLoadUser").click();
  });
  $("#btnLucky").addEventListener("click", findLuckyUser);
}

async function findLuckyUser() {
  const btn = $("#btnLucky");
  btn.disabled = true;
  btn.innerHTML = '<span class="spinner"></span>Ищу…';
  try {
    const res = await api(`/api/lucky?algorithm=${encodeURIComponent(state.algorithm)}&n=${state.n}`);
    await loadUser(res.user_id);
    toast(`Нашёл: пользователь #${res.user_id}, попаданий ${res.hits} из ${res.ground_truth} (${titleOf(res.algorithm)})`);
    if (state.mode === "user") runRecommend(false);
  } catch (err) {
    toast(err.message, true);
  } finally {
    btn.disabled = false;
    btn.textContent = "Найти пользователя с попаданием";
  }
}

async function loadUser(userId) {
  try {
    const profile = await api(`/api/user/${userId}`);
    state.userId = profile.user_id;
    state.userProfile = profile;
    $("#userInput").value = profile.user_id;
    const card = $("#userCard");
    card.classList.remove("hidden");
    const history = profile.history
      .slice(0, 60)
      .map((h) => `<span class="uc-item">${esc(h.name)}</span>`)
      .join("");
    card.innerHTML = `
      <div class="uc-top">
        <div><b>Пользователь #${profile.user_id}</b><div class="muted">${profile.orders} заказов в истории</div></div>
        <div style="text-align:right"><b>${profile.history_size}</b><div class="muted">товаров</div></div>
        <div style="text-align:right"><b>${profile.cluster}</b><div class="muted">кластер</div></div>
      </div>
      <div class="uc-history">${history}</div>
      <div class="muted" style="margin-top:8px">Следующий заказ (${profile.next_order_size} тов.) алгоритму не показывается — только для проверки после выдачи.</div>`;
  } catch (err) {
    toast(err.message, true);
  }
}

/* ---------------- recommend ---------------- */

function bindRun() {
  $("#btnRun").addEventListener("click", () => runRecommend(false));
  $("#btnCompare").addEventListener("click", () => runCompare());
  $("#nInput").addEventListener("change", () => {
    state.n = Math.max(1, Math.min(20, Number($("#nInput").value) || 10));
    $("#nInput").value = state.n;
  });
}

function buildPayload() {
  const payload = {
    items: state.mode === "basket" ? Array.from(state.basket.keys()) : [],
    user_id: state.mode === "user" ? state.userId : null,
    n: state.n,
  };
  if (state.mode === "basket" && !payload.items.length) {
    throw new Error("Корзина пуста — добавьте товары");
  }
  if (state.mode === "user" && !payload.user_id) {
    throw new Error("Выберите пользователя");
  }
  return payload;
}

async function runRecommend(auto = false) {
  if (state.busy) return;
  const btn = $("#btnRun");
  const payload = { ...buildPayload(), algorithm: state.algorithm };
  state.busy = true;
  btn.disabled = true;
  btn.innerHTML = auto ? "Рекомендую…" : '<span class="spinner"></span>Считаю…';
  try {
    const res = await api("/api/recommend", { method: "POST", body: payload });
    state.last = res;
    $("#compareWrap").classList.add("hidden");
    renderResult(res);
  } catch (err) {
    toast(err.message, true);
  } finally {
    state.busy = false;
    btn.disabled = false;
    btn.textContent = "Рекомендовать";
  }
}

function renderResult(res) {
  const algo = state.meta.algorithms.find((a) => a.id === res.algorithm) || {};
  const gt = new Set(res.ground_truth || []);
  const hits = new Set(res.hits || []);
  const head = $("#resultHead");
  head.innerHTML = `
    <div>
      <div class="result-title">${esc(algo.title || res.algorithm)}</div>
      <div class="result-sub">${esc(algo.about || "")}</div>
    </div>
    <div class="result-kpis">
      <div class="kpi"><div class="v">${fmtNum(res.latency_ms, 1)} мс</div><div class="k">latency</div></div>
      <div class="kpi"><div class="v">${res.candidates}</div><div class="k">C(u) / пул</div></div>
      <div class="kpi ${gt.size && hits.size ? "hit" : ""}"><div class="v">${gt.size ? `${hits.size}/${gt.size}` : "—"}</div><div class="k">попаданий</div></div>
    </div>`;

  $("#resultNotes").innerHTML = [
    ...(res.notes || []).map((n) => `<div class="note">${esc(n)}</div>`),
    gt.size && !hits.size
      ? '<div class="note">В следующий заказ на этот раз не попали — попробуйте другой алгоритм или кнопку «Найти пользователя с попаданием».</div>'
      : "",
  ].join("");

  $("#resultList").innerHTML = res.items
    .map(
      (it, i) => `
      <article class="rec ${hits.has(it.id) ? "is-hit" : ""}">
        <div class="rec-rank">${i + 1}</div>
        <div class="rec-main">
          <div class="rec-name" title="${esc(it.name)}">${esc(it.name)}</div>
          <div class="rec-meta">
            <span class="tag">${esc(it.department)}</span>
            <span class="tag">${esc(it.aisle)}</span>
            ${(it.tags || []).map((t) => `<span class="tag">${esc(t)}</span>`).join("")}
            ${hits.has(it.id) ? '<span class="tag hit">попадание</span>' : ""}
          </div>
          <div class="rec-reason">${esc(it.reason)}</div>
        </div>
        <div class="rec-side">
          <div class="rec-score-label">${esc(it.score_label)}</div>
          <div class="rec-bar"><i style="width:${Math.max(6, Math.min(100, (Number(it.score) || 0) * 100))}%"></i></div>
        </div>
      </article>`
    )
    .join("");

  const ground = $("#groundTruth");
  if (gt.size) {
    ground.classList.remove("hidden");
    const hitsCount = hits.size;
    ground.innerHTML = `
      <div class="ground-title">Проверка по следующему заказу</div>
      <div class="ground-sub">Заказ из holdout (eval_set=train) — алгоритм его не видел. Попаданий: ${hitsCount} из ${gt.size}.</div>
      <div class="ground-items">${res.ground_truth
        .map((id) => {
          const inTop = hits.has(id);
          const name = (state.last?.items || []).find((x) => x.id === id)?.name || `#${id}`;
          return `<span class="ground-item ${inTop ? "hit" : ""}">${esc(name)}</span>`;
        })
        .join("")}</div>`;
  } else {
    ground.classList.add("hidden");
  }
}

async function runCompare() {
  if (state.busy) return;
  const btn = $("#btnCompare");
  state.busy = true;
  btn.disabled = true;
  btn.innerHTML = '<span class="spinner"></span>Сравниваю…';
  try {
    const payload = { ...buildPayload(), n: state.n, algorithms: state.meta.algorithms.map((a) => a.id) };
    const res = await api("/api/compare", { method: "POST", body: payload });
    state.compare = res.results;
    renderCompare(res.results);
  } catch (err) {
    toast(err.message, true);
  } finally {
    state.busy = false;
    btn.disabled = false;
    btn.textContent = "Сравнить все алгоритмы";
  }
}

function renderCompare(results) {
  const wrap = $("#compareWrap");
  const gt = new Set(results.find((r) => r.ground_truth?.length)?.ground_truth || []);
  let bestAlg = null;
  if (gt.size) {
    let best = -1;
    results.forEach((r) => {
      const rate = (r.hits || []).length;
      if (rate > best) {
        best = rate;
        bestAlg = r.algorithm;
      }
    });
  }
  wrap.classList.remove("hidden");
  wrap.innerHTML = `
    <div class="panel" style="padding:16px">
      <div class="panel-head">
        <div><h3>Все алгоритмы на этой корзине</h3>
        <p class="muted">${gt.size ? "Зелёным отмечены попадания в следующий заказ." : "Режим своей корзины: попадания появятся при выборе реального пользователя."}</p></div>
      </div>
      <div class="compare-grid">
        ${results
          .map((r) => {
            if (r.error) {
              return `<div class="cmp-card"><div class="cmp-head">${esc(SHORT[r.algorithm] || r.algorithm)}</div><div class="cmp-sub">ошибка: ${esc(r.error)}</div></div>`;
            }
            const hits = new Set(r.hits || []);
            const list = r.items
              .slice(0, 6)
              .map(
                (it, i) =>
                  `<li class="${hits.has(it.id) ? "hit" : ""}"><span class="rank">${i + 1}</span><span class="nm" title="${esc(it.name)}">${esc(it.name)}</span></li>`
              )
              .join("");
            const rate = r.ground_truth?.length ? `${(r.hits || []).length}/${r.ground_truth.length}` : "—";
            return `
              <div class="cmp-card ${r.algorithm === bestAlg ? "best" : ""}">
                <div class="cmp-head"><span class="dot ${esc((state.meta.algorithms.find((a) => a.id === r.algorithm) || {}).kind || "spec")}"></span>${esc(titleOf(r.algorithm))}</div>
                <div class="cmp-sub">${fmtNum(r.latency_ms, 1)} мс · пул ${r.candidates}</div>
                <ul class="cmp-list">${list}</ul>
                <div class="cmp-footer"><span>попаданий: ${rate}</span><span>${r.algorithm === bestAlg ? "лучший" : ""}</span></div>
              </div>`;
          })
          .join("")}
      </div>
    </div>`;
  wrap.scrollIntoView({ behavior: "smooth", block: "nearest" });
}

/* ---------------- benchmark ---------------- */

function metricOptions(meta) {
  const n = meta.stats.n_recommendations || 10;
  const rows = meta.benchmark || [];
  if (!rows.length) return [];
  const keys = Object.keys(rows[0]);
  const opts = [];
  const push = (key, label) => {
    if (keys.includes(key)) opts.push({ key, label });
  };
  push(`val_precision@${n}`, `Precision@${n} (val)`);
  push(`val_recall@${n}`, `Recall@${n} (val)`);
  push(`val_map@${n}`, `MAP@${n} (val)`);
  push(`val_hit_rate@${n}`, `HitRate@${n} (val)`);
  push("val_coverage", "Coverage (val)");
  push(`test_precision@${n}`, `Precision@${n} (test)`);
  push(`test_map@${n}`, `MAP@${n} (test)`);
  push("latency_ms", "Latency, мс");
  return opts;
}

function renderBenchmark(meta) {
  const rows = meta.benchmark || [];
  const opts = metricOptions(meta);
  if (!rows.length) {
    $("#benchChart").innerHTML = '<p class="muted">Бенчмарк ещё не посчитан: `python scripts/benchmark_all.py --tag ' + esc(meta.tag) + "`</p>";
    return;
  }
  state.metric = state.metric || opts[0].key;
  const sw = $("#metricSwitch");
  sw.innerHTML = opts
    .map((o) => `<button data-metric="${esc(o.key)}" class="${o.key === state.metric ? "active" : ""}">${esc(o.label)}</button>`)
    .join("");
  $$("button", sw).forEach((btn) => {
    btn.addEventListener("click", () => {
      state.metric = btn.dataset.metric;
      $$("button", sw).forEach((b) => b.classList.toggle("active", b === btn));
      drawBenchChart();
    });
  });
  drawBenchChart();
  renderBenchTable(meta);
  const n = meta.stats.n_recommendations || 10;
  $("#benchSub").textContent = `Единый temporal split · ${meta.stats.users} пользователей · N=${n} · seed=${meta.stats.seed ?? 42}`;
}

function drawBenchChart() {
  const rows = [...(state.meta.benchmark || [])];
  const key = state.metric;
  const isLatency = key === "latency_ms";
  rows.sort((a, b) => Number(b[key]) - Number(a[key]));
  const items = rows.map((r) => ({
    label: SHORT[r.model] || r.model,
    value: Number(r[key]) || 0,
    color: kindColor[r.kind] || "#6366f1",
  }));
  hBarChart($("#benchChart"), items, {
    labelW: 140,
    fmt: (v) => (isLatency ? `${v.toFixed(0)}` : v.toFixed(5)),
  });
}

function renderBenchTable(meta) {
  const rows = meta.benchmark || [];
  const n = meta.stats.n_recommendations || 10;
  const cols = [
    { k: "model", label: "Модель" },
    { k: `val_precision@${n}`, label: "P@N" },
    { k: `val_recall@${n}`, label: "R@N" },
    { k: `val_map@${n}`, label: "MAP@N" },
    { k: `val_hit_rate@${n}`, label: "Hit@N" },
    { k: "val_coverage", label: "Cov" },
    { k: `test_precision@${n}`, label: "P@N test" },
    { k: `test_map@${n}`, label: "MAP test" },
    { k: "latency_ms", label: "Latency, мс" },
  ].filter((c) => c.k === "model" || rows.length && rows[0][c.k] !== undefined);
  const best = {};
  cols.forEach((c) => {
    if (c.k === "model") return;
    const values = rows.map((r) => Number(r[c.k]) || 0);
    best[c.k] = c.k === "latency_ms" ? Math.min(...values) : Math.max(...values);
  });
  const sorted = [...rows].sort((a, b) => Number(b[cols[1].k]) - Number(a[cols[1].k]));
  const thead = `<thead><tr>${cols.map((c) => `<th>${esc(c.label)}</th>`).join("")}</tr></thead>`;
  const tbody = sorted
    .map((r) => {
      const cells = cols
        .map((c) => {
          if (c.k === "model") {
            return `<td class="model">${esc(SHORT[r.model] || r.model)}<span class="kind-pill ${esc(r.kind)}">${esc(r.kind)}</span></td>`;
          }
          const v = Number(r[c.k]) || 0;
          const isBest = v === best[c.k] && v > 0;
          const text = c.k === "latency_ms" ? v.toFixed(0) : c.k.endsWith("coverage") || c.k.includes("precision") || c.k.includes("recall") || c.k.includes("map") || c.k.includes("hit") ? v.toFixed(5) : fmtNum(v);
          return `<td class="${isBest ? "best" : ""}">${text}</td>`;
        })
        .join("");
      return `<tr>${cells}</tr>`;
    })
    .join("");
  $("#benchTable").innerHTML = thead + `<tbody>${tbody}</tbody>`;
}

/* ---------------- explainers / cold / extra ---------------- */

function renderExplainers(meta) {
  const rows = meta.explainers || [];
  const focus = rows.filter((r) => ["A1", "A2", "A3"].includes(r.model));
  const items = focus
    .map((r) => ({
      label: `${r.model} · ${r.explainer}`,
      value: Number(r.fidelity) || 0,
      color: r.model === "A3" ? "#34d399" : r.model === "A2" ? "#a78bfa" : "#22d3ee",
    }))
    .sort((a, b) => b.value - a.value);
  hBarChart($("#explChart"), items, { labelW: 180, fmt: (v) => v.toFixed(3) });

  const k = meta.k_selection || [];
  kChart($("#kChart"), k);

  const cold = meta.cold_start || [];
  if (cold.length) {
    const cols = Object.keys(cold[0]);
    $("#coldTable").innerHTML =
      `<thead><tr>${cols.map((c) => `<th>${esc(c)}</th>`).join("")}</tr></thead>` +
      `<tbody>${cold
        .map((r) => `<tr>${cols.map((c) => `<td class="${c === "model" ? "model" : ""}">${typeof r[c] === "number" ? fmtNum(r[c], 4) : esc(r[c])}</td>`).join("")}</tr>`)
        .join("")}</tbody>`;
  }
  const extra = meta.extra || [];
  if (extra.length) {
    const focusExtra = extra.filter((r) => ["A1", "A2", "A3", "baseline_popularity"].includes(r.model));
    const cols = ["model", "latency_ms", "empty_cu_share", "fallback_share", "cand_mean"];
    $("#extraTable").innerHTML =
      `<thead><tr>${cols.map((c) => `<th>${esc(c)}</th>`).join("")}</tr></thead>` +
      `<tbody>${focusExtra
        .map((r) => `<tr>${cols.map((c) => `<td class="${c === "model" ? "model" : ""}">${c === "model" ? esc(r[c]) : fmtNum(r[c], 4)}</td>`).join("")}</tr>`)
        .join("")}</tbody>`;
  }
}

document.addEventListener("DOMContentLoaded", init);
