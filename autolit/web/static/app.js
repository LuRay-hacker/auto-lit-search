"use strict";

const toast = document.getElementById("toast");
let toastTimer;
function say(text, isError = false) {
  toast.textContent = text;
  toast.className = isError ? "show error" : "show";
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => (toast.className = ""), isError ? 8000 : 2000);
}

async function post(url, body) {
  let response;
  try {
    response = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
  } catch {
    throw new Error("連不上本機程式，請確認它仍在執行");
  }
  const data = await response.json().catch(() => ({}));
  if (!response.ok) {
    throw new Error(typeof data.detail === "string" ? data.detail : "伺服器發生錯誤");
  }
  return data;
}

// 同一張卡片依序儲存，連續點擊時以最後一次為準。
const queues = new WeakMap();
function save(card, change) {
  const body = { ...change };
  if (card.dataset.context) body.context = card.dataset.context;
  if (card.dataset.rater) body.rater = card.dataset.rater;
  if (card.dataset.run) body.run_id = Number(card.dataset.run);
  const job = (queues.get(card) || Promise.resolve())
    .catch(() => {})
    .then(() => post(card.dataset.endpoint, body));
  queues.set(card, job);
  return job;
}

const wide = matchMedia("(min-width: 1180px)");
const reader = document.querySelector(".reader");
const MARKS = { later: "稍後讀", read: "已讀", adopted: "已採用", kept: "已保留", rejected: "已否決" };
let current = null;

// 選取中的論文，內容在閱讀區而不在卡片裡。
function cardOf(element) {
  return element.closest("[data-endpoint]") || (element.closest(".reader") ? current : null);
}

function within(card, selector) {
  const places = card === current ? [card, reader] : [card];
  return places.flatMap((place) => [...place.querySelectorAll(selector)]);
}

function showMark(card, state) {
  const mark = card.querySelector("[data-mark]");
  const name = "reading_state" in state ? state.reading_state : state.status;
  if (!mark || name === undefined) return;
  const next = MARKS[name] ? name : "";
  if (next === mark.dataset.mark) return;
  for (const [key, change] of [[mark.dataset.mark, -1], [next, 1]]) {
    for (const count of document.querySelectorAll(`[data-count="${key}"]`)) {
      count.textContent = Math.max(0, Number(count.textContent) + change) || "";
    }
  }
  mark.dataset.mark = next;
  mark.textContent = MARKS[next] || "";
}

function show(card, state) {
  showMark(card, state);
  for (const button of within(card, "[data-field]")) {
    const current = state[button.dataset.field];
    let value = JSON.parse(button.dataset.value);
    if (typeof value === "boolean") value = Number(value);
    button.setAttribute("aria-pressed", String(current !== null && current === value));
  }
}

document.addEventListener("click", async (event) => {
  const button = event.target.closest("button");
  if (!button) return;

  if (button.dataset.field) {
    const card = cardOf(button);
    // 再點一次已選的項目就取消。
    const clear = button.getAttribute("aria-pressed") === "true";
    const value = clear ? null : JSON.parse(button.dataset.value);
    try {
      show(card, await save(card, { [button.dataset.field]: value }));
      const verdict = button.dataset.field === "worth_reading";
      if (verdict && !clear && card.dataset.context === "calibration") {
        await saveText(card);
        location.href = card.dataset.after;
        return;
      }
      say(clear ? "已取消" : "已儲存");
    } catch (error) {
      say(`沒有存成功：${error.message}`, true);
    }
  } else if ("zotero" in button.dataset) {
    button.disabled = true;
    button.textContent = "存入中…";
    say("如果 Zotero 跳出視窗，請在那裡選擇是否允許");
    try {
      const card = cardOf(button);
      const { key, created } = await post(`/api/papers/${card.dataset.paper}/zotero`, {});
      showSaved(button, key);
      say(created ? "已存進 Zotero" : "Zotero 裡已經有這篇，沒有重複新增");
    } catch (error) {
      button.disabled = false;
      button.textContent = "存進 Zotero";
      say(`${error.message}。也可以下載 RIS 檔再匯入。`, true);
    }
  } else if (button.dataset.activate) {
    if (!confirm("改用這一版後，進行中的版本比較會結束。要繼續嗎？")) return;
    button.disabled = true;
    try {
      await post(`/api/ranker-versions/${button.dataset.activate}/activate`, {});
      location.reload();
    } catch (error) {
      button.disabled = false;
      say(`沒有切換：${error.message}`, true);
    }
  } else if ("createCalibration" in button.dataset) {
    button.disabled = true;
    button.textContent = "正在產生…";
    try {
      await post("/api/calibration", {});
      location.reload();
    } catch (error) {
      button.disabled = false;
      button.textContent = "產生標記清單";
      say(error.message, true);
    }
  }
});

function showSaved(button, key) {
  const link = document.createElement("a");
  link.href = `zotero://select/library/items/${encodeURIComponent(key)}`;
  link.textContent = "已在 Zotero";
  button.replaceWith(link);
}

const evaluation = document.querySelector("[data-evaluation]");
if (evaluation) {
  load(evaluation, "/quality/evaluation", "無法計算回測結果，請重新整理再試一次。");
}

function load(box, url, failure) {
  return fetch(url)
    .then((response) => (response.ok ? response.text() : Promise.reject(new Error())))
    .then((html) => (box.innerHTML = html))
    .catch(() => (box.textContent = failure));
}

document.querySelector(".health")?.addEventListener(
  "toggle",
  () => load(document.querySelector("[data-next]"), "/status/next", "無法查詢下次檢查時間。"),
  { once: true },
);

// 執行紀錄的目前進度：頁面看得到時才定時讀取，內容有變才更新畫面。
const progressBox = document.querySelector("[data-now]");
if (progressBox) {
  let timer;
  const check = async () => {
    clearTimeout(timer);
    if (document.hidden) return;
    const html = await fetch("/activity/now")
      .then((response) => (response.ok ? response.text() : null))
      .catch(() => null);
    const focused = progressBox.contains(document.activeElement);
    if (html !== null && !focused && html !== progressBox.dataset.last) {
      progressBox.innerHTML = html;
      progressBox.dataset.last = html;
    }
    const active = progressBox.querySelector("[data-active]")?.dataset.active;
    timer = setTimeout(check, active ? 4000 : 10000);
  };
  document.addEventListener("visibilitychange", check);
  check();
}

// 向 Zotero 查詢哪些已經存過，收合的內容等展開時才查。Zotero 沒開就略過，不打擾使用者。
async function findSaved() {
  for (const button of document.querySelectorAll("[data-zotero]:not([data-checked])")) {
    if (button.closest("details:not([open])")) continue;
    button.dataset.checked = "";
    const id = cardOf(button).dataset.paper;
    const response = await fetch(`/api/papers/${id}/zotero`).catch(() => null);
    if (!response?.ok) return;
    const { key } = await response.json();
    if (key && !button.disabled) showSaved(button, key);
  }
}
findSaved();
// toggle 不會往上傳，要在擷取階段接收。
document.addEventListener("toggle", findSaved, true);

// 儲存卡片中改過的文字欄位（理由、備註）。正在儲存的不重送。
const sending = new Map();
async function saveText(card) {
  const boxes = within(card, "[data-text]").filter((box) => box.value !== box.defaultValue);
  const fresh = boxes.filter((box) => sending.get(box)?.value !== box.value);
  if (fresh.length) {
    const change = Object.fromEntries(fresh.map((box) => [box.dataset.text, box.value]));
    const job = save(card, change).then(() => {
      for (const box of fresh) box.defaultValue = change[box.dataset.text];
    });
    for (const box of fresh) sending.set(box, { value: box.value, job });
    const clear = () => {
      for (const box of fresh) if (sending.get(box)?.job === job) sending.delete(box);
    };
    job.then(clear, clear);
  }
  await Promise.all(boxes.map((box) => sending.get(box)?.job));
  return fresh.length > 0;
}

function saveQuietly(card) {
  return saveText(card).then(
    (saved) => saved && say("文字已儲存"),
    (error) => say(`文字沒有存成功：${error.message}`, true),
  );
}

document.addEventListener("focusout", (event) => {
  if (event.target.matches("[data-text]")) saveQuietly(cardOf(event.target));
});

// 文字還沒存就離開時提醒。
window.addEventListener("beforeunload", (event) => {
  for (const box of document.querySelectorAll("[data-text]")) {
    if (box.value !== box.defaultValue) event.preventDefault();
  }
});

document.addEventListener("keydown", (event) => {
  const card = document.querySelector('[data-context="calibration"]');
  if (!card || event.repeat || event.ctrlKey || event.altKey || event.metaKey) return;
  if (event.target.closest("textarea, input")) return;
  const target = {
    1: ".verdict .yes",
    2: ".verdict .no",
    ArrowLeft: "[data-prev]",
    ArrowRight: "[data-next]",
  }[event.key];
  const element = target && document.querySelector(target);
  if (element && element.getAttribute("aria-pressed") !== "true") element.click();
});

document.addEventListener("change", (event) => {
  if (event.target.matches("select[data-submit]")) event.target.form.requestSubmit();
});

// 三欄版面：把選取那一篇的內容移到閱讀區，縮小視窗時移回原位，內容只有一份。
const cards = reader ? [...document.querySelectorAll(".cards > .paper")] : [];
let moved = [];
let copies = [];

function move(node, target) {
  const mark = document.createComment("");
  node.replaceWith(mark);
  target.append(node);
  moved.push([node, mark]);
}

function putBack() {
  for (const copy of copies) copy.remove();
  for (const [node, mark] of moved) mark.replaceWith(node);
  copies = [];
  moved = [];
}

function copyOf(node) {
  const copy = node.cloneNode(true);
  copies.push(copy);
  return copy;
}

// 標題等資訊在清單和閱讀區都需要，閱讀區用複製的。
function addHeading(card, detail) {
  let meta = detail.querySelector(":scope > .meta");
  if (!meta) {
    meta = document.createElement("p");
    meta.className = "meta";
    copies.push(meta);
    detail.prepend(meta);
  }
  meta.prepend(...[...card.querySelectorAll('[data-copy="tag"]')].map(copyOf));
  const heading = document.createElement("h2");
  heading.className = "title";
  const title = card.querySelector('[data-copy="title"]');
  heading.textContent = title.textContent;
  if (title.lang) heading.lang = title.lang;
  copies.push(heading);
  meta.after(heading);
  const authors = detail.querySelector(":scope > .authors");
  (authors || heading).after(...[...card.querySelectorAll('[data-copy="text"]')].map(copyOf));
}

function select(card, remember = true) {
  if (card === current) return;
  if (current) {
    saveQuietly(current);
    current.classList.remove("selected");
    current.querySelector("summary").removeAttribute("aria-current");
    putBack();
  }
  current = card;
  const detail = card.querySelector(".detail");
  for (const node of card.querySelectorAll("[data-tool]")) {
    move(node, reader.querySelector(`.toolbar .${node.dataset.tool}`));
  }
  move(detail, reader.querySelector(".page"));
  addHeading(card, detail);
  card.classList.add("selected");
  card.querySelector("summary").setAttribute("aria-current", "true");
  // Tab 只停在選取的那一列，換篇用上下鍵。
  for (const other of cards) other.querySelector("summary").tabIndex = other === card ? 0 : -1;
  const day = card.closest(".day");
  if (day) day.open = true;
  card.scrollIntoView({ block: "nearest" });
  reader.scrollTop = 0;
  const place = cards.indexOf(card);
  // 不用 disabled，否則連按到最後一篇時焦點會消失。
  for (const [step, end] of [[-1, 0], [1, cards.length - 1]]) {
    reader.querySelector(`[data-step="${step}"]`).setAttribute("aria-disabled", place === end);
  }
  if (remember) {
    // 重新整理或從別頁返回時，仍停在同一篇。
    history.replaceState(null, "", `#${card.id}`);
    document.getElementById("picked").textContent = `閱讀區：${reader.querySelector(".title").textContent}`;
  }
  findSaved();
}

function linked() {
  return cards.find((card) => card.id === decodeURIComponent(location.hash.slice(1)));
}

function arrange() {
  if (wide.matches) {
    const open = cards.find((card) => card.querySelector(".fold").open);
    for (const card of cards) card.querySelector(".fold").open = false;
    reader.hidden = false;
    select(linked() || open || cards[0], false);
  } else {
    const card = current || linked();
    for (const each of cards) each.querySelector("summary").removeAttribute("tabindex");
    if (current) {
      putBack();
      current.classList.remove("selected");
      current.querySelector("summary").removeAttribute("aria-current");
      current = null;
    }
    reader.hidden = true;
    if (card) {
      const day = card.closest(".day");
      if (day) day.open = true;
      card.querySelector(".fold").open = true;
      card.scrollIntoView();
    }
  }
}

if (cards.length) {
  for (const card of cards) {
    card.addEventListener("click", (event) => {
      if (!wide.matches || event.target.closest("a, button, input, textarea")) return;
      event.preventDefault();
      select(card);
    });
  }
  reader.addEventListener("click", (event) => {
    const step = event.target.closest("[data-step]");
    const next = step && cards[cards.indexOf(current) + Number(step.dataset.step)];
    if (next) select(next);
  });
  // 上下鍵在各列與日期標題間移動；從選取的那列按 Tab 直接到右側工具列。
  document.querySelector(".content").addEventListener("keydown", (event) => {
    const row = event.target;
    if (!wide.matches || event.ctrlKey || event.altKey || event.metaKey) return;
    if (!row.matches(".day > summary, .cards .fold > summary")) return;
    if (event.key === "Tab" && !event.shiftKey && row.matches(".selected .fold > summary")) {
      event.preventDefault();
      reader.querySelector(".toolbar :is(button, a)").focus();
      return;
    }
    const step = { ArrowUp: -1, ArrowDown: 1 }[event.key];
    if (!step || event.shiftKey) return;
    event.preventDefault();
    const rows = [...document.querySelectorAll(".day > summary, .cards .fold > summary")].filter(
      (each) => each.matches(".day > summary") || each.closest(".day")?.open !== false,
    );
    const next = rows[rows.indexOf(row) + step];
    if (!next) return;
    const card = next.closest(".cards > .paper");
    if (card) select(card);
    next.focus({ preventScroll: Boolean(card) });
  });
  addEventListener("hashchange", () => {
    const card = linked();
    if (!card) return;
    if (wide.matches) select(card);
    else card.querySelector(".fold").open = true;
  });
  wide.addEventListener("change", arrange);
  arrange();
}

// 「更多」選單：按 Esc、點外面或移到別處時關閉。
const menu = document.querySelector(".menu");
document.addEventListener("click", (event) => {
  if (!menu.contains(event.target)) menu.open = false;
});
menu.addEventListener("focusout", (event) => {
  if (event.relatedTarget && !menu.contains(event.relatedTarget)) menu.open = false;
});
document.addEventListener("keydown", (event) => {
  if (event.key !== "Escape" || !menu.open) return;
  menu.open = false;
  menu.querySelector("summary").focus();
});
