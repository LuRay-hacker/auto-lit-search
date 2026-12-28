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

function show(card, state) {
  for (const button of card.querySelectorAll("[data-field]")) {
    const current = state[button.dataset.field];
    let value = JSON.parse(button.dataset.value);
    if (typeof value === "boolean") value = Number(value);
    button.setAttribute("aria-pressed", String(current !== null && current === value));
  }
}

document.addEventListener("click", async (event) => {
  const button = event.target.closest("button");
  if (!button) return;

  if (button.dataset.toggle) {
    const open = button.getAttribute("aria-expanded") === "true";
    button.setAttribute("aria-expanded", String(!open));
    return;
  }

  if (button.dataset.field) {
    const card = button.closest("[data-endpoint]");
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
      const card = button.closest("[data-paper]");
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

// 向 Zotero 查詢哪些已經存過，收合的內容等展開時才查。Zotero 沒開就略過，不打擾使用者。
async function findSaved() {
  for (const button of document.querySelectorAll("[data-zotero]:not([data-checked])")) {
    if (button.closest("details:not([open])")) continue;
    button.dataset.checked = "";
    const id = button.closest("[data-paper]").dataset.paper;
    const response = await fetch(`/api/papers/${id}/zotero`).catch(() => null);
    if (!response?.ok) return;
    const { key } = await response.json();
    if (key && !button.disabled) showSaved(button, key);
  }
}
findSaved();
// toggle 不會往上傳，要在擷取階段接收。
document.addEventListener("toggle", findSaved, true);

// 儲存卡片中改過的文字欄位（理由、備註）。
async function saveText(card) {
  const change = {};
  const boxes = [...card.querySelectorAll("[data-text]")].filter((b) => b.value !== b.defaultValue);
  if (!boxes.length) return false;
  for (const box of boxes) change[box.dataset.text] = box.value;
  await save(card, change);
  for (const box of boxes) box.defaultValue = change[box.dataset.text];
  return true;
}

document.addEventListener("focusout", async (event) => {
  if (!event.target.matches("[data-text]")) return;
  try {
    if (await saveText(event.target.closest("[data-endpoint]"))) say("文字已儲存");
  } catch (error) {
    say(`文字沒有存成功：${error.message}`, true);
  }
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
