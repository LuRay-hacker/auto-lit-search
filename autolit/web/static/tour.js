// 新手教學：先詢問，再一步一步標出畫面上的位置。只讀畫面，不會送出或更動任何資料。
(() => {
  const ask = document.getElementById("tour-ask");
  const tour = document.getElementById("tour");
  const spot = tour.querySelector(".spot");
  const tip = tour.querySelector(".tip");
  const back = tour.querySelector("[data-tour-back]");
  const forward = tour.querySelector("[data-tour-next]");
  const desktop = matchMedia("(min-width: 1180px)");
  const phone = matchMedia("(max-width: 599px)");
  const GAP = 12;

  // 瀏覽器可能不允許儲存，這時不主動詢問，也不換頁，其餘照常。
  function store(area) {
    try {
      const storage = window[area];
      storage.setItem("tour-test", "1");
      storage.removeItem("tour-test");
      return storage;
    } catch {
      return null;
    }
  }
  const session = store("sessionStorage");
  const local = store("localStorage");

  const shown = (element) => element && element.getClientRects().length > 0;
  const all = (selector) => [...document.querySelectorAll(selector)].filter(shown);
  const link = (href) => all(`:is(.side, .top) nav > a[href="${href}"]`).slice(0, 1);
  const first = (selector) => all(selector).slice(0, 1);

  // needed：沒有目標就略過這一步。其他步驟找不到時改標導覽列，再沒有就置中說明。
  const STEPS = {
    daily: {
      page: "/",
      title: "每日新論文",
      text: () => "系統每天把挑出的新論文放在這裡。先看最上面幾篇就好。",
      find: () => link("/"),
    },
    list: {
      page: "/",
      needed: true,
      title: "論文清單",
      text: () => "每篇都有一句中文說明。標籤寫著 AI 專家認為值不值得讀，以及推薦理由是依據全文，還是只依據摘要。",
      find: () => first(".cards > .paper"),
      narrow: () => first(".cards .fold > summary"),
    },
    reader: {
      page: "/",
      needed: true,
      title: "閱讀內容",
      text: () =>
        (desktop.matches ? "點左邊的論文，這裡就會顯示" : "點標題展開，就會看到") +
        "中文分析和原文引句。虛線框是系統的推測，不是論文的結論。",
      find: () => first(".reader .page"),
      narrow: () => first(".cards .fold[open] > .detail"),
      open: true,
    },
    buttons: {
      page: "/",
      needed: true,
      title: "常用按鈕",
      text: () =>
        desktop.matches
          ? "稍後讀、已讀、PDF 和存進 Zotero 固定在這裡，最右邊是上一篇和下一篇。都是選填，不按也沒關係。"
          : "這裡可以標成稍後讀或已讀。展開後，最下面有 PDF 和存進 Zotero。都是選填，不按也沒關係。",
      find: () => first(".toolbar"),
      narrow: () => first(".cards .quick"),
    },
    library: {
      page: "/library?list=picks",
      title: "舊論文庫",
      text: () => "較早發表的論文放在這裡，先看「舊論文精選」就好。要找特定論文，可以搜尋、改排序或限定日期。",
      find: () => [...first(".tabs"), ...first("#filters")],
      nav: "/library?list=picks",
    },
    proposals: {
      page: "/proposals",
      title: "研究方向",
      text: () => "系統從論文整理出可以研究的題目。採用、保留或否決由你決定，也可以先不選。",
      find: () => first(".toolbar .left"),
      narrow: () => first(".cards .fold[open] .verdict"),
      nav: "/proposals",
      open: true,
    },
    more: {
      title: "其他功能",
      text: () =>
        desktop.matches
          ? "稍後讀、已讀清單、推薦成效、匯入 PDF 和執行紀錄都在這裡。想重看教學，按最下面的「新手教學」。"
          : "已讀清單、推薦成效、匯入 PDF 和執行紀錄都在「更多」裡。想重看教學，也從這裡打開。",
      find: () => [...link("/library?list=later"), ...link("/library?list=read"), ...first(".side .tools")],
      narrow: () => first(".menu > summary"),
    },
  };

  let state = null; // { steps, at, from }
  let opened = []; // 教學時暫時展開的內容，換步驟就收回
  let origin = null; // 結束後焦點要回到的地方

  function remember() {
    if (state) session?.setItem("tour", JSON.stringify(state));
    else session?.removeItem("tour");
  }

  const pathOf = (url) => new URL(url, location.href).pathname;
  const isHere = (id) => !STEPS[id].page || pathOf(STEPS[id].page) === location.pathname;

  function fold() {
    for (const details of opened) details.open = false;
    opened = [];
  }

  function unfold(step) {
    const paper = document.querySelector(".cards > .paper");
    const inner = !desktop.matches && step.open ? paper?.querySelector(".fold") : null;
    const day = step.needed ? paper?.closest(".day") : null;
    for (const details of [day, inner]) {
      if (!details || details.open) continue;
      details.open = true;
      opened.push(details);
    }
  }

  function targets(id) {
    const step = STEPS[id];
    if (!isHere(id)) return step.nav ? link(step.nav) : [];
    const found = (!desktop.matches && step.narrow ? step.narrow : step.find)();
    return found.length || !step.nav ? found : link(step.nav);
  }

  function bounds(elements) {
    const boxes = elements.map((element) => element.getBoundingClientRect());
    return {
      left: Math.min(...boxes.map((box) => box.left)) - 4,
      top: Math.min(...boxes.map((box) => box.top)) - 4,
      right: Math.max(...boxes.map((box) => box.right)) + 4,
      bottom: Math.max(...boxes.map((box) => box.bottom)) + 4,
    };
  }

  function put(element, box) {
    for (const [name, value] of Object.entries(box)) element.style[name] = `${Math.round(value)}px`;
  }

  // 說明卡放在目標旁邊，依序試右、左、下、上。放不下時留在右下角。
  function beside(box, width, height) {
    const top = Math.min(Math.max(box.top, GAP), innerHeight - height - GAP);
    const left = Math.min(Math.max(box.left, GAP), innerWidth - width - GAP);
    const places = [
      { left: box.right + GAP, top },
      { left: box.left - GAP - width, top },
      { left, top: box.bottom + GAP },
      { left, top: box.top - GAP - height },
    ];
    const fits = (place) =>
      place.left >= GAP &&
      place.top >= GAP &&
      place.left + width <= innerWidth - GAP &&
      place.top + height <= innerHeight - GAP;
    return places.find(fits) || { left: innerWidth - width - GAP, top: innerHeight - height - GAP };
  }

  function place() {
    const elements = targets(state.steps[state.at]);
    const { width, height } = tip.getBoundingClientRect();
    const fixed = elements[0]?.closest(".side, .top, .toolbar");
    let floor = innerHeight - GAP;
    let ceiling = GAP;
    let spotFloor = floor;
    if (!desktop.matches) {
      // 較窄的畫面：說明卡固定在下方（手機在底部導覽列上面），目標捲到它上面。
      const bar = document.querySelector(".top nav").getBoundingClientRect();
      if (phone.matches) floor = bar.top - GAP;
      else ceiling = document.querySelector(".top").getBoundingClientRect().bottom + 4;
      spotFloor = floor - height - GAP;
      if (elements.length && !fixed) {
        scrollBy({ top: bounds(elements).top - ceiling - GAP, behavior: "instant" });
      }
    } else if (elements.length && !fixed) {
      elements[0].closest(".cards")?.closest(".content")?.scrollTo({ top: 0, behavior: "instant" });
      elements[0].scrollIntoView({ block: "nearest", behavior: "instant" });
      document.querySelector(".reader")?.scrollTo({ top: 0, behavior: "instant" });
    }
    spot.classList.toggle("none", !elements.length);
    if (!elements.length) {
      put(spot, { left: innerWidth / 2, top: innerHeight / 2, width: 0, height: 0 });
      put(tip, { left: (innerWidth - width) / 2, top: Math.max(GAP, (innerHeight - height) / 2) });
      return;
    }
    const box = bounds(elements);
    box.left = Math.max(box.left, 4);
    box.right = Math.min(box.right, document.documentElement.clientWidth - 4);
    if (fixed) {
      box.top = Math.max(box.top, 4);
      box.bottom = Math.min(box.bottom, innerHeight - 4);
    } else {
      box.top = Math.max(box.top, ceiling);
      box.bottom = Math.min(box.bottom, spotFloor);
    }
    put(spot, { left: box.left, top: box.top, width: box.right - box.left, height: box.bottom - box.top });
    put(tip, desktop.matches ? beside(box, width, height) : { left: (innerWidth - width) / 2, top: floor - height });
  }

  function render() {
    const id = state.steps[state.at];
    fold();
    unfold(STEPS[id]);
    tour.querySelector("#tour-title").textContent = STEPS[id].title;
    tour.querySelector("#tour-text").textContent = STEPS[id].text();
    tour.querySelector("[data-tour-count]").textContent = `${state.at + 1} / ${state.steps.length}`;
    back.setAttribute("aria-disabled", state.at === 0);
    forward.textContent = state.at === state.steps.length - 1 ? "完成" : "下一步";
    if (!tour.open) {
      tour.showModal();
      forward.focus();
    }
    place();
  }

  function go(at) {
    if (at < 0 || at >= state.steps.length) return;
    state.at = at;
    remember();
    const id = state.steps[at];
    if (isHere(id) || !session) render();
    else location.assign(STEPS[id].page);
  }

  // 沒有論文的日子，和論文有關的步驟不列入，步數照實計算。
  function plan() {
    const steps = Object.keys(STEPS).filter((id) => {
      if (!STEPS[id].needed) return true;
      return isHere(id) && document.querySelector(".cards > .paper") !== null;
    });
    state = { ...state, steps, at: 0 };
    remember();
    render();
  }

  function start() {
    state = { from: location.pathname + location.search + location.hash };
    if (location.pathname === "/" || !session) return plan();
    remember();
    location.assign("/");
  }

  function end() {
    const from = state?.from;
    state = null;
    remember();
    fold();
    if (tour.open) tour.close();
    // 換過頁的話，回到開始教學前的那一頁。
    if (from && session && from.split("#")[0] !== location.pathname + location.search) location.assign(from);
    else if (shown(origin)) origin.focus();
  }

  function resume() {
    if (tour.open) tour.close();
    try {
      state = JSON.parse(session?.getItem("tour") || "null");
    } catch {
      state = null;
    }
    if (!state) return false;
    if (!state.steps) {
      if (location.pathname === "/") plan();
      else end();
      return true;
    }
    if (!STEPS[state.steps[state.at]]) {
      end();
      return true;
    }
    // 用瀏覽器的上一頁離開時，跟著目前這一頁的步驟走。
    if (!isHere(state.steps[state.at])) {
      const at = state.steps.findLastIndex((id) => STEPS[id].page && isHere(id));
      if (at < 0) {
        state = null;
        remember();
        return true;
      }
      state.at = at;
      remember();
    }
    render();
    return true;
  }

  function answer(begin) {
    if (ask.querySelector("[data-tour-never]").checked) local?.setItem("tour-never", "1");
    ask.close();
    if (begin) start();
  }

  ask.querySelector("[data-tour-start]").addEventListener("click", () => answer(true));
  ask.querySelector("[data-tour-skip]").addEventListener("click", () => answer(false));
  ask.addEventListener("cancel", (event) => {
    event.preventDefault();
    answer(false);
  });
  tour.querySelector("[data-tour-end]").addEventListener("click", end);
  tour.addEventListener("cancel", (event) => {
    event.preventDefault();
    end();
  });
  back.addEventListener("click", () => go(state.at - 1));
  forward.addEventListener("click", () => (state.at === state.steps.length - 1 ? end() : go(state.at + 1)));
  for (const dialog of [ask, tour]) {
    // 按鍵只給教學用，不讓頁面的快速鍵（例如標記論文）收到。
    dialog.addEventListener("keydown", (event) => {
      event.stopPropagation();
      if (dialog !== tour || event.ctrlKey || event.altKey || event.metaKey) return;
      if (event.key === "ArrowRight") go(state.at + 1);
      if (event.key === "ArrowLeft") go(state.at - 1);
    });
  }
  for (const button of document.querySelectorAll("[data-tour]")) {
    button.hidden = false;
    button.addEventListener("click", () => {
      const more = button.closest(".menu");
      origin = more ? more.querySelector("summary") : button;
      if (more) more.open = false;
      start();
    });
  }
  let waiting = 0;
  addEventListener("resize", () => {
    cancelAnimationFrame(waiting);
    // 等版面切換完再重新對準。
    waiting = requestAnimationFrame(() => requestAnimationFrame(() => tour.open && render()));
  });
  addEventListener("pageshow", (event) => event.persisted && resume());

  ask.querySelector("label").hidden = !local;
  if (!resume() && session && !session.getItem("tour-asked") && !local?.getItem("tour-never")) {
    session.setItem("tour-asked", "1");
    ask.showModal();
  }
})();
