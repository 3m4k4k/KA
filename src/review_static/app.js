(function () {
  "use strict";

  // ---------------------------------------------------------------------
  // State
  // ---------------------------------------------------------------------

  const prefs = loadPrefs();

  const state = {
    items: [],
    threshold: null,
    force: false,
    currentId: null,
    sessionTotal: null, // queue size the first time this page loaded
    collapsed: new Set(), // document_ids whose group is folded in the rail
    filter: "",
    zoom: prefs.zoom || 100, // % of the image panel's width; 100 = fit
    whyOpen: prefs.whyOpen !== false,
    dirty: false,
    saving: false,
    form: null, // live references to the current question's inputs
  };

  const ZOOM_STEPS = [100, 125, 150, 200, 250, 300, 400];

  const el = {
    ctx: document.getElementById("ctx"),
    progress: document.getElementById("progress"),
    progressFill: document.getElementById("progressFill"),
    railList: document.getElementById("railList"),
    railFilter: document.getElementById("railFilter"),
    railToggle: document.getElementById("railToggle"),
    imagePanel: document.getElementById("imagePanel"),
    imageScroll: document.getElementById("imageScroll"),
    pagesLabel: document.getElementById("pagesLabel"),
    zoomVal: document.getElementById("zoomVal"),
    zoomIn: document.getElementById("zoomIn"),
    zoomOut: document.getElementById("zoomOut"),
    zoomFit: document.getElementById("zoomFit"),
    gutter: document.getElementById("gutter"),
    workScroll: document.getElementById("workScroll"),
    footerStatus: document.getElementById("footerStatus"),
    skipBtn: document.getElementById("skipBtn"),
    saveBtn: document.getElementById("saveBtn"),
    emptyState: document.getElementById("emptyState"),
    layout: document.getElementById("layout"),
  };

  // Layout preferences are a per-browser convenience only; nothing the
  // pipeline depends on lives here.
  function loadPrefs() {
    try {
      return JSON.parse(localStorage.getItem("ka-review-prefs") || "{}");
    } catch (_) {
      return {};
    }
  }
  function savePrefs(patch) {
    Object.assign(prefs, patch);
    try {
      localStorage.setItem("ka-review-prefs", JSON.stringify(prefs));
    } catch (_) {
      /* storage unavailable -- fine */
    }
  }

  // ---------------------------------------------------------------------
  // Small helpers
  // ---------------------------------------------------------------------

  function h(tag, attrs, ...children) {
    const node = document.createElement(tag);
    if (attrs) {
      for (const [k, v] of Object.entries(attrs)) {
        if (v === null || v === undefined || v === false) continue;
        if (k === "class") node.className = v;
        else if (k === "text") node.textContent = v;
        else if (k.startsWith("on")) node.addEventListener(k.slice(2), v);
        else node.setAttribute(k, v === true ? "" : v);
      }
    }
    for (const c of children) {
      if (c === null || c === undefined || c === false) continue;
      node.append(c instanceof Node ? c : document.createTextNode(String(c)));
    }
    return node;
  }

  const norm = (s) => (s || "").trim().toLowerCase();

  function answerParts(s) {
    return norm(s)
      .split(/[\s,;/&]+/)
      .filter(Boolean);
  }

  function autoGrow(ta) {
    ta.style.height = "auto";
    ta.style.height = ta.scrollHeight + 2 + "px";
  }

  function currentItem() {
    return state.items.find((it) => it.question_id === state.currentId) || null;
  }

  function currentIndex() {
    return state.items.findIndex((it) => it.question_id === state.currentId);
  }

  function pendingCount() {
    return state.items.filter((it) => !it.verified_at).length;
  }

  function fileLabel(it) {
    return (it.original_filename || it.document_id).replace(/\.pdf$/i, "");
  }

  function prettyGroup(s) {
    return (s || "").toLowerCase();
  }

  function shortQid(m) {
    return `${m.document_id.replace("DOC-", "")}·${m.section_type}-${m.question_number}`;
  }

  // ---------------------------------------------------------------------
  // Data
  // ---------------------------------------------------------------------

  async function loadQueue(preferId) {
    const res = await fetch("/api/queue");
    const data = await res.json();
    state.items = data.items;
    state.threshold = data.threshold;
    state.force = data.force;
    if (state.sessionTotal === null) state.sessionTotal = data.items.length;

    if (preferId && state.items.some((it) => it.question_id === preferId)) {
      state.currentId = preferId;
    } else if (state.items.length > 0) {
      const firstUnverified = state.items.find((it) => !it.verified_at);
      state.currentId = firstUnverified ? firstUnverified.question_id : state.items[0].question_id;
    } else {
      state.currentId = null;
    }
    state.dirty = false;
    renderAll();
  }

  // Next unverified item after `afterId`, wrapping once.
  function nextUnverifiedId(afterId) {
    const idx = state.items.findIndex((it) => it.question_id === afterId);
    const ordered = state.items.slice(idx + 1).concat(state.items.slice(0, idx + 1));
    const next = ordered.find((it) => !it.verified_at && it.question_id !== afterId);
    return next ? next.question_id : null;
  }

  function confirmLeave() {
    return !state.dirty || window.confirm("Discard your unsaved changes to this question?");
  }

  function goTo(id) {
    if (!id || id === state.currentId) return;
    if (!confirmLeave()) return;
    state.currentId = id;
    state.dirty = false;
    renderAll();
  }

  function step(delta) {
    const idx = currentIndex();
    const target = state.items[idx + delta];
    if (target) goTo(target.question_id);
  }

  function skip() {
    const item = currentItem();
    if (!item) return;
    const next = nextUnverifiedId(item.question_id);
    if (next) goTo(next);
  }

  // ---------------------------------------------------------------------
  // Rendering
  // ---------------------------------------------------------------------

  function renderAll() {
    const item = currentItem();
    if (!item) {
      el.layout.classList.add("hidden");
      el.emptyState.classList.remove("hidden");
      el.ctx.textContent = "";
      el.progress.textContent = "";
      el.progressFill.style.width = "100%";
      return;
    }
    el.layout.classList.remove("hidden");
    el.emptyState.classList.add("hidden");

    renderHeader(item);
    renderRail();
    renderImages(item);
    renderWork(item);
    renderFooter();
  }

  function renderHeader(item) {
    const total = state.items.length;
    const denom = state.force ? total : Math.max(state.sessionTotal, total);
    const pending = pendingCount();
    const done = denom - pending;
    el.progress.textContent = `${done} / ${denom} done · thr ${state.threshold}`;
    el.progressFill.style.width = denom ? `${(100 * done) / denom}%` : "0";

    el.ctx.innerHTML = "";
    el.ctx.append(fileLabel(item), h("span", { class: "doc-id", text: item.document_id }));
    el.ctx.title = `${item.original_filename} (${item.document_id})`;
  }

  // -- rail --------------------------------------------------------------

  function matchesFilter(it, q) {
    if (!q) return true;
    const hay = [
      it.question_number,
      "#" + it.question_number,
      it.group_label,
      it.section_type,
      it.review_category_label,
      it.question_text,
      it.verified_question_text,
      it.question_id,
    ]
      .filter(Boolean)
      .join(" ")
      .toLowerCase();
    return q
      .toLowerCase()
      .split(/\s+/)
      .filter(Boolean)
      .every((w) => hay.includes(w));
  }

  // The server already sorts by file, then by most serious category, so
  // the rail just inserts a header whenever either one changes.
  function renderRail() {
    const current = currentItem();
    el.railList.innerHTML = "";
    const q = state.filter.trim();
    const visible = state.items.filter((it) => matchesFilter(it, q));
    if (!visible.length) {
      el.railList.append(h("div", { class: "rail-empty", text: "No questions match this filter." }));
      return;
    }

    let activeBtn = null;
    let i = 0;
    while (i < visible.length) {
      const docId = visible[i].document_id;
      let j = i;
      while (j < visible.length && visible[j].document_id === docId) j++;
      const fileItems = visible.slice(i, j);
      i = j;

      const pending = state.items.filter((it) => it.document_id === docId && !it.verified_at).length;
      const isCurrentFile = current && docId === current.document_id;
      const folded = !q && state.collapsed.has(docId) && !isCurrentFile;

      const fileHead = h(
        "button",
        {
          class: "rail-file" + (isCurrentFile ? " current" : ""),
          title: fileItems[0].original_filename || docId,
          onclick: () => {
            if (state.collapsed.has(docId)) {
              state.collapsed.delete(docId);
            } else {
              state.collapsed.add(docId);
              // The open question's file is always shown, so folding it
              // moves you to the next pending question in an unfolded file.
              if (isCurrentFile) {
                const next = state.items.find(
                  (it) => it.document_id !== docId && !it.verified_at && !state.collapsed.has(it.document_id)
                );
                if (next) {
                  goTo(next.question_id);
                  return;
                }
              }
            }
            renderRail();
          },
        },
        h("span", { class: "caret", text: folded ? "▸" : "▾" }),
        h("span", { class: "file-name", text: fileLabel(fileItems[0]) }),
        h("span", { class: "count", text: pending })
      );
      el.railList.append(fileHead);
      if (folded) continue;

      let lastCat = null;
      for (const it of fileItems) {
        if (it.review_category !== lastCat) {
          lastCat = it.review_category;
          const n = fileItems.filter((x) => x.review_category === lastCat).length;
          el.railList.append(
            h("div", { class: "rail-cat cat-" + lastCat, text: `${it.review_category_label} (${n})` })
          );
        }

        const isActive = current && it.question_id === current.question_id;
        const extra = it.review_categories.length - 1;
        const btn = h(
          "button",
          {
            class: "rail-item" + (isActive ? " active" : "") + (it.verified_at ? " done" : ""),
            title: it.review_categories.map((c) => c.label).join(" · "),
            onclick: () => goTo(it.question_id),
          },
          h("span", { class: "num", text: "#" + it.question_number }),
          h("span", { class: "grp", text: it.group_label ? prettyGroup(it.group_label) : it.section_type }),
          extra > 0 ? h("span", { class: "multi", text: "+" + extra }) : null
        );
        if (isActive) activeBtn = btn;
        el.railList.append(btn);
      }
    }
    if (activeBtn) activeBtn.scrollIntoView({ block: "nearest" });
  }

  // -- page images -------------------------------------------------------

  function pageImage(url, pg) {
    const img = h("img", { src: url, alt: `Scanned page ${pg}` });
    img.addEventListener("error", () => img.replaceWith(makeMissingImageNote(pg)));
    img.addEventListener("click", (e) => toggleZoomAt(e, img));
    return img;
  }

  function evidenceText(ev) {
    const kind = { key_table: "key table", side_mark: "mark beside question", answer_line: "answer line", marked_option: "marked option" }[ev.kind] || ev.kind;
    return `${kind}: ${ev.value}`;
  }

  // Question page(s) first, then any answer-key page that isn't already
  // one of them (most keys are a table at the end of a chapter).
  function renderImages(item) {
    el.imageScroll.innerHTML = "";
    el.imageScroll.scrollTop = 0;
    el.imageScroll.scrollLeft = 0;

    const answerPages = item.answer_pages || [];
    const answerUrls = item.answer_image_urls || [];
    const evidence = item.answer_evidence || [];
    const keyPages = answerPages.filter((pg) => !item.pages.includes(pg));
    const keyOnOwnPage = answerPages.some((pg) => item.pages.includes(pg));

    el.pagesLabel.innerHTML = "";
    el.pagesLabel.append(
      item.pages.length ? (item.pages.length > 1 ? "pages " : "page ") + item.pages.join(", ") : "no pages"
    );
    if (keyPages.length) {
      el.pagesLabel.append(
        " \u00b7 ",
        h("button", {
          type: "button",
          class: "text-btn key-jump",
          title: "Scroll to the answer-key page",
          text: `answer key p${keyPages.join(", p")} \u2193`,
          onclick: () => {
            const target = el.imageScroll.querySelector(".key-section");
            if (target) el.imageScroll.scrollTo({ top: target.offsetTop - 8, behavior: "smooth" });
          },
        })
      );
    }

    if (!item.image_urls.length) {
      el.imageScroll.append(
        h("div", {
          class: "no-image",
          text: "No page image available for this question. It extracted cleanly from a text layer, so there's no scan to compare against.",
        })
      );
    }
    const multi = item.pages.length > 1 || keyPages.length > 0;
    item.pages.forEach((pg, i) => {
      const hasKey = keyOnOwnPage && answerPages.includes(pg);
      if (multi || hasKey) {
        el.imageScroll.append(
          h("div", { class: "page-label" }, `question \u00b7 page ${pg}`, hasKey ? h("span", { class: "key-note", text: " \u00b7 answer key is on this page" }) : null)
        );
      }
      if (item.image_urls[i]) el.imageScroll.append(pageImage(item.image_urls[i], pg));
    });

    for (const pg of keyPages) {
      const url = answerUrls[answerPages.indexOf(pg)];
      const evs = evidence.filter((ev) => ev.page === pg);
      const title = evs.map((ev) => ev.block_title).find(Boolean);
      el.imageScroll.append(
        h(
          "div",
          { class: "key-section" },
          h("span", { class: "key-tag", text: "Answer key" }),
          h("span", { class: "key-page", text: `page ${pg}` }),
          title ? h("span", { class: "key-title", text: title }) : null,
          evs.length ? h("span", { class: "key-value", text: evs.map(evidenceText).join(" \u00b7 ") }) : null
        )
      );
      el.imageScroll.append(pageImage(url, pg));
    }
    applyZoom();
  }

  function makeMissingImageNote(pg) {
    return h("div", {
      class: "no-image",
      text: `Page ${pg}'s image couldn't be loaded (original PDF not found or failed to render; see the review_server terminal).`,
    });
  }

  function applyZoom() {
    for (const img of el.imageScroll.querySelectorAll("img")) {
      img.style.width = state.zoom + "%";
      img.style.maxWidth = state.zoom === 100 ? "100%" : "none";
    }
    el.imageScroll.classList.toggle("zoomed", state.zoom > 100);
    el.zoomVal.textContent = state.zoom === 100 ? "fit" : state.zoom + "%";
    el.zoomOut.disabled = state.zoom <= ZOOM_STEPS[0];
    el.zoomIn.disabled = state.zoom >= ZOOM_STEPS[ZOOM_STEPS.length - 1];
  }

  function setZoom(z) {
    state.zoom = z;
    savePrefs({ zoom: z });
    applyZoom();
  }

  function zoomBy(dir) {
    const idx = ZOOM_STEPS.findIndex((z) => z >= state.zoom);
    const next = ZOOM_STEPS[Math.min(Math.max((idx === -1 ? 0 : idx) + dir, 0), ZOOM_STEPS.length - 1)];
    setZoom(next);
  }

  // Click a page: zoom to 200% centred on the click, or back to fit.
  function toggleZoomAt(e, img) {
    const rect = img.getBoundingClientRect();
    const fx = (e.clientX - rect.left) / rect.width;
    const fy = (e.clientY - rect.top) / rect.height;
    setZoom(state.zoom > 100 ? 100 : 200);
    if (state.zoom > 100) {
      const sc = el.imageScroll;
      sc.scrollLeft = img.offsetLeft + fx * img.offsetWidth - sc.clientWidth / 2;
      sc.scrollTop = img.offsetTop + fy * img.offsetHeight - sc.clientHeight / 2;
    }
  }

  // -- work panel ----------------------------------------------------------

  function card(title, opts, ...body) {
    const head = h("div", { class: "card-head" }, ...(Array.isArray(title) ? title : [title]));
    return h("div", { class: "card" + (opts && opts.class ? " " + opts.class : "") }, head, h("div", { class: "card-body" }, ...body));
  }

  function collapsibleCard(headChildren, open, onToggle, ...body) {
    const d = h(
      "details",
      { class: "card", open: open },
      h("summary", { class: "card-head" }, h("span", { class: "caret", text: "▸" }), ...headChildren),
      h("div", { class: "card-body" }, ...body)
    );
    if (onToggle) d.addEventListener("toggle", () => onToggle(d.open));
    return d;
  }

  function tag(text, clean) {
    return h("span", { class: "tag" + (clean ? " clean" : ""), text });
  }

  function renderWork(item) {
    const w = el.workScroll;
    w.innerHTML = "";
    w.scrollTop = 0;

    // -- top line: where am I + prev/next ------------------------------
    const idx = currentIndex();
    const meta = [
      item.section_type,
      item.group_label ? prettyGroup(item.group_label) : null,
      "q" + item.question_number,
      item.subject ? item.subject + (item.topic ? " / " + item.topic : "") : null,
    ]
      .filter(Boolean)
      .join(" · ");
    w.append(
      h(
        "div",
        { class: "work-top" },
        h("div", { class: "meta-line", text: meta, title: item.question_id }),
        h(
          "div",
          { class: "nav-btns" },
          h("button", { class: "icon-btn", title: "Previous (Alt+↑ or k)", disabled: idx <= 0, onclick: () => step(-1), text: "‹" }),
          h("span", { class: "pos", text: `${idx + 1} / ${state.items.length}` }),
          h("button", {
            class: "icon-btn",
            title: "Next (Alt+↓ or j)",
            disabled: idx >= state.items.length - 1,
            onclick: () => step(1),
            text: "›",
          })
        )
      )
    );

    // -- why it's here --------------------------------------------------
    w.append(renderWhy(item));

    if (item.duplicate_count > 0) {
      w.append(
        h(
          "div",
          { class: "duplicate-banner" },
          `Possible duplicate — appears ${item.duplicate_count}× in total (also: ${item.duplicate_group.map(shortQid).join(", ")}). `,
          "Use “Duplicate of” below to link it."
        )
      );
    }

    const form = { item };
    state.form = form;

    // -- question text --------------------------------------------------
    const qText = h("textarea", { class: "q-textarea", rows: 1, spellcheck: "false", "aria-label": "Question text" });
    qText.value = item.verified_question_text || item.question_text || "";
    const qEdited = h("span", { class: "edited-marker", text: "edited" });
    const qRevert = h("button", {
      type: "button",
      class: "link-btn",
      text: "revert to parsed",
      onclick: () => {
        qText.value = item.question_text || "";
        autoGrow(qText);
        onChange();
      },
    });
    form.qText = qText;
    form.qEdited = qEdited;
    form.qRevert = qRevert;
    qText.addEventListener("input", () => {
      autoGrow(qText);
      onChange();
    });
    w.append(
      card(
        [h("span", { class: "head-title", text: "Question" }), qEdited, h("span", { class: "grow" }), qRevert, h("span", { class: "hint", text: "click to edit" })],
        null,
        qText
      )
    );

    // -- options ---------------------------------------------------------
    w.append(renderOptions(item, form));

    // -- matching pairs (read-only, as before) ---------------------------
    if (item.matching_pairs.length) {
      const pairs = item.verified_matching_pairs || item.matching_pairs;
      w.append(
        card(
          "Matching pairs",
          null,
          h(
            "ul",
            { class: "pairs-list" },
            ...pairs.map((mp) =>
              h("li", { text: `${mp.left_label}) ${mp.left_text}  ↔  ${mp.right_label}) ${mp.right_text}` })
            )
          )
        )
      );
    }

    // -- answer + note ---------------------------------------------------
    const answerInput = h("input", { type: "text", class: "text-input answer", id: "verifiedAnswer", autocomplete: "off" });
    answerInput.value = item.verified_answer || item.source_answer || "";
    answerInput.addEventListener("input", () => {
      syncPicks();
      onChange();
    });
    const noteInput = h("textarea", {
      class: "text-area",
      id: "verificationNote",
      placeholder: "Note (optional) — why you changed it, or why you're escalating it as-is.",
    });
    noteInput.value = item.verification_note || "";
    noteInput.addEventListener("input", onChange);
    form.answerInput = answerInput;
    form.noteInput = noteInput;

    const refBox = (label, value, cls) =>
      h(
        "div",
        null,
        h("span", { class: "mini-label", text: label }),
        h("div", { class: "ref-value " + (value ? cls : "empty"), text: value || "—" })
      );

    w.append(
      card(
        "Answer",
        null,
        h(
          "div",
          { class: "answer-grid" },
          refBox("Source key", item.source_answer, "key"),
          refBox("Checker picks", item.check_suggested_answer || (item.check_agrees ? item.check_given_answer : null), "checker"),
          h("div", null, h("label", { class: "mini-label", for: "verifiedAnswer", text: "Verified answer" }), answerInput)
        ),
        renderIdentical(item, form),
        noteInput
      )
    );

    // -- duplicate-of -------------------------------------------------------
    w.append(renderDuplicate(item, form));

    syncPicks();
    refreshEditedMarkers();
    // Autogrow needs the textarea to be laid out first.
    requestAnimationFrame(() => autoGrow(qText));
  }

  // Long model explanations collapse to two lines; click to expand.
  function clampText(text) {
    const p = h("p", { class: "explain clamp", text, title: "Click to expand / collapse" });
    p.addEventListener("click", () => p.classList.toggle("clamp"));
    return p;
  }

  function renderWhy(item) {
    const chips = item.review_categories.map((c) => h("span", { class: "cat-chip cat-" + c.key, text: c.label }));

    const tags = h("div", { class: "tags" });
    const checkConcerns = item.check_concerns || [];
    if (!item.anomalies.length && !item.ai_concerns.length && item.check_agrees !== false && !checkConcerns.length) {
      tags.append(tag("no flags", true));
    }
    for (const a of item.anomalies) tags.append(tag("anomaly: " + a));
    for (const c of item.ai_concerns) tags.append(tag("ai: " + c));
    for (const c of checkConcerns) tags.append(tag("check: " + c));

    const body = [tags];

    if (item.check_model_used) {
      body.push(
        h(
          "div",
          { class: "checker-line" },
          ...(item.check_given_answer
            ? [
                "Checker ",
                item.check_agrees
                  ? h("b", { class: "ok", text: "agrees" })
                  : h("b", { class: "bad", text: "disagrees" }),
                ` with key ${item.check_given_answer}`,
                item.check_suggested_answer ? ` · picks ${item.check_suggested_answer}` : "",
              ]
            : [
                // the source had no key: the checker was asked to propose one
                "No key in source \u00b7 checker ",
                h("b", { class: "propose", text: item.check_suggested_answer ? `proposes ${item.check_suggested_answer}` : "found no correct option" }),
              ]),
          "  ",
          h("span", { class: "model", text: item.check_status ? "jury: " + item.check_status.replace(/_/g, " ") : item.check_model_used })
        )
      );
      if (item.check_votes) {
        // one chip per juror; red when it differs from the answer being checked
        const ref = item.check_given_answer;
        const votes = h("div", { class: "tags" });
        for (const [juror, pick] of Object.entries(item.check_votes)) {
          votes.append(tag(`${juror}: ${pick || "none correct"}`, ref ? pick === ref : false));
        }
        body.push(votes);
      }
      if (item.check_explanation) body.push(clampText(item.check_explanation));
    }
    if (item.ai_notes) body.push(clampText("AI parser: " + item.ai_notes));
    if (item.ai_confidence !== null && item.ai_confidence !== undefined) {
      body.push(h("div", { class: "conf", text: `ai_confidence ${item.ai_confidence.toFixed(2)}` }));
    }

    return collapsibleCard(
      [h("span", { class: "head-title", text: "Why it's here" }), h("span", { class: "chips", style: "margin:0" }, ...chips)],
      state.whyOpen,
      (open) => {
        state.whyOpen = open;
        savePrefs({ whyOpen: open });
      },
      ...body
    );
  }

  function renderOptions(item, form) {
    const startOptions = item.verified_options || item.options;
    const whyByLabel = item.check_why_others_wrong || {};
    const rows = []; // { row, labelInput, textInput }
    form.optionRows = rows;

    const list = h("div", { class: "opt-list" });
    const empty = h("div", { class: "opt-empty", text: "No options parsed for this question." });

    function updateEmpty() {
      empty.classList.toggle("hidden", rows.length > 0);
    }

    function addRow(label, text, focus, fromParsed) {
      const labelInput = h("input", { type: "text", class: "opt-label-input", maxlength: "3", "aria-label": "Option label" });
      labelInput.value = label;
      const textInput = h("textarea", { class: "opt-text-input", rows: 1, "aria-label": "Option text" });
      textInput.value = text;
      // Enter would add a newline; option text is single-line, so treat
      // it as "done editing" instead.
      textInput.addEventListener("keydown", (e) => {
        if (e.key === "Enter" && !e.metaKey && !e.ctrlKey) e.preventDefault();
      });

      const badges = h("div", { class: "badges" });
      const entry = { labelInput, textInput, badges };

      const pick = h("button", {
        type: "button",
        class: "pick",
        title: "Use this as the verified answer (shift-click to add to a multi-answer)",
        onclick: (e) => {
          const lbl = labelInput.value.trim();
          if (!lbl) return;
          if (e.shiftKey) {
            const parts = answerParts(form.answerInput.value);
            const i = parts.indexOf(norm(lbl));
            if (i === -1) parts.push(lbl);
            else parts.splice(i, 1);
            form.answerInput.value = parts.join(",");
          } else {
            form.answerInput.value = lbl;
          }
          syncPicks();
          onChange();
        },
      });

      const remove = h("button", {
        type: "button",
        class: "opt-remove",
        title: "Remove this option",
        text: "✕",
        onclick: () => {
          entry.row.remove();
          rows.splice(rows.indexOf(entry), 1);
          updateEmpty();
          syncPicks();
          onChange();
        },
      });

      entry.row = h("div", { class: "opt-row" }, pick, labelInput, textInput, badges, remove);
      list.append(entry.row);

      // The checker's per-option note only belongs to the parsed option it
      // was written about, never to a row the reviewer added.
      const why = fromParsed && label ? whyByLabel[label] : null;
      if (why) {
        entry.why = h("div", { class: "opt-why", text: why });
        entry.row.append(entry.why);
      }

      labelInput.addEventListener("input", () => {
        syncPicks();
        onChange();
      });
      textInput.addEventListener("input", () => {
        autoGrow(textInput);
        onChange();
      });
      rows.push(entry);
      requestAnimationFrame(() => autoGrow(textInput));
      updateEmpty();
      if (focus) labelInput.focus();
    }

    for (const opt of startOptions) addRow(opt.label, opt.text, false, true);

    const nextLabel = () => {
      const used = new Set(rows.map((r) => norm(r.labelInput.value)));
      for (const c of "abcdefghij") if (!used.has(c)) return c;
      return "";
    };

    const addBtn = h("button", {
      type: "button",
      class: "opt-add",
      text: "+ Add option",
      onclick: () => {
        addRow(nextLabel(), "", true);
        syncPicks();
        onChange();
      },
    });

    const optEdited = h("span", { class: "edited-marker", text: "edited" });
    const optRevert = h("button", {
      type: "button",
      class: "link-btn",
      text: "revert to parsed",
      onclick: () => {
        list.innerHTML = "";
        rows.length = 0;
        for (const opt of item.options) addRow(opt.label, opt.text, false, true);
        updateEmpty();
        syncPicks();
        onChange();
      },
    });
    form.optEdited = optEdited;
    form.optRevert = optRevert;

    updateEmpty();
    return card(
      [
        h("span", { class: "head-title", text: "Options" }),
        optEdited,
        h("span", { class: "grow" }),
        optRevert,
        h("span", { class: "hint", text: "● = verified answer" }),
      ],
      null,
      list,
      empty,
      addBtn
    );
  }

  function renderDuplicate(item, form) {
    const dupInput = h("input", {
      type: "text",
      class: "text-input",
      id: "duplicateOf",
      list: "qidList",
      autocomplete: "off",
      placeholder: "question_id, e.g. DOC-56eb58bdf252-mcq-12",
    });
    dupInput.value = item.duplicate_of_question_id || "";
    dupInput.addEventListener("input", () => {
      onChange();
      summary.textContent = dupInput.value.trim() ? "→ " + dupInput.value.trim() : "";
    });
    form.dupInput = dupInput;

    const datalist = h(
      "datalist",
      { id: "qidList" },
      ...state.items.filter((it) => it.question_id !== item.question_id).map((it) => h("option", { value: it.question_id }))
    );

    const suggestions = item.duplicate_group.length
      ? h(
          "div",
          { class: "dup-suggest" },
          h("span", { class: "field-hint", style: "margin:0 4px 0 0", text: "Detected copies:" }),
          ...item.duplicate_group.map((m) =>
            h("button", {
              type: "button",
              title: m.question_id,
              text: shortQid(m),
              onclick: () => {
                dupInput.value = m.question_id;
                dupInput.dispatchEvent(new Event("input"));
              },
            })
          )
        )
      : null;

    const summary = h("span", { class: "summary-text grow", text: item.duplicate_of_question_id ? "→ " + item.duplicate_of_question_id : "" });

    return collapsibleCard(
      [h("span", { class: "head-title", text: "Duplicate of" }), summary],
      Boolean(item.duplicate_of_question_id) || item.duplicate_count > 0,
      null,
      dupInput,
      datalist,
      suggestions,
      h("div", { class: "field-hint", text: "Only if this question is a copy of another one. Leave empty otherwise; clearing it removes the link." })
    );
  }

  // Exact copies of this question elsewhere (same stem + options) that have
  // an answer -- e.g. a chapter the PDF reprints later without its key.
  // A hint with a one-click "use", never applied automatically.
  function renderIdentical(item, form) {
    const list = item.identical_answered || [];
    if (!list.length) return null;
    return h(
      "div",
      { class: "identical" },
      ...list.map((m) => {
        const where = [
          m.document_id !== item.document_id ? fileLabel(m) : null,
          m.chapter_title ? prettyGroup(m.chapter_title) : null,
          "q" + m.question_number,
        ]
          .filter(Boolean)
          .join(" \u00b7 ");
        return h(
          "div",
          { class: "identical-row", title: m.question_id },
          h("span", { class: "identical-text" }, "Same question as ", h("b", { text: where }), ` \u2014 ${m.answer_from}: `, h("code", { text: m.answer })),
          h("button", {
            type: "button",
            class: "link-btn",
            text: `use ${m.answer}`,
            onclick: () => {
              form.answerInput.value = m.answer;
              if (!form.noteInput.value.trim()) form.noteInput.value = `answer from identical question ${m.question_id}`;
              syncPicks();
              onChange();
            },
          })
        );
      })
    );
  }

  // Highlight the option row(s) whose label matches the verified answer,
  // and badge the source key / checker pick.
  function syncPicks() {
    const f = state.form;
    if (!f || !f.optionRows) return;
    const parts = new Set(answerParts(f.answerInput ? f.answerInput.value : ""));
    const key = new Set(answerParts(f.item.source_answer));
    const chk = new Set(answerParts(f.item.check_suggested_answer));
    for (const r of f.optionRows) {
      const lbl = norm(r.labelInput.value);
      r.row.classList.toggle("selected", Boolean(lbl) && parts.has(lbl));
      r.badges.innerHTML = "";
      if (lbl && key.has(lbl)) r.badges.append(h("span", { class: "badge key", text: "key" }));
      if (lbl && chk.has(lbl)) r.badges.append(h("span", { class: "badge checker", text: "checker" }));
    }
  }

  // ---------------------------------------------------------------------
  // Form state -> payload
  // ---------------------------------------------------------------------

  function currentOptions() {
    return state.form.optionRows
      .map((r) => ({ label: r.labelInput.value.trim(), text: r.textInput.value.trim() }))
      .filter((o) => o.label !== "" || o.text !== "");
  }

  function sameOptions(a, b) {
    return a.length === b.length && a.every((o, i) => o.label === b[i].label && o.text === b[i].text);
  }

  // Overrides are always judged against the ORIGINAL parsed values:
  // anything that differs is sent as the override, and putting it back
  // to the original clears the override (sends ""/null).
  function textOverride() {
    const f = state.form;
    const trimmed = f.qText.value.trim();
    return trimmed !== (f.item.question_text || "").trim() ? trimmed : "";
  }

  function optionsOverride() {
    const f = state.form;
    const cur = currentOptions();
    const orig = f.item.options.map((o) => ({ label: o.label.trim(), text: o.text.trim() }));
    return sameOptions(cur, orig) ? null : cur;
  }

  function refreshEditedMarkers() {
    const f = state.form;
    if (!f) return;
    const textChanged = textOverride() !== "";
    f.qEdited.classList.toggle("hidden", !textChanged);
    f.qRevert.classList.toggle("hidden", !textChanged);
    const optsChanged = optionsOverride() !== null;
    f.optEdited.classList.toggle("hidden", !optsChanged);
    f.optRevert.classList.toggle("hidden", !optsChanged);
  }

  function onChange() {
    state.dirty = true;
    refreshEditedMarkers();
    renderFooter();
  }

  function renderFooter() {
    const item = currentItem();
    el.footerStatus.innerHTML = "";
    if (!item) return;
    const lines = [];
    if (state.dirty) lines.push(h("span", { class: "dirty", text: "● unsaved changes" }));
    if (item.verified_at) lines.push(h("span", { class: "ok", text: "✓ verified " + item.verified_at.replace("T", " ").slice(0, 16) }));
    if (item.structural_reviewed_at)
      lines.push(h("span", { class: "ok", text: "✓ structure reviewed " + item.structural_reviewed_at.replace("T", " ").slice(0, 16) }));
    const status = h("div", null);
    lines.forEach((l, i) => {
      if (i) status.append("  ·  ");
      status.append(l);
    });
    el.footerStatus.append(
      status,
      h(
        "div",
        { class: "keys" },
        h("kbd", { text: "⌘/Ctrl ↵" }),
        " save   ",
        h("kbd", { text: "Alt ↑↓" }),
        " prev/next   ",
        h("kbd", { text: "a–e" }),
        " pick"
      )
    );
    el.saveBtn.disabled = state.saving;
    el.saveBtn.textContent = state.saving ? "Saving…" : "Save & next";
  }

  async function save() {
    const f = state.form;
    if (!f || state.saving) return;
    const item = f.item;
    state.saving = true;
    renderFooter();
    try {
      const res = await fetch("/api/verify", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          question_id: item.question_id,
          document_id: item.document_id,
          verified_answer: f.answerInput.value.trim(),
          verification_note: f.noteInput.value.trim(),
          duplicate_of_question_id: f.dupInput.value.trim(),
          verified_question_text: textOverride(),
          verified_options: optionsOverride(),
          // No editor for pairs in this UI: send back whatever is stored
          // so saving never clears an existing pairs override.
          verified_matching_pairs: item.verified_matching_pairs,
        }),
      });
      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        alert("Couldn't save: " + (err.error || res.statusText));
        return;
      }
      const nextId = nextUnverifiedId(item.question_id);
      state.dirty = false;
      await loadQueue(nextId);
    } finally {
      state.saving = false;
      renderFooter();
    }
  }

  // ---------------------------------------------------------------------
  // Wiring: buttons, keyboard, resizable split, rail toggle
  // ---------------------------------------------------------------------

  el.saveBtn.addEventListener("click", save);
  el.skipBtn.addEventListener("click", skip);
  el.zoomIn.addEventListener("click", () => zoomBy(1));
  el.zoomOut.addEventListener("click", () => zoomBy(-1));
  el.zoomFit.addEventListener("click", () => setZoom(100));

  el.railFilter.addEventListener("input", () => {
    state.filter = el.railFilter.value;
    renderRail();
  });

  function setRailCollapsed(c) {
    document.body.classList.toggle("rail-collapsed", c);
    savePrefs({ railCollapsed: c });
  }
  setRailCollapsed(Boolean(prefs.railCollapsed));
  el.railToggle.addEventListener("click", () => setRailCollapsed(!document.body.classList.contains("rail-collapsed")));

  if (prefs.imageWidth) el.imagePanel.style.width = prefs.imageWidth + "px";
  el.gutter.addEventListener("mousedown", (e) => {
    e.preventDefault();
    const startX = e.clientX;
    const startW = el.imagePanel.getBoundingClientRect().width;
    document.body.classList.add("dragging");
    const move = (ev) => {
      const layoutW = el.layout.getBoundingClientRect().width;
      const railW = document.body.classList.contains("rail-collapsed") ? 0 : document.getElementById("rail").offsetWidth;
      const max = layoutW - railW - 380 - 6;
      const w = Math.max(240, Math.min(max, startW + ev.clientX - startX));
      el.imagePanel.style.width = w + "px";
    };
    const up = () => {
      document.body.classList.remove("dragging");
      window.removeEventListener("mousemove", move);
      window.removeEventListener("mouseup", up);
      savePrefs({ imageWidth: Math.round(el.imagePanel.getBoundingClientRect().width) });
    };
    window.addEventListener("mousemove", move);
    window.addEventListener("mouseup", up);
  });
  el.gutter.addEventListener("dblclick", () => {
    el.imagePanel.style.width = "";
    savePrefs({ imageWidth: null });
  });

  document.addEventListener("keydown", (e) => {
    const typing = e.target.matches && e.target.matches("input, textarea");

    if ((e.metaKey || e.ctrlKey) && e.key === "Enter") {
      e.preventDefault();
      save();
      return;
    }
    if (e.altKey && (e.key === "ArrowDown" || e.key === "ArrowUp")) {
      e.preventDefault();
      step(e.key === "ArrowDown" ? 1 : -1);
      return;
    }
    if (e.key === "Escape" && typing) {
      e.target.blur();
      return;
    }
    if (typing || e.metaKey || e.ctrlKey || e.altKey) return;

    if (e.key === "j") return step(1);
    if (e.key === "k") return step(-1);
    if (e.key === "[") return setRailCollapsed(!document.body.classList.contains("rail-collapsed"));
    if (e.key === "+" || e.key === "=") return zoomBy(1);
    if (e.key === "-") return zoomBy(-1);
    if (e.key === "0") return setZoom(100);
    if (e.key === "/") {
      e.preventDefault();
      setRailCollapsed(false);
      el.railFilter.focus();
      return;
    }

    // a single letter matching an option label picks it as the answer
    const f = state.form;
    if (f && f.optionRows && e.key.length === 1) {
      const hit = f.optionRows.find((r) => norm(r.labelInput.value) === e.key.toLowerCase());
      if (hit) {
        f.answerInput.value = hit.labelInput.value.trim();
        syncPicks();
        onChange();
      }
    }
  });

  window.addEventListener("beforeunload", (e) => {
    if (state.dirty) {
      e.preventDefault();
      e.returnValue = "";
    }
  });

  loadQueue();
})();
