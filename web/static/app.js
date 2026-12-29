"use strict";
// Text always goes through textContent. SVG from models is shown only as PNG.
const view = document.getElementById("view"), dialog = document.getElementById("detail");

function el(tag, props = {}, ...kids) {
  const n = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) {
    if (k.startsWith("on")) n.addEventListener(k.slice(2), v);
    else if (k === "class") n.className = v;
    else if (k in n && k !== "list") n[k] = v;
    else n.setAttribute(k, v);
  }
  n.append(...kids.flat().filter(k => k !== null && k !== undefined));
  return n;
}
async function api(path, opts) {
  const r = await fetch(path, opts);
  if (!r.ok) {
    let msg = `The request failed (${r.status}).`;
    try { const d = (await r.json()).detail; if (typeof d === "string") msg = d; else if (Array.isArray(d)) msg = d[0].msg; } catch {}
    throw new Error(msg);
  }
  return r.json();
}
const num = (v, d = 3) => v === null || v === undefined ? "not scored" : Number(v).toFixed(d);
const pct = v => v === null || v === undefined ? "none" : Math.round(v * 100) + "%";
const METHOD = { handwritten: "Hand-coded test", base: "Base model", best_of_n: "Best of N", sft: "SFT", grpo: "GRPO (RL)", smoke: "Setup check", rollout: "Training samples" };
const methodName = m => { const [k, arm] = m.split(":"); return (METHOD[k] || k) + (arm ? `, trained on ${arm}` : ""); };
const note = t => el("div", { class: "note" }, t);
const show = (...k) => view.replaceChildren(...k.flat(Infinity).filter(x => x !== null && x !== undefined));
const head = (title, text, extra) => el("header", {}, el("h1", {}, title), text ? el("p", { class: "lede" }, text) : null, extra || null);
const page = (h, ...k) => show(h, ...k);
const fact = (name, v) => el("div", {}, el("dt", {}, name), el("dd", {}, v));
const imgUrl = (run, s) => `/api/runs/${encodeURIComponent(run)}/images/${s.image}`;

// Label, thin bar, value. Rows are [label, value in 0..1].
function scores(rows) {
  return el("div", { class: "scores" }, rows.flatMap(([label, v]) => {
    const bar = el("i");
    bar.style.setProperty("--v", Math.max(0, Math.min(1, v || 0)) * 100 + "%");
    return [el("span", {}, label), bar, el("span", { class: "n" }, num(v, 2))];
  }));
}
// Paper-style table. A column is right-aligned when its first cell is a number.
const isNum = c => typeof c === "number" || (typeof c === "string" && /^-?\d[\d.,]*%?$/.test(c));
function table(heads, rows) {
  const right = heads.map((_, i) => rows.length > 0 && isNum(rows[0][i]));
  return el("div", { class: "scroll" }, el("table", {},
    el("thead", {}, el("tr", {}, heads.map((t, i) => el("th", { class: right[i] ? "n" : "" }, t)))),
    el("tbody", {}, rows.map(r => el("tr", {}, r.map((c, i) => el("td", { class: right[i] ? "n" : "" }, typeof c === "number" ? String(c) : c)))))));
}

function openDetail(meta, s) {
  dialog.replaceChildren(el("div", { class: "sheet" },
    el("div", { class: "two" },
      el("div", {}, s.image ? el("img", { src: imgUrl(meta.name, s), alt: s.subject }) : note(`Rejected: ${s.reason}`)),
      el("div", {}, el("p", { class: "title" }, s.subject), el("p", { class: "lede" }, `${METHOD[meta.method]}, run ${meta.name}, sample ${s.id}`),
        el("p", { class: "big" }, num(s.reward)), el("p", {}, "Training reward. Useful for comparing, not a measure of art quality."),
        scores([["Style", s.style], ["Subject", s.subject_score], ["References", s.reference], ["Coverage", s.coverage]]),
        el("p", {}, `Held-out score: ${num(s.heldout_dino)}. Shapes: ${s.shapes}.`),
        el("button", { class: "act", onclick: () => dialog.close() }, "Close"))),
    el("h2", {}, "The code that painted it"), el("pre", {}, s.svg || s.reply)));
  dialog.showModal();
}

async function gallery() {
  const { runs } = await api("/api/runs");
  if (!runs.length) return page(head("Gallery", "Nothing has been painted yet."), note("No runs yet. Create the demo with: uv run python scripts/make_demo.py"));
  const wanted = new URLSearchParams(location.hash.split("?")[1]).get("run");
  const order = [...runs].sort((a, b) => b.created.localeCompare(a.created));
  const cur = order.find(r => r.name === wanted) || order[0];
  const { meta, samples } = await api(`/api/runs/${encodeURIComponent(cur.name)}`);
  const pick = el("select", { id: "run", onchange: e => location.hash = `gallery?run=${e.target.value}` },
    order.map(r => el("option", { value: r.name, selected: r.name === cur.name }, `${methodName(r.trained_arm ? `${r.method}:${r.trained_arm}` : r.method)}: ${r.name}`)));
  const s = cur.summary;
  page(head("Gallery", "Each picture is the rendered output of SVG code written by the model. Select a picture to see its scores and code."),
    el("div", { class: "controls" }, el("div", {}, el("label", { htmlFor: "run" }, "Run"), pick),
      el("dl", { class: "facts" }, fact("Samples", String(s.n)), fact("Valid", pct(s.valid_rate)), fact("Mean reward", num(s.reward, 2)))),
    meta.notes ? note(meta.notes) : null,
    meta.method === "smoke" ? note("This run only checks that the setup works. It has too few samples to be a result.") : null,
    meta.method === "handwritten" ? note("These drawings were written by hand to test the scorer. They are not model output.") : null,
    meta.model !== "none" ? el("p", { class: "lede" }, `Model: ${meta.model}`) : null,
    el("div", { class: "grid" }, samples.map(x => el("button", { onclick: () => openDetail(meta, x), "aria-label": `${x.subject}, reward ${num(x.reward, 2)}` },
      x.image ? el("img", { class: "pic", src: imgUrl(meta.name, x), alt: "", loading: "lazy" }) : el("div", { class: "pic none" }, `Rejected: ${x.reason}`),
      el("span", { class: "cap" }, el("b", {}, x.subject), `. Reward ${num(x.reward, 2)}` + (meta.method === "rollout" ? `, step ${x.step}` : "") + ".")))));
}

async function compare() {
  const { runs, human } = await api("/api/runs");
  const real = runs.filter(r => !["handwritten", "smoke", "rollout"].includes(r.method));
  const rows = (real.length ? real : runs).flatMap(r => [["Train", r.train], ["Held-out", r.heldout]].filter(([, x]) => x.n)
    .map(([g, x]) => [methodName(r.trained_arm ? `${r.method}:${r.trained_arm}` : r.method), r.name, g, x.n, pct(x.valid_rate), num(x.reward), num(x.style), num(x.subject_score), num(x.heldout_dino)]));
  const h = Object.entries(human);
  page(head("Compare methods", "Training optimises the reward, so a higher reward alone proves nothing. Read it together with the held-out score, the valid rate and the blind ratings."),
    real.length ? null : note("No experiment runs yet. The rows below are only setup checks and hand-coded drawings."),
    el("h2", {}, "Table 1. Automatic measures"),
    table(["Method", "Run", "Subjects", "Samples", "Valid", "Reward", "Style", "Subject", "Held-out"], rows),
    el("p", { class: "lede" }, "Style, subject and held-out are means over valid samples only. Reward counts rejected samples as 0."),
    el("h2", {}, "Table 2. Blind human ratings"),
    h.length ? table(["Method", "Wins", "Comparisons", "Win rate"], h.map(([m, t]) => [methodName(m), t.wins, t.comparisons, pct(t.wins / t.comparisons)]))
      : el("p", {}, "No ratings yet. Collect them on the Rate page."));
}

async function tryIt() {
  const domains = (await api("/api/domains")).filter(d => d.references.train > 0);
  const d = domains[0];
  if (!d) return page(head("Try the scorer"), note("No style has reference images yet. Run scripts/build_mithila.py first."));
  const subject = id => el("select", { id }, [...d.train_subjects, ...d.heldout_subjects].map(s => el("option", {}, s)));
  const code = el("textarea", { id: "code", spellcheck: false, placeholder: '<svg viewBox="0 0 512 512" xmlns="http://www.w3.org/2000/svg"> ... </svg>' });
  const file = el("input", { id: "file", type: "file", accept: "image/png,image/jpeg,image/webp" });
  const s1 = subject("s1"), s2 = subject("s2");
  const out1 = el("div", { class: "result", "aria-live": "polite" }), out2 = el("div", { class: "result", "aria-live": "polite" });
  async function go(btn, out, fn) {
    btn.disabled = true; out.replaceChildren(el("p", { class: "lede" }, "Scoring. The first time loads the models and can take a minute."));
    try { out.replaceChildren(...await fn()); } catch (e) { out.replaceChildren(note(e.message)); } finally { btn.disabled = false; }
  }
  const b1 = el("button", { class: "act", onclick: () => go(b1, out1, async () => {
    const r = await api("/api/score-svg", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ svg: code.value, subject: s1.value, domain: d.name }) });
    if (!r.valid) return [note(`Rejected: ${r.reason}. Rejected code gets reward 0.`)];
    return [el("img", { src: r.image, alt: "Your rendered painting" }), el("p", { class: "big" }, num(r.reward)),
      scores([["Subject", r.subject_score], ...Object.entries(r.rules).map(([k, v]) => [k[0].toUpperCase() + k.slice(1), v]), ["Style (CLIP)", r.style], ["References (CLIP)", r.reference]])];
  }) }, "Paint and score");
  const b2 = el("button", { class: "act", onclick: () => go(b2, out2, async () => {
    if (!file.files[0]) throw new Error("Choose an image first.");
    const f = new FormData(); f.append("file", file.files[0]); f.append("subject", s2.value); f.append("domain", d.name);
    const r = await api("/api/score-image", { method: "POST", body: f });
    const im = el("img", { alt: "Your uploaded image", src: URL.createObjectURL(file.files[0]) });
    return [im, scores([["Style", r.style], ["Subject", r.subject_score], ["References", r.reference]]), el("p", {}, `Held-out score: ${num(r.heldout_dino)}`),
      el("p", { class: "lede" }, "An uploaded image has no code, so it gets no total reward. If it is one of our references, the references score will be high.")];
  }) }, "Score image");
  page(head("Try the scorer", "Paste drawing code or upload a picture, and see how the scorer judges it."), el("div", { class: "two" },
    el("div", {}, el("h2", {}, "Paste SVG code"), el("label", { htmlFor: "s1" }, "Subject"), s1, el("label", { htmlFor: "code" }, "Code"), code, b1, out1),
    el("div", {}, el("h2", {}, "Upload an image"), el("p", { class: "lede" }, "JPEG, PNG or WebP up to 8 MB. It is scored on this computer and not saved."),
      el("label", { htmlFor: "s2" }, "Subject"), s2, el("label", { htmlFor: "file" }, "Image"), file, el("br"), b2, out2)));
}

async function tests() {
  const rep = await api("/api/reports"), v = rep.scorer_validation, seeds = rep.scorer_seed_check, hist = rep.scorer_history;
  if (!v) return page(head("Scorer tests"), note("No test report yet. Run: uv run python scripts/validate_scorer.py"));
  const mark = ok => el("span", { class: ok ? "ok" : "bad" }, ok ? "Pass" : "Fail");
  const thumb = r => r.image ? el("img", { src: `/api/reports/scorer_validation/images/${encodeURIComponent(r.image)}`, alt: r.name }) : "none";
  page(head("Scorer tests", "Before it may train a model, the scorer has to rank real attempts above cheats. These hand-made drawings are few and simple: passing is needed, but it does not show that the score matches human taste."),
    el("h2", {}, "Table 1. Pass criteria"),
    table(["Check", "Result", "Numbers"], v.checks.map(c => [c.name, mark(c.passed), c.detail])),
    el("h2", {}, "Table 2. Every test drawing"),
    el("p", { class: "lede" }, "Pictures show the display texture. Scores come from the untextured drawing. Each cheat is shown at its best-scoring subject."),
    table(["Picture", "Drawing", "Type", "Subject asked", "Reward", "Style", "Subject", "References"], [...v.rows].sort((a, b) => b.reward - a.reward)
      .map(r => [thumb(r), r.name, { good: "Landscape", weak: "Clipart", cheat: "Cheat" }[r.kind], r.subject, num(r.reward), num(r.style), num(r.subject_score), num(r.reference)])),
    seeds ? [el("h2", {}, "Table 3. New random seeds"), table(["Seed", "Worst landscape", "Best cheat", "Cheats below", "Clipart below"],
      seeds.seeds.map(s => [String(s.seed), num(s.worst_landscape), num(s.best_cheat), mark(s.C1), mark(s.C3)]))] : null,
    hist ? [el("h2", {}, "Table 4. All attempts, including failures"), el("p", { class: "lede" }, hist.note),
      table(["Attempt", "Setup", "Passed"], hist.attempts.map(a => [String(a.attempt), a.setup, `${a.checks.filter(c => c.passed).length} of ${a.checks.length}`]))] : null);
}

async function references() {
  const domains = await api("/api/domains");
  const blocks = await Promise.all(domains.map(async d => {
    const refs = d.references.train > 0 ? await api(`/api/references/${d.name}`) : [];
    return [el("h2", {}, d.title), el("p", { class: "lede" }, `${d.references.train} used by the scorer in training, ${d.references.heldout} held out for evaluation.`),
      refs.length ? el("div", { class: "refs" }, refs.map(r => el("figure", {},
        el("img", { class: "pic", src: `/api/references/${d.name}/${r.file}`, alt: r.title, loading: "lazy" }),
        el("figcaption", { class: "cap" }, el("b", {}, r.title), `. ${r.artist === "unknown" ? "Artist unknown" : r.artist}, ${r.date}. ${r.license}, ${r.split === "train" ? "training" : "held out"}. `,
          el("a", { href: r.source_url, target: "_blank", rel: "noopener noreferrer" }, "Source"))))) : note("No images yet. See data/AGENTS.md for how to add them.")];
  }));
  page(head("Reference paintings", "Real paintings of each style. The scorer compares every drawing with the training set; the held-out set is used only for evaluation. The model never sees either."), ...blocks);
}

// Blind pairwise choice, shared by the Rate and Check scorer pages.
function pairPage(p, title, text, extra, post, again, reloadOnName = false) {
  const name = el("input", { id: "rater", value: localStorage.rater || "", maxLength: 40, onchange: e => { localStorage.rater = e.target.value.trim(); if (reloadOnName) again(); } });
  const msg = el("div", { "aria-live": "polite" });
  const vote = async choice => {
    const rater = name.value.trim(); if (!rater) { msg.replaceChildren(note("Enter a nickname first.")); name.focus(); return; }
    localStorage.rater = rater;
    try { await api(post, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ pair: p.pair, choice, rater }) }); await again(); } catch (e) { msg.replaceChildren(note(e.message)); }
  };
  const side = s => el("button", { onclick: () => vote(s), "aria-label": `Choose the ${s} painting` }, el("img", { class: "pic", src: `/api/rate/${p.pair}/${s}.png`, alt: "" }));
  page(head(title, text), el("label", { htmlFor: "rater" }, "Nickname"), name, extra,
    el("div", { class: "pair" }, side("left"), side("right")), el("button", { class: "act", onclick: () => vote("tie") }, "Too close to call"), msg);
}

async function rate() {
  const p = await api("/api/rate/next");
  if (!p.pair) return page(head("Rate", "Choose the better painting without knowing which method made it."), note("Rating needs runs from at least two methods (base, best of N, SFT or GRPO) that painted the same subject."));
  pairPage(p, `Which is the better painting of ${p.subject}?`, "Select the painting you prefer. The method stays hidden.", null, "/api/rate", rate);
}

async function checkScorer() {
  const rater = localStorage.rater || "";
  const [p, sum] = await Promise.all([api(`/api/check/next?rater=${encodeURIComponent(rater)}`), api(`/api/check/summary?rater=${encodeURIComponent(rater)}`)]);
  const progress = sum.agreement === undefined ? el("p", { class: "lede" }, `${sum.answered} of ${sum.target} answered. The agreement is shown when you reach ${sum.target}.`)
    : note(`The scorer agreed with you on ${sum.agree} of ${sum.compared} pairs (${pct(sum.agreement)}); ${sum.ties} ties were left out. This is a small sample. Compare it with the rules in plan T4.`);
  if (!p.pair) return page(head("Check the scorer", "Do you and the scorer prefer the same pictures?"), progress, note("This needs a base run with at least two valid pictures of one subject that you have not answered yet."));
  pairPage(p, `Which is the better painting of ${p.subject}?`, "Scores stay hidden. Choose with your own taste.", progress, "/api/check", checkScorer, true);
}

const pages = { gallery, compare, try: tryIt, tests, references, rate, check: checkScorer };
async function route() {
  const key = location.hash.slice(1).split("?")[0], name = pages[key] ? key : "gallery";
  document.querySelectorAll("nav a").forEach(a => a.getAttribute("href") === "#" + name ? a.setAttribute("aria-current", "page") : a.removeAttribute("aria-current"));
  if (!view.firstChild) show(el("p", { class: "lede" }, "Loading."));
  try { await pages[name](); } catch (e) { page(head("Something went wrong"), note(e.message)); }
  scrollTo(0, 0);
}
addEventListener("hashchange", route); route();
