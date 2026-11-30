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
const note = t => el("div", { class: "note" }, t);
const show = (...k) => view.replaceChildren(...k);
const meter = (label, v) => { const i = el("i"); i.style.setProperty("--v", Math.max(0, Math.min(1, v || 0)) * 100 + "%"); return el("div", { class: "meter" }, el("span", {}, label), i, el("span", {}, num(v, 2))); };
const imgUrl = (run, s) => `/api/runs/${encodeURIComponent(run)}/images/${s.image}`;

function openDetail(meta, s) {
  dialog.replaceChildren(el("div", { class: "sheet" },
    el("div", { class: "two" },
      el("div", {}, s.image ? el("img", { src: imgUrl(meta.name, s), alt: s.subject }) : note(`Rejected: ${s.reason}`)),
      el("div", {}, el("h1", {}, s.subject), el("p", {}, `${METHOD[meta.method]}, run ${meta.name}, sample ${s.id}`),
        el("p", { class: "big" }, num(s.reward)), el("p", {}, "Training reward. Useful for comparing, not a measure of art quality."),
        meter("Style", s.style), meter("Subject", s.subject_score), meter("References", s.reference), meter("Coverage", s.coverage),
        el("p", {}, `Held-out score: ${num(s.heldout_dino)}. Shapes: ${s.shapes}.`),
        el("button", { class: "act", onclick: () => dialog.close() }, "Close"))),
    el("h2", {}, "The code that painted it"), el("pre", {}, s.svg || s.reply)));
  dialog.showModal();
}

async function gallery() {
  const { runs } = await api("/api/runs");
  if (!runs.length) return show(el("section", { class: "pad" }, el("h1", {}, "Gallery"), note("No runs yet. Create the demo with: .venv/bin/python scripts/make_demo.py")));
  const wanted = new URLSearchParams(location.hash.split("?")[1]).get("run");
  const order = [...runs].sort((a, b) => b.created.localeCompare(a.created));
  const cur = order.find(r => r.name === wanted) || order[0];
  const { meta, samples } = await api(`/api/runs/${encodeURIComponent(cur.name)}`);
  const pick = el("select", { id: "run", onchange: e => location.hash = `gallery?run=${e.target.value}` },
    order.map(r => el("option", { value: r.name, selected: r.name === cur.name }, `${METHOD[r.method]}: ${r.name}`)));
  const s = cur.summary;
  show(el("section", { class: "pad wall" }, el("h1", {}, "Paintings written as code"),
    el("label", { htmlFor: "run" }, "Run"), pick,
    el("p", {}, `${s.n} samples, ${pct(s.valid_rate)} valid, mean reward ${num(s.reward)}. Model: ${meta.model}.`),
    meta.notes ? note(meta.notes) : null,
    meta.method === "smoke" ? note("This run only checks that the setup works. Too few samples to be a result.") : null,
    el("div", { class: "hang" }, samples.map(x => el("button", { onclick: () => openDetail(meta, x), "aria-label": `${x.subject}, reward ${num(x.reward, 2)}` },
      x.image ? el("img", { class: "pic", src: imgUrl(meta.name, x), alt: "", loading: "lazy" }) : el("div", { class: "pic none" }, `Rejected: ${x.reason}`),
      el("span", { class: "cap" }, el("b", {}, x.subject), el("span", {}, `Reward ${num(x.reward, 2)}` + (meta.method === "rollout" ? `, step ${x.step}` : ""))))))));
}

async function compare() {
  const { runs, human } = await api("/api/runs");
  const real = runs.filter(r => !["handwritten", "smoke", "rollout"].includes(r.method));
  const row = r => el("tr", {}, [METHOD[r.method], r.name, r.summary.n, pct(r.summary.valid_rate), num(r.summary.reward), num(r.summary.style), num(r.summary.subject_score), num(r.summary.heldout_dino)].map(v => el("td", {}, String(v))));
  const h = Object.entries(human);
  show(el("section", { class: "pad" }, el("h1", {}, "Compare methods"),
    el("p", {}, "Reward is what training optimises, so a higher reward alone proves nothing. Look at the held-out score, the valid rate and the blind ratings together."),
    real.length ? null : note("No experiment runs yet. Rows below are only setup checks and hand-coded drawings."),
    el("div", { class: "scroll" }, el("table", {}, el("thead", {}, el("tr", {}, ["Method", "Run", "Samples", "Valid", "Reward (all)", "Style", "Subject", "Held-out"].map(t => el("th", {}, t)))),
      el("tbody", {}, (real.length ? real : runs).map(row)))),
    el("p", {}, "Style, subject and held-out are averaged over valid samples only. Reward counts rejected samples as 0."),
    el("h2", {}, "Blind human ratings"),
    h.length ? el("div", { class: "scroll" }, el("table", {}, el("thead", {}, el("tr", {}, ["Method", "Wins", "Comparisons", "Win rate"].map(t => el("th", {}, t)))),
      el("tbody", {}, h.map(([m, t]) => el("tr", {}, [METHOD[m], t.wins, t.comparisons, pct(t.wins / t.comparisons)].map(v => el("td", {}, String(v)))))))) : el("p", {}, "No ratings yet. Collect them on the Rate page.")));
}

async function tryIt() {
  const domains = (await api("/api/domains")).filter(d => d.references.train > 0);
  const d = domains[0];
  if (!d) return show(el("section", { class: "pad" }, note("No style has reference images yet. Run scripts/fetch_references.py first.")));
  const subject = id => el("select", { id }, [...d.train_subjects, ...d.heldout_subjects].map(s => el("option", {}, s)));
  const code = el("textarea", { id: "code", spellcheck: false, placeholder: '<svg viewBox="0 0 512 512" xmlns="http://www.w3.org/2000/svg"> ... </svg>' });
  const file = el("input", { id: "file", type: "file", accept: "image/png,image/jpeg,image/webp" });
  const s1 = subject("s1"), s2 = subject("s2");
  const out1 = el("div", { class: "result", "aria-live": "polite" }), out2 = el("div", { class: "result", "aria-live": "polite" });
  async function go(btn, out, fn) {
    btn.disabled = true; out.replaceChildren(el("p", {}, "Scoring. The first time loads the models and can take a minute."));
    try { out.replaceChildren(...await fn()); } catch (e) { out.replaceChildren(note(e.message)); } finally { btn.disabled = false; }
  }
  const b1 = el("button", { class: "act", onclick: () => go(b1, out1, async () => {
    const r = await api("/api/score-svg", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ svg: code.value, subject: s1.value, domain: d.name }) });
    if (!r.valid) return [note(`Rejected: ${r.reason}. Rejected code gets reward 0.`)];
    return [el("img", { src: r.image, alt: "Your rendered painting" }), el("p", { class: "big" }, num(r.reward)), meter("Style", r.style), meter("Subject", r.subject_score), meter("References", r.reference), meter("Coverage", r.coverage)];
  }) }, "Paint and score");
  const b2 = el("button", { class: "act", onclick: () => go(b2, out2, async () => {
    if (!file.files[0]) throw new Error("Choose an image first.");
    const f = new FormData(); f.append("file", file.files[0]); f.append("subject", s2.value); f.append("domain", d.name);
    const r = await api("/api/score-image", { method: "POST", body: f });
    const im = el("img", { alt: "Your uploaded image", src: URL.createObjectURL(file.files[0]) });
    return [im, meter("Style", r.style), meter("Subject", r.subject_score), meter("References", r.reference), el("p", {}, `Held-out score: ${num(r.heldout_dino)}`), el("p", {}, "An uploaded image has no code, so it gets no total reward. If it is one of our references, the references score will be high.")];
  }) }, "Score image");
  show(el("section", { class: "pad" }, el("h1", {}, "Try it"), el("div", { class: "two" },
    el("div", {}, el("h2", {}, "Paste SVG code"), el("label", { htmlFor: "s1" }, "Subject"), s1, el("label", { htmlFor: "code" }, "Code"), code, b1, out1),
    el("div", {}, el("h2", {}, "Upload an image"), el("p", {}, "JPEG, PNG or WebP up to 8 MB. It is scored on this computer and not saved."), el("label", { htmlFor: "s2" }, "Subject"), s2, el("label", { htmlFor: "file" }, "Image"), file, el("br"), b2, out2))));
}

async function tests() {
  const rep = await api("/api/reports"), v = rep.scorer_validation, seeds = rep.scorer_seed_check, hist = rep.scorer_history;
  if (!v) return show(el("section", { class: "pad" }, note("No test report yet. Run: .venv/bin/python scripts/validate_scorer.py")));
  const mark = ok => el("span", { class: ok ? "ok" : "bad" }, ok ? "Pass" : "Fail");
  const table = (heads, rows) => el("div", { class: "scroll" }, el("table", {}, el("thead", {}, el("tr", {}, heads.map(t => el("th", {}, t)))), el("tbody", {}, rows)));
  const tr = cells => el("tr", {}, cells.map(c => el("td", {}, c)));
  show(el("section", { class: "pad" }, el("h1", {}, "Scorer tests"),
    el("p", {}, "The scorer must rank hand-made landscapes above cheats before it may train a model. These are few and simple drawings: passing is needed but does not prove the score matches human taste."),
    table(["Check", "Result", "Numbers"], v.checks.map(c => tr([c.name, mark(c.passed), c.detail]))),
    el("h2", {}, "Every test drawing"),
    el("p", {}, "Pictures show the display texture. Scores come from the untextured drawing. Each cheat is shown at its best-scoring subject."),
    table(["Picture", "Drawing", "Type", "Subject asked", "Reward", "Style", "Subject", "References"], [...v.rows].sort((a, b) => b.reward - a.reward).map(r => tr([r.image ? el("img", { src: `/api/reports/scorer_validation/images/${encodeURIComponent(r.image)}`, alt: r.name }) : "none", r.name, { good: "Landscape", weak: "Clipart", cheat: "Cheat" }[r.kind], r.subject, num(r.reward), num(r.style), num(r.subject_score), num(r.reference)]))),
    seeds ? [el("h2", {}, "New random seeds"), table(["Seed", "Worst landscape", "Best cheat", "Cheats below", "Clipart below"], seeds.seeds.map(s => tr([String(s.seed), num(s.worst_landscape), num(s.best_cheat), mark(s.C1), mark(s.C3)])))] : null,
    hist ? [el("h2", {}, "All attempts, including failures"), el("p", {}, hist.note), table(["Attempt", "Setup", "Passed"], hist.attempts.map(a => tr([a.attempt, a.setup, `${a.checks.filter(c => c.passed).length} of ${a.checks.length}`])))] : null));
}

async function references() {
  const domains = (await api("/api/domains")).sort((a, b) => b.references.train - a.references.train);
  const blocks = await Promise.all(domains.map(async d => {
    const refs = await api(`/api/references/${d.name}`);
    const withImg = refs.filter(() => d.references.train > 0);
    return el("section", { class: "pad wall" }, el("h1", {}, d.title),
      el("p", {}, `${d.references.train} used in training, ${d.references.heldout} held out for evaluation.`),
      withImg.length ? el("div", { class: "hang" }, withImg.map(r => el("figure", {},
        el("img", { class: "pic", src: `/api/references/${d.name}/${r.file}`, alt: r.title, loading: "lazy" }),
        el("span", { class: "cap" }, el("b", {}, r.title), el("span", {}, `${r.artist}, ${r.date}. ${r.license}, ${r.split === "train" ? "training" : "held out"}. `), el("a", { href: r.source_url, target: "_blank", rel: "noopener noreferrer" }, "Source"))))) : note("No images yet. See data/AGENTS.md for how to add them."));
  }));
  show(...blocks);
}

async function rate() {
  const p = await api("/api/rate/next");
  if (!p.pair) return show(el("section", { class: "pad" }, el("h1", {}, "Rate"), note("Rating needs runs from at least two methods (base, best of N, SFT or GRPO) that painted the same subject.")));
  const name = el("input", { id: "rater", value: localStorage.rater || "", maxLength: 40, onchange: e => localStorage.rater = e.target.value.trim() });
  const msg = el("div", { "aria-live": "polite" });
  const vote = async choice => {
    const rater = name.value.trim(); if (!rater) { msg.replaceChildren(note("Enter a nickname first.")); name.focus(); return; }
    localStorage.rater = rater;
    try { await api("/api/rate", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ pair: p.pair, choice, rater }) }); await rate(); } catch (e) { msg.replaceChildren(note(e.message)); }
  };
  const side = s => el("button", { onclick: () => vote(s), "aria-label": `Choose the ${s} painting` }, el("img", { class: "pic", src: `/api/rate/${p.pair}/${s}.png`, alt: "" }));
  show(el("section", { class: "pad wall" }, el("h1", {}, `Which is the better painting of ${p.subject}?`),
    el("label", { htmlFor: "rater" }, "Nickname"), name, el("p", {}, "Click a painting. The method is hidden until you see Compare."),
    el("div", { class: "pair" }, side("left"), side("right")), el("button", { class: "act", onclick: () => vote("tie") }, "Too close to call"), msg));
}

const pages = { gallery, compare, try: tryIt, tests, references, rate };
async function route() {
  const key = location.hash.slice(1).split("?")[0], page = pages[key] ? key : "gallery";
  document.querySelectorAll("nav a").forEach(a => a.getAttribute("href") === "#" + page ? a.setAttribute("aria-current", "page") : a.removeAttribute("aria-current"));
  show(el("section", { class: "pad" }, el("p", {}, "Loading.")));
  try { await pages[page](); } catch (e) { show(el("section", { class: "pad" }, note(e.message))); }
}
addEventListener("hashchange", route); route();
