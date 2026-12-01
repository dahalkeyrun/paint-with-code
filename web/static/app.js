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
// Header paintings are CC0 works from our own train references, see art/art.json.
const ART = { gallery: "109239", compare: "93014", try: "84371", tests: "106088", references: "144968", rate: "140338", check: "93014", live: "106088" };
const artInfo = fetch("art/art.json").then(r => r.json()).catch(() => []);
async function hero(page, title, text, extra) {
  const a = (await artInfo).find(x => x.file === ART[page] + ".jpg");
  const n = el("section", { class: page === "gallery" ? "hero tall" : "hero" }, el("h1", {}, title), el("p", {}, text),
    el("div", { class: "row" }, extra || el("span"), a ? el("a", { class: "credit", href: a.source_url, target: "_blank", rel: "noopener noreferrer" }, `${a.artist}, ${a.title}, ${a.date}`) : null));
  n.style.backgroundImage = `url(art/${ART[page]}.jpg)`;
  return n;
}
const fact = (name, v) => el("div", {}, el("dt", {}, name), el("dd", {}, v));
const page = (head, ...k) => show(head, el("section", { class: "pad" }, ...k));
const imgUrl = (run, s) => `/api/runs/${encodeURIComponent(run)}/images/${s.image}`;

function openDetail(meta, s) {
  dialog.replaceChildren(el("div", { class: "sheet" },
    el("div", { class: "two" },
      el("div", {}, s.image ? el("img", { src: imgUrl(meta.name, s), alt: s.subject }) : note(`Rejected: ${s.reason}`)),
      el("div", {}, el("p", { class: "title" }, s.subject), el("p", {}, `${METHOD[meta.method]}, run ${meta.name}, sample ${s.id}`),
        el("p", { class: "big" }, num(s.reward)), el("p", {}, "Training reward. Useful for comparing, not a measure of art quality."),
        meter("Style", s.style), meter("Subject", s.subject_score), meter("References", s.reference), meter("Coverage", s.coverage),
        el("p", {}, `Held-out score: ${num(s.heldout_dino)}. Shapes: ${s.shapes}.`),
        el("button", { class: "act", onclick: () => dialog.close() }, "Close"))),
    el("h2", {}, "The code that painted it"), el("pre", {}, s.svg || s.reply)));
  dialog.showModal();
}

async function gallery() {
  const { runs } = await api("/api/runs");
  if (!runs.length) return page(await hero("gallery", "Paintings written as code", "Nothing has been painted yet."), note("No runs yet. Create the demo with: .venv/bin/python scripts/make_demo.py"));
  const wanted = new URLSearchParams(location.hash.split("?")[1]).get("run");
  const order = [...runs].sort((a, b) => b.created.localeCompare(a.created));
  const cur = order.find(r => r.name === wanted) || order[0];
  const { meta, samples } = await api(`/api/runs/${encodeURIComponent(cur.name)}`);
  const pick = el("select", { id: "run", onchange: e => location.hash = `gallery?run=${e.target.value}` },
    order.map(r => el("option", { value: r.name, selected: r.name === cur.name }, `${METHOD[r.method]}: ${r.name}`)));
  const s = cur.summary;
  const panel = el("div", { class: "panel glass" }, el("div", {}, el("label", { htmlFor: "run" }, "Run"), pick),
    el("dl", { class: "facts" }, fact("Samples", String(s.n)), fact("Valid", pct(s.valid_rate)), fact("Mean reward", num(s.reward, 2))));
  page(await hero("gallery", "Paintings written as code", "A small language model writes SVG. The code is the painting. Headers show real oil paintings from our reference set.", panel),
    meta.notes ? note(meta.notes) : null,
    meta.method === "smoke" ? note("This run only checks that the setup works. It has too few samples to be a result.") : null,
    meta.model !== "none" ? el("p", {}, `Model: ${meta.model}`) : null,
    el("div", { class: "hang" }, samples.map(x => el("button", { onclick: () => openDetail(meta, x), "aria-label": `${x.subject}, reward ${num(x.reward, 2)}` },
      x.image ? el("img", { class: "pic", src: imgUrl(meta.name, x), alt: "", loading: "lazy" }) : el("div", { class: "pic none" }, `Rejected: ${x.reason}`),
      el("span", { class: "cap" }, el("b", {}, x.subject), el("span", {}, `Reward ${num(x.reward, 2)}` + (meta.method === "rollout" ? `, step ${x.step}` : "")))))));
}

async function compare() {
  const { runs, human } = await api("/api/runs");
  const real = runs.filter(r => !["handwritten", "smoke", "rollout"].includes(r.method));
  const row = r => [["Train subjects", r.train], ["Held-out subjects", r.heldout]].filter(([, x]) => x.n).map(([g, x]) => el("tr", {}, [METHOD[r.method], r.name, g, x.n, pct(x.valid_rate), num(x.reward), num(x.style), num(x.subject_score), num(x.heldout_dino)].map(v => el("td", {}, String(v)))));
  const h = Object.entries(human);
  page(await hero("compare", "Compare methods", "Training optimises the reward, so a higher reward alone proves nothing. Read it with the held-out score, the valid rate and the blind ratings."),
    real.length ? null : note("No experiment runs yet. Rows below are only setup checks and hand-coded drawings."),
    el("div", { class: "scroll" }, el("table", {}, el("thead", {}, el("tr", {}, ["Method", "Run", "Subjects", "Samples", "Valid", "Reward (all)", "Style", "Subject", "Held-out"].map(t => el("th", {}, t)))),
      el("tbody", {}, (real.length ? real : runs).flatMap(row)))),
    el("p", {}, "Style, subject and held-out are averaged over valid samples only. Reward counts rejected samples as 0."),
    el("h2", {}, "Blind human ratings"),
    h.length ? el("div", { class: "scroll" }, el("table", {}, el("thead", {}, el("tr", {}, ["Method", "Wins", "Comparisons", "Win rate"].map(t => el("th", {}, t)))),
      el("tbody", {}, h.map(([m, t]) => el("tr", {}, [METHOD[m], t.wins, t.comparisons, pct(t.wins / t.comparisons)].map(v => el("td", {}, String(v)))))))) : el("p", {}, "No ratings yet. Collect them on the Rate page."));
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
  page(await hero("try", "Try the scorer", "Paste drawing code or upload a picture, and see how the scorer judges it."), el("div", { class: "two" },
    el("div", {}, el("h2", {}, "Paste SVG code"), el("label", { htmlFor: "s1" }, "Subject"), s1, el("label", { htmlFor: "code" }, "Code"), code, b1, out1),
    el("div", {}, el("h2", {}, "Upload an image"), el("p", {}, "JPEG, PNG or WebP up to 8 MB. It is scored on this computer and not saved."), el("label", { htmlFor: "s2" }, "Subject"), s2, el("label", { htmlFor: "file" }, "Image"), file, el("br"), b2, out2)));
}

async function tests() {
  const rep = await api("/api/reports"), v = rep.scorer_validation, seeds = rep.scorer_seed_check, hist = rep.scorer_history;
  if (!v) return show(el("section", { class: "pad" }, note("No test report yet. Run: .venv/bin/python scripts/validate_scorer.py")));
  const mark = ok => el("span", { class: ok ? "ok" : "bad" }, ok ? "Pass" : "Fail");
  const table = (heads, rows) => el("div", { class: "scroll" }, el("table", {}, el("thead", {}, el("tr", {}, heads.map(t => el("th", {}, t)))), el("tbody", {}, rows)));
  const tr = cells => el("tr", {}, cells.map(c => el("td", {}, c)));
  page(await hero("tests", "Scorer tests", "The scorer has to rank landscapes above cheats before it may train a model."),
    el("p", {}, "These hand-made drawings are few and simple. Passing is needed, but it does not prove that the score matches human taste."),
    table(["Check", "Result", "Numbers"], v.checks.map(c => tr([c.name, mark(c.passed), c.detail]))),
    el("h2", {}, "Every test drawing"),
    el("p", {}, "Pictures show the display texture. Scores come from the untextured drawing. Each cheat is shown at its best-scoring subject."),
    table(["Picture", "Drawing", "Type", "Subject asked", "Reward", "Style", "Subject", "References"], [...v.rows].sort((a, b) => b.reward - a.reward).map(r => tr([r.image ? el("img", { src: `/api/reports/scorer_validation/images/${encodeURIComponent(r.image)}`, alt: r.name }) : "none", r.name, { good: "Landscape", weak: "Clipart", cheat: "Cheat" }[r.kind], r.subject, num(r.reward), num(r.style), num(r.subject_score), num(r.reference)]))),
    seeds ? [el("h2", {}, "New random seeds"), table(["Seed", "Worst landscape", "Best cheat", "Cheats below", "Clipart below"], seeds.seeds.map(s => tr([String(s.seed), num(s.worst_landscape), num(s.best_cheat), mark(s.C1), mark(s.C3)])))] : null,
    hist ? [el("h2", {}, "All attempts, including failures"), el("p", {}, hist.note), table(["Attempt", "Setup", "Passed"], hist.attempts.map(a => tr([a.attempt, a.setup, `${a.checks.filter(c => c.passed).length} of ${a.checks.length}`])))] : null);
}

async function references() {
  const domains = (await api("/api/domains")).sort((a, b) => b.references.train - a.references.train);
  const blocks = await Promise.all(domains.map(async d => {
    const refs = await api(`/api/references/${d.name}`);
    const withImg = refs.filter(() => d.references.train > 0);
    return [el("h2", {}, d.title), el("p", {}, `${d.references.train} used by the scorer in training, ${d.references.heldout} held out for evaluation.`),
      withImg.length ? el("div", { class: "salon" }, withImg.map(r => el("figure", {},
        el("img", { class: "pic", src: `/api/references/${d.name}/${r.file}`, alt: r.title, loading: "lazy" }),
        el("span", { class: "cap" }, el("b", {}, r.title), el("span", {}, `${r.artist}, ${r.date}. ${r.license}, ${r.split === "train" ? "training" : "held out"}. `), el("a", { href: r.source_url, target: "_blank", rel: "noopener noreferrer" }, "Source"))))) : note("No images yet. See data/AGENTS.md for how to add them.")];
  }));
  page(await hero("references", "The paintings it is judged against", "Real oil landscapes. The scorer compares each drawing with them. The model itself never sees them."), ...blocks);
}

async function rate() {
  const p = await api("/api/rate/next");
  if (!p.pair) return page(await hero("rate", "Rate", "Choose the better painting without knowing which method made it."), note("Rating needs runs from at least two methods (base, best of N, SFT or GRPO) that painted the same subject."));
  const name = el("input", { id: "rater", value: localStorage.rater || "", maxLength: 40, onchange: e => localStorage.rater = e.target.value.trim() });
  const msg = el("div", { "aria-live": "polite" });
  const vote = async choice => {
    const rater = name.value.trim(); if (!rater) { msg.replaceChildren(note("Enter a nickname first.")); name.focus(); return; }
    localStorage.rater = rater;
    try { await api("/api/rate", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ pair: p.pair, choice, rater }) }); await rate(); } catch (e) { msg.replaceChildren(note(e.message)); }
  };
  const side = s => el("button", { onclick: () => vote(s), "aria-label": `Choose the ${s} painting` }, el("img", { class: "pic", src: `/api/rate/${p.pair}/${s}.png`, alt: "" }));
  page(await hero("rate", `Which is the better painting of ${p.subject}?`, "Click the painting you prefer. The method stays hidden."),
    el("label", { htmlFor: "rater" }, "Nickname"), name,
    el("div", { class: "pair" }, side("left"), side("right")), el("button", { class: "act", onclick: () => vote("tie") }, "Too close to call"), msg);
}

const themeBtn = document.getElementById("theme"), root = document.documentElement;
const label = () => themeBtn.textContent = root.dataset.theme === "dark" ? "Light" : "Dark";
themeBtn.addEventListener("click", () => { localStorage.theme = root.dataset.theme = root.dataset.theme === "dark" ? "light" : "dark"; label(); });
label();

async function checkScorer() {
  const rater = localStorage.rater || "";
  const [p, sum] = await Promise.all([api(`/api/check/next?rater=${encodeURIComponent(rater)}`), api(`/api/check/summary?rater=${encodeURIComponent(rater)}`)]);
  const name = el("input", { id: "rater", value: rater, maxLength: 40, onchange: e => { localStorage.rater = e.target.value.trim(); checkScorer(); } });
  const progress = sum.agreement === undefined ? el("p", {}, `${sum.answered} of ${sum.target} answered. The agreement is shown when you reach ${sum.target}.`)
    : note(`The scorer agreed with you on ${sum.agree} of ${sum.compared} pairs (${pct(sum.agreement)}); ${sum.ties} ties were left out. This is a small sample. Compare it with the rules in plan T4.`);
  if (!p.pair) return page(await hero("check", "Check the scorer", "Do you and the scorer prefer the same pictures?"), progress, note("This needs a base run with at least two valid pictures of one subject that you have not answered yet."));
  const msg = el("div", { "aria-live": "polite" });
  const vote = async choice => {
    const r = name.value.trim(); if (!r) { msg.replaceChildren(note("Enter a nickname first.")); name.focus(); return; }
    localStorage.rater = r;
    try { await api("/api/check", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ pair: p.pair, choice, rater: r }) }); await checkScorer(); } catch (e) { msg.replaceChildren(note(e.message)); }
  };
  const side = s => el("button", { onclick: () => vote(s), "aria-label": `Choose the ${s} painting` }, el("img", { class: "pic", src: `/api/rate/${p.pair}/${s}.png`, alt: "" }));
  page(await hero("check", `Which is the better painting of ${p.subject}?`, "Scores stay hidden. Choose with your own taste."), el("label", { htmlFor: "rater" }, "Nickname"), name, progress,
    el("div", { class: "pair" }, side("left"), side("right")), el("button", { class: "act", onclick: () => vote("tie") }, "Too close to call"), msg);
}

let liveTimer = 0;
async function live() {
  const loops = await api("/api/auto");
  const head = extra => hero("live", "Live", "The computer paints, scores and learns by itself. New pictures appear here.", extra);
  if (!loops.length) return page(await head(), note("No loop yet. Start one with: python scripts/auto_loop.py --run auto-1"));
  const wanted = new URLSearchParams(location.hash.split("?")[1]).get("run");
  const cur = loops.find(l => l.run === wanted) || loops.find(l => l.state === "running") || [...loops].sort((a, b) => b.time.localeCompare(a.time))[0];
  const meta = (await api(`/api/runs/${encodeURIComponent(cur.run)}`)).meta;
  const pick = el("select", { id: "loop", onchange: e => location.hash = `live?run=${e.target.value}` }, loops.map(l => el("option", { value: l.run, selected: l.run === cur.run }, l.run)));
  const facts = el("dl", { class: "facts" }), state = el("div", { class: "note", role: "status" }), body = el("tbody"), feed = el("div", { class: "hang" });
  const stop = el("button", { class: "act", onclick: async () => {
    stop.disabled = true;
    try { await api(`/api/auto/${encodeURIComponent(cur.run)}/stop`, { method: "POST", headers: { "X-Paintcode": "1" } }); stop.textContent = "Stopping after this batch"; } catch (e) { stop.disabled = false; state.textContent = e.message; }
  } }, "Stop the loop");
  let last = -1;
  const card = x => el("button", { onclick: () => openDetail(meta, x), "aria-label": `${x.subject}, reward ${num(x.reward, 2)}` },
    x.image ? el("img", { class: "pic", src: imgUrl(meta.name, x), alt: "" }) : el("div", { class: "pic none" }, `Rejected: ${x.reason}`),
    el("span", { class: "cap" }, el("b", {}, x.subject), el("span", {}, `Reward ${num(x.reward, 2)}, round ${x.step}`)));
  async function update() {
    const { status: s, samples } = await api(`/api/auto/${encodeURIComponent(cur.run)}?after=${last}`);
    const r = s.rounds, now = r[r.length - 1], done = now ? now.n : 0;
    const what = s.state === "running" ? `Now ${s.phase}, ${s.detail}. ` : `${s.state}: ${s.detail}. `;
    state.textContent = what + `Goal: mean reward ${num(s.target, 2)} over a whole round, at most ${s.limit} rounds.`;
    facts.replaceChildren(fact("Round", now ? String(now.round) : "0"), fact("Pictures", `${done} of ${s.expected}`), fact("Valid", now ? pct(now.valid / Math.max(1, now.n)) : "none"), fact("Mean reward", now ? num(now.mean, 2) : "none"));
    body.replaceChildren(...r.map(x => el("tr", {}, [String(x.round), `${x.valid} of ${x.n}`, num(x.mean, 3), num(x.best, 2), pct(x.unique)].map(v => el("td", {}, v)))));
    stop.hidden = s.state !== "running";
    for (const x of samples) { feed.prepend(card(x)); last = x.id; }
    while (feed.children.length > 60) feed.lastChild.remove();
    return s.state === "running";
  }
  const running = await update();
  page(await head(el("div", { class: "panel glass" }, el("div", {}, el("label", { htmlFor: "loop" }, "Loop"), pick), facts)), state, stop,
    el("h2", {}, "Score by round"), el("div", { class: "scroll" }, el("table", {}, el("thead", {}, el("tr", {}, ["Round", "Valid", "Mean reward", "Best", "Different drawings"].map(t => el("th", {}, t)))), body)),
    el("p", {}, "The score is CLIP, not a person. A rising reward alone does not prove better painting. This is repeated SFT on the best samples, not RL."),
    el("h2", {}, "Newest pictures"), feed);
  const tick = async () => {
    if (!feed.isConnected) return;  // the user went to another page
    try { if (!await update()) return; } catch (e) { state.textContent = `Connection problem: ${e.message}`; }
    if (feed.isConnected) liveTimer = setTimeout(tick, 4000);
  };
  clearTimeout(liveTimer);
  if (running) liveTimer = setTimeout(tick, 4000);
}

const pages = { gallery, live, compare, try: tryIt, tests, references, rate, check: checkScorer };
async function route() {
  const key = location.hash.slice(1).split("?")[0], name = pages[key] ? key : "gallery";
  document.querySelectorAll("nav a").forEach(a => a.getAttribute("href") === "#" + name ? a.setAttribute("aria-current", "page") : a.removeAttribute("aria-current"));
  if (!view.firstChild) page(await hero(name, " ", ""), el("p", {}, "Loading."));
  try { await pages[name](); } catch (e) { page(await hero(name, "Something went wrong", ""), note(e.message)); }
  scrollTo(0, 0);
}
addEventListener("hashchange", route); route();
