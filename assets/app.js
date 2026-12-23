/* Race Rewind: the screens around the 3D replay.

   One loop: freeze the race at a decision, ask, then run on. The page never works out
   a result itself. It asks Python (moments.py) one question at a time by setting
   `want`, and the answer comes back as `data.reply` with the same id. */

const PAGE = /*PAGE*/ "";          // assets/replay3d.html, filled in by app.py

export default function ({ parentElement, data, setStateValue }) {
  const el = parentElement.querySelector(".rr");
  el.app ??= start(el, data.boot);
  el.app.update(data.reply, (want) => setStateValue("want", want));
}

function start(el, boot) {
  const $ = (s, e = el) => e.querySelector(s), $$ = (s, e = el) => [...e.querySelectorAll(s)];
  const LONG = { S: "softs", M: "mediums", H: "hards", I: "intermediates", W: "wets", "?": "unknown tyres" };
  const CAP = { S: "Softs", M: "Mediums", H: "Hards", I: "Inters", W: "Wets", "?": "" };
  const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
  const tyre = (c) => `<span class="ty ${c == "?" ? "X" : c}" aria-hidden="true">${c}</span>`;
  const aged = (age, c) => (age <= 1 ? `new ${LONG[c]}` : `${age}-lap-old ${LONG[c]}`);

  let R = null;                    // the replay's controls, once its page has loaded
  let call = null;                 // { race, driver, start, question } being played
  let info = null, run = null;     // the real race, and yours
  let past = [], lap = 0;          // your stops so far, and the lap being decided
  let edit = null;                 // the pit wall: { plan, sel }
  let turn = 0, timer = 0;         // drops answers that arrive after you moved on

  /* ── Asking Python ─────────────────────────────────────────────────────── */
  const kept = new Map();
  let queue = [], open = null, send = null, seq = 0;

  function get(kind, spec, urgent = true) {
    const key = JSON.stringify([kind, spec]);
    if (kept.has(key)) {
      const i = queue.findIndex((q) => q.key == key);
      if (urgent && i > 0) queue.unshift(...queue.splice(i, 1));
      return kept.get(key);
    }
    const answer = new Promise((ok, no) => {
      const job = { id: `${Date.now()}-${++seq}`, key, want: { kind, ...spec }, ok, no };
      urgent ? queue.unshift(job) : queue.push(job);
    });
    kept.set(key, answer);
    answer.catch(() => kept.delete(key));
    next();
    return answer;
  }
  function next() {
    if (open || !send || !queue.length) return;
    open = queue.shift();
    open.slow = setTimeout(() => ($("#busy").hidden = false), 700);
    open.dead = setTimeout(() => settle({ error: "The app stopped answering. Check that it is still running, then reload this page." }), 25000);
    send({ id: open.id, ...open.want });
  }
  function settle(reply) {
    const job = open;
    open = null;
    clearTimeout(job.slow); clearTimeout(job.dead);
    $("#busy").hidden = true;
    reply.error ? job.no(new Error(reply.error)) : job.ok(reply.value);
    next();
  }
  function update(reply, sender) {
    send = sender;
    if (open && reply?.id == open.id) settle(reply); else next();
  }
  const fail = (e) => { $("#msg span").textContent = e.message; $("#msg").hidden = false; };
  const doing = (f) => async (...a) => { $("#msg").hidden = true; try { return await f(...a); } catch (e) { fail(e); } };
  const mine = (more) => ({ race: call.race, driver: call.driver, ...more });

  /* ── Moving between screens ────────────────────────────────────────────── */
  function show(view) {
    clearInterval(timer);
    $("#wall").inert = false;
    el.dataset.v = view;
    $("#stage").hidden = view == "wall";
    $("#dock").hidden = view != "ask";
    $("#result").hidden = view != "result";
    $("#wall").hidden = view != "wall";
    if (view != "result") el.scrollTo(0, 0);
  }
  function nav(...items) {
    $("#top nav").replaceChildren(...items.map(([text, f, go]) => {
      const b = document.createElement("button");
      b.className = "b sm" + (go ? " go" : ""); b.textContent = text; b.onclick = doing(f);
      return b;
    }));
  }
  const slow = (L) => [4, 5, 6, 7].includes(info.status[L]);
  const flag = (L) => ({ 4: "the safety car is out", 5: "the race is stopped", 6: "the virtual safety car is on",
    7: "the virtual safety car is ending" })[info.status[L]];
  const stopsText = (plan) => plan.map(([L, c]) => `lap ${L} for ${LONG[c]}`).join(", then ");
  const crumb = (plan) => ($("#crumb").textContent = `${info.name}, ${info.place}. ` + (plan.length ? `Pit on ${stopsText(plan)}` : "Staying out"));
  const home = () => begin(boot.famous[0]);

  function outline(p) {
    const x = p.map((q) => q[0]), y = p.map((q) => -q[1]);
    const a = Math.min(...x), b = Math.max(...x), c = Math.min(...y), d = Math.max(...y), s = Math.min(48 / (b - a), 34 / (d - c));
    return "M" + p.map((q) => ((q[0] - (a + b) / 2) * s + 26).toFixed(1) + " " + ((-q[1] - (c + d) / 2) * s + 19).toFixed(1)).join("L") + "z";
  }
  function calls() {
    $("#calls").innerHTML = boot.famous.map((c, i) => `<button data-i="${i}" aria-pressed="${c.race == call.race && c.driver == call.driver}"><svg viewBox="0 0 52 38" aria-hidden="true"><path d="${outline(c.track)}"/></svg><span><b>${c.place}</b><span>${c.name}, lap ${c.start}</span></span></button>`).join("")
      + "<button><span><b>Any other race</b><span>Pick the driver and the laps</span></span></button>";
    for (const b of $("#calls").children) b.onclick = doing(() => (b.dataset.i ? begin(boot.famous[b.dataset.i]) : wall()));
  }

  /* ── 1. Freeze and ask ─────────────────────────────────────────────────── */
  async function begin(c) {
    const me = ++turn;
    const spec = { race: c.race, driver: c.driver };
    const [i, r] = await Promise.all([get("race", spec), get("run", { ...spec, start: c.start, plan: [] })]);
    if (me != turn) return;
    call = { ...spec, start: r.start, question: c.question };
    info = i; run = r; past = []; edit = null;
    R.load(r.replay); R.hero(true); R.at(R.startOf(r.start) + 1);
    ask(r.start);
    for (const f of boot.famous) {            // have the other calls ready
      get("race", { race: f.race, driver: f.driver }, false).catch(() => {});
      get("run", { race: f.race, driver: f.driver, start: f.start, plan: [] }, false).catch(() => {});
    }
  }

  function ask(L) {
    lap = L;
    show("ask"); calls();
    R.hero(true);
    $("#crumb").textContent = "Change one pit stop. Watch the race again.";
    nav(["How it works", () => $("#how").showModal()]);
    const a = run.asks[L], first = L == call.start && !past.length, i = a.order.findIndex((q) => q[1] == info.name);
    const lead = a.pos == 1, by = a.order[lead ? i + 1 : i - 1];
    $("#ask h1").innerHTML = first && call.question ? call.question.replace(". ", ".<br>")
      : `Lap ${L}${slow(L) ? ", still slow".slice(0, slow(L - 1) ? undefined : 0) : slow(L - 1) ? ", racing again" : ""}.<br>Do you pit?`;
    const gap = by && Math.abs(by[2]) < 1 ? "less than a second" : by && `${Math.abs(by[2]).toFixed(0)}s`;
    $("#ask p").textContent = (first ? `${info.place}, lap ${L} of ${info.n}. You are ${info.name}, ` : "You are ")
      + `${lead ? "leading" : "running P" + a.pos} on ${aged(a.age, a.tyre)}.`
      + (by ? ` ${by[1]} is ${gap} ${lead ? "behind you" : "ahead"} on ${aged(by[4], by[3])}.` : "")
      + (slow(L) ? ` ${flag(L)[0].toUpperCase() + flag(L).slice(1)}.` : "");

    const options = [...info.options[L]].sort((x, y) => "SMH".indexOf(x) - "SMH".indexOf(y));
    const cost = info.cost.toFixed(0);
    $("#pick").style.setProperty("--n", options.length || 1);
    $("#pick").innerHTML = `<div class="lbl">${!options.length ? "The field is on wet-weather tyres, so dry tyres aren't offered on this lap."
      : slow(L) ? `A stop costs about ${info.slowcost.toFixed(0)}s now, ${cost}s at racing speed` : `A stop costs about ${cost}s`}</div>`
      + options.map((c) => `<button data-c="${c}">${tyre(c)}<span>${CAP[c]}</span></button>`).join("")
      + '<button class="stay" data-k="1">Stay out</button>'
      + (first && call.question ? "" : '<div class="more"><button data-k="5">Stay out 5 laps</button><button data-k="99">Stay out to the end</button></div>');
    for (const b of $$("#pick [data-c]")) b.onclick = doing(() => {
      const plan = [...past, [L, b.dataset.c]];
      return go(call.start, [...plan, ...later(plan.length, L)], true);
    });
    for (const b of $$("#pick [data-k]")) b.onclick = doing(() => stay(+b.dataset.k));
  }

  /* Your stop replaces the team's next one. Their later stops stay, as a real plan would. */
  const later = (made, L) => info.stops.filter((s) => s[0] >= call.start).slice(made).filter((s) => s[0] > L + 5);

  function stay(laps) {
    let n = lap + 1;                          // ask again early if conditions change
    while (n - lap < laps && n <= info.n - 2 && info.status[n] == info.status[lap]) n++;
    if (laps > 50 || n > info.n - 2) return go(call.start, past, true);
    runTo(n, laps > 1 ? 30 : 12);
  }
  function runTo(n, speed) {
    turn++;
    show("run"); crumb(past); nav();
    R.hero(false); R.speed(speed);
    R.until(R.startOf(n) + 1, () => ask(n));
  }

  /* ── 2. Run on ─────────────────────────────────────────────────────────── */
  async function go(from, plan, live) {
    const me = ++turn;
    const r = await get("run", mine({ start: from, plan }));
    if (me != turn) return;
    if (from != call.start) call = mine({ start: from });
    run = r;
    live ? R.swap(r.replay) : R.load(r.replay);
    show("run"); crumb(r.plan);
    R.hero(false); R.speed(4); R.play(true);
    nav([r.plan.length ? "Pit again" : "Pit now", again], ["Skip to the result", () => { R.end(); result(); }, 1]);
    timer = setInterval(() => R.done() && result(), 300);
    get("grid", mine({ start: from, plan }), false).catch(() => {});       // ready before the flag
  }
  async function again() {
    const n = Math.max(call.start, R.lap() + 1);
    if (n > info.n - 2) throw new Error("There are not enough laps left for another stop.");
    const speed = R.lap() < call.start - 1 ? 30 : 12, me = ++turn;
    clearInterval(timer);
    R.play(false);
    past = run.plan.filter((s) => s[0] < n);
    const r = await get("run", mine({ start: call.start, plan: past }));
    if (me != turn) return;
    run = r;
    R.swap(r.replay);
    runTo(n, speed);
  }

  /* ── 3. The result ─────────────────────────────────────────────────────── */
  function evidence() {
    const { control, test, same } = run, out = [];
    if (run.dsq) return ["No doubt about this one", [[1, "Using two types of tyre is a fixed rule, so this doesn't depend on the simulator."]]];
    out.push(info.out ? [0, `The real ${info.name} retired on lap ${info.out}, so there is no real finish to check this against.`]
      : control == info.fin ? [1, `With the real team's stops, the simulator gives P${control}. That matches the real race.`]
      : [0, `With the real team's stops, the simulator gives P${control}, but the real result was P${info.fin}. So this isn't proof.`]);
    if (!same && test) {
      const [c, need, most, who] = test, laps = `${need} lap${need == 1 ? "" : "s"}`;
      out.push(!most ? [0, `Nobody used ${LONG[c]} in this race, so ${laps} on them is a guess.`]
        : need > most ? [0, `Your ${LONG[c]} must last ${laps}. The longest anyone managed here was ${most}.`]
        : [1, `Your ${LONG[c]} must last ${laps}. ${who} ran a set for ${most} here.`]);
    }
    if (info.wet) out.push([0, "Part of this race was wet, and the simulator is less reliable on a drying track."]);
    const good = out.filter((x) => x[0]).length;
    const title = same ? (good == out.length ? "The simulator gets this race right" : "The simulator is less sure of this race")
      : good == out.length ? "Strong evidence" : good ? "A rough guide only" : "Mostly a guess";
    return [title, out];
  }

  function result() {
    show("result"); crumb(run.plan);
    const f = run.fin, real = info.fin, closer = info.gap != null && !run.same ? info.gap - run.gap : 0, [title, checks] = evidence();
    const head = run.dsq ? "Disqualified" : info.out ? `You finish P${f}` : f == real ? `You finish P${f}, same as the real race` : `You finish P${f}, not P${real}`;
    const lead = [
      run.dsq && "A dry race needs two types of tyre, and you only used one.",
      info.out && `The real ${info.name} retired on lap ${info.out}. Your race carries on.`,
      !run.dsq && Math.abs(closer) >= 0.1 && `You are ${Math.abs(closer).toFixed(1)}s ${closer > 0 ? "closer to" : "further from"} the winner.`,
      run.same ? "You made the same calls as the team, so nothing changed." : run.why.join(" "),
    ].filter(Boolean).join(" ");
    const k = boot.famous.findIndex((c) => c.race == call.race && c.driver == call.driver), then = boot.famous[(k + 1) % boot.famous.length];
    const TICK = '<path d="M3 10.5l4.6 4.7L17 5.4" fill="none" stroke="#f4f6f7" stroke-width="2.6"/>';
    const WARN = '<path d="M10 2l9 16H1z" fill="none" stroke="#ffb224" stroke-width="2"/><path d="M10 8v4.6M10 14.4v1.8" stroke="#ffb224" stroke-width="2"/>';
    $("#result").innerHTML = `<h2>${head}</h2><p class="lead">${lead}</p>
      <div class="two"><div><h3>Your race and the real one</h3><div class="key"><span><i></i>You</span><span class="r"><i></i>Real ${info.name}</span></div>
        <svg id="fig" role="img" aria-label="Position on each lap, you and the real ${info.name}"></svg></div>
      <div id="sure"><h3>${title}</h3><ul>${checks.map(([ok, t]) => `<li><svg viewBox="0 0 20 20" aria-hidden="true">${ok ? TICK : WARN}</svg>${t}</li>`).join("")}</ul></div></div>
      <div class="sec" id="better"><h3>Was there a better lap to pit?</h3><p>Trying every lap…</p></div>
      <details><summary>Full finishing order</summary><ol id="fin">${run.order.map(([p, n]) => {
        const was = info.order.find((o) => o[1] == n);
        return `<li class="${n == info.name ? "me" : ""}"><span>P${p}</span><span>${n}</span><span>${was ? (was[0] == p ? "" : `was P${was[0]}`) : "was out"}</span></li>`;
      }).join("")}</ol></details>
      <div class="acts"><button class="b go" id="nxt">Next call: ${then.name}, ${then.place}</button><button class="b" id="chg">Change this call</button><button class="b" id="agn">Watch again</button></div>`;
    nav(["Change the call", wall], ["Back to the start", home]);
    $("#nxt").onclick = doing(() => begin(then));
    $("#chg").onclick = doing(wall);
    $("#agn").onclick = doing(() => go(run.start, run.plan));
    figure();
    better().catch((e) => { if ($("#better p")) $("#better p").textContent = e.message; });
    el.scrollTo({ top: $("#result").offsetTop - 56, behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth" });
  }

  async function better() {
    const r = run, g = await get("grid", mine({ start: r.start, plan: r.plan })), box = $("#better");
    if (r != run || !box) return;
    const all = Object.keys(g.fin), types = ["S", "M", "H"].filter((c) => all.some((q) => q.endsWith(c)));
    if (!types.length) return box.remove();
    const at = (L, c) => g.fin[L + c], [own, ownTyre] = r.plan[0] ?? [];
    const best = (c) => Math.min(...g.laps.map((L) => at(L, c)).filter((p) => p > 0));
    const c = types.includes(ownTyre) && best(ownTyre) < 99 ? ownTyre : types.reduce((a, b) => (best(b) < best(a) ? b : a));
    const laps = g.laps.filter((L) => at(L, c) != null), top = best(c), i = laps.findIndex((L) => at(L, c) == top);
    let j = i;
    while (at(laps[j + 1], c) == top) j++;
    const after = laps[j + 1], a = laps[i], b = laps[j];
    const say = i == 0 && !after ? `every lap here gives P${top}.`
      : `${a == b ? `lap ${a} gives` : b == a + 1 ? `laps ${a} and ${b} give` : `laps ${a} to ${b} give`} P${top}.`
        + (after ? ` Wait until lap ${after} and you ${at(after, c) < 0 ? "are disqualified" : `finish P${at(after, c)}`}.` : "");
    const ref = info.out ? r.control : info.fin;
    const cell = (L, x) => {
      const p = at(L, x);
      if (p == null) return "<td></td>";
      const up = p < 0 ? -1 : ref - p, k = Math.min(100, 30 + up * 24);
      return `<td><button data-l="${L}" data-c="${x}" class="${up > 0 ? "up" : up < 0 ? "dn" : ""}${own == L && ownTyre == x ? " on" : ""}" style="--k:${k}%;--t:${k > 50 ? "#06202a" : "#e9fbff"}" aria-label="Lap ${L}, ${LONG[x]}: ${p < 0 ? "disqualified" : "P" + p}">${p < 0 ? "DSQ" : "P" + p}</button></td>`;
    };
    box.innerHTML = `<h3>Was there a better lap to pit?</h3><p>On ${LONG[c]}, ${say} Pick any box to watch that race.${g.later.length ? ` Your later stop${g.later.length > 1 ? "s stay" : " stays"} the same.` : ""}</p>
      <div class="scroll"><table id="map"><thead><tr><th scope="col">Pit on lap</th>${g.laps.map((L) => `<th scope="col">${L}</th>`).join("")}</tr></thead>
      <tbody>${types.map((x) => `<tr><th scope="row"><span class="in">${tyre(x)}${CAP[x]}</span></th>${g.laps.map((L) => cell(L, x)).join("")}</tr>`).join("")}</tbody></table></div>
      <p class="note">${info.out ? `Blue beats P${ref}, where the simulator puts ${info.name} with the real team's stops.` : `Blue beats the real P${ref}.`} Grey matches it. Amber is worse.${Object.values(g.fin).includes(-1) ? " DSQ means disqualified for using only one type of tyre." : ""}</p>`;
    for (const q of $$("[data-l]", box)) q.onclick = doing(() => go(Math.min(r.start, +q.dataset.l), [[+q.dataset.l, q.dataset.c], ...g.later]));
  }

  /* Position on each lap, with the tyres underneath on the same lap scale. */
  function figure() {
    const s = $("#fig"), w = s?.clientWidth;
    if (!w) return;
    const B = run.first, N = info.n, yours = run.pos, theirs = info.pos.slice(B), all = [...yours, ...theirs].filter(Boolean);
    const lo = Math.min(...all), hi = Math.max(...all), rh = clamp(250 / (hi - lo + 1), 20, 38), x0 = 42;
    const X = (L) => x0 + (L - B) / (N - B) * (w - x0 - 14), Y = (p) => 24 + (p - lo) * rh, yb = Y(hi) + 22, H = yb + 90;
    s.setAttribute("viewBox", `0 0 ${w} ${H}`); s.style.height = H + "px";
    let o = "";
    for (let L = B; L <= N; L++) if (slow(L)) {
      let e = L; while (e < N && slow(e + 1)) e++;
      const from = X(Math.max(B, L - 1));
      o += `<rect x="${from}" y="0" width="${X(e) - from}" height="${yb}" fill="#ffb224" opacity=".13"/>`;
      if (X(e) - from > 74) o += `<text x="${from + 6}" y="14" style="fill:#ffcf7a">Slow laps</text>`;
      L = e;
    }
    for (let p = lo; p <= hi; p++) o += `<line x1="${x0}" x2="${w - 10}" y1="${Y(p)}" y2="${Y(p)}" stroke="#2a3037"/><text x="${x0 - 10}" y="${Y(p) + 4}" text-anchor="end">P${p}</text>`;
    const line = (a) => { let q = "", was = 0; a.forEach((p, i) => { if (!p) return; q += q ? `H${X(B + i).toFixed(1)}` + (p != was ? `V${Y(p)}` : "") : `M${X(B + i).toFixed(1)} ${Y(p)}`; was = p; }); return q; };
    o += `<path d="${line(yours)}" fill="none" stroke="#38d3ff" stroke-width="4.5" stroke-linejoin="round"/><path d="${line(theirs)}" fill="none" stroke="#fff" stroke-width="2.5" stroke-dasharray="6 5"/>`;
    const used = [];
    const note = (L, p, text) => {
      const x = X(L) - 7, x1 = x - text.length * 7.4;
      if (x1 < x0 + 4 || used.some((u) => u[0] == p && x1 < u[1] + 6)) return;
      used.push([p, x]);
      o += `<text x="${x}" y="${Y(p) + 15}" text-anchor="end" class="tag">${text}</text>`;
    };
    for (const e of run.replay.story) {
      const m = e.who == "real" && e.text.match(/^(\w+) passes the real/), p = theirs[e.lap - B];
      if (m && p) note(e.lap, p, `${m[1]}, lap ${e.lap}`);
    }
    if (info.out >= B && theirs[info.out - B]) {
      const x = X(info.out), y = Y(theirs[info.out - B]);
      o += `<circle cx="${x}" cy="${y}" r="5" fill="#fff"/><text x="${x + 10}" y="${y + 18}" class="tag">Out, lap ${info.out}</text>`;
    }
    const bar = (stints, y, name) => stints.map(([a, b, c]) => {
      const q = Math.max(a - 1, B), z = Math.min(b, N), W = X(z) - X(q);
      return z <= q ? "" : `<rect x="${X(q)}" y="${y}" width="${Math.max(0, W - 3)}" height="26" rx="4" fill="var(--${c},#8d96a0)"/>` + (W > 70 ? `<text x="${X(q) + 9}" y="${y + 18}" style="fill:#101316;font-weight:700">${CAP[c] ?? ""}</text>` : "");
    }).join("") + `<text x="${x0 - 10}" y="${y + 18}" text-anchor="end">${name}</text>`;
    o += bar(run.stints, yb, "You") + bar(info.stints, yb + 32, "Real");
    const step = (N - B) / (w - x0) * 60 > 5 ? 10 : 5;
    for (let L = Math.ceil(B / step) * step; L <= N; L += step) o += `<text x="${X(L)}" y="${yb + 80}" text-anchor="middle">${L}</text>`;
    s.innerHTML = o + `<text x="${x0 - 10}" y="${yb + 80}" text-anchor="end">Lap</text>`;
  }

  /* ── The pit wall: set every stop yourself ─────────────────────────────── */
  const copy = (plan) => plan.map((s) => [...s]);
  const change = (plan) => {                  // the first lap where you leave the real race
    const has = (a, s) => a.some((q) => q[0] == s[0] && q[1] == s[1]);
    const d = [...plan.filter((s) => !has(info.stops, s)), ...info.stops.filter((s) => !has(plan, s))].map((s) => s[0]);
    return d.length ? Math.min(...d) : null;
  };
  function preview(plan) {
    const from = change(plan);
    if (from == null) return info.stints;
    const out = info.stints.filter((s) => s[0] < from).map((s) => [...s]);
    for (const [L, c] of plan.filter((s) => s[0] >= from)) { out[out.length - 1][1] = L; out.push([L + 1, info.n, c]); }
    out[out.length - 1][1] = info.n;
    return out;
  }

  async function choose(race, driver) {
    const me = ++turn;
    $("#wall").inert = true;                  // so nothing can run for the last driver
    const i = await get("race", { race, driver }).finally(() => { if (me == turn) { $("#wall").inert = false; draw(); } });
    if (me != turn) return;
    info = i; run = null;
    call = { race, driver: i.driver, start: 2 };
    edit = { plan: copy(i.stops), sel: Math.max(0, i.stops.length - 1) };
    draw();
  }
  function wall() {
    turn++;
    R.play(false);
    if (el.dataset.v == "result" && run) {    // start from what you just ran
      const before = info.stops.filter((s) => s[0] < run.start);
      edit = { plan: [...copy(before), ...copy(run.plan)], sel: clamp(before.length, 0, Math.max(0, before.length + run.plan.length - 1)) };
    } else edit ??= { plan: copy(info.stops), sel: Math.max(0, info.stops.length - 1) };
    show("wall");
    $("#crumb").textContent = "";
    nav(["Back to the start", home]);
    draw();
  }

  function draw() {
    const n = info.n, pc = (L) => L / n * 100 + "%", old = $("#who select:focus")?.id;
    const pick = (id, label, items, now) => `<select id="${id}" aria-label="${label}">${items.map(([v, t]) => `<option value="${v}"${v == now ? " selected" : ""}>${t}</option>`).join("")}</select>`;
    const seg = (stints) => stints.map(([a, b, c]) => `<i class="${c == "?" ? "X" : c}" style="left:${pc(a - 1)};width:${pc(b - a + 1)}">${CAP[c]}</i>`).join("");
    let zones = "", rail = "";
    for (let L = 1; L <= n; L++) if (slow(L)) {
      let q = L; while (q < n && slow(q + 1)) q++;
      zones += `<span style="left:${pc(L - 1)};width:${pc(q - L + 1)}" title="Laps ${L} to ${q}">${q - L > 4 ? "Slow laps" : ""}</span>`; L = q;
    }
    for (let L = 10; L <= n; L += 10) rail += `<span style="left:${pc(L)}">${L}</span>`;
    $("#wall").innerHTML = `<h1 id="who">You are ${pick("wd", "Driver", info.drivers, info.driver)} in ${pick("wr", "Race", boot.races, info.race)}</h1>
      <div id="strips"><span></span><div id="zones">${zones}</div><span class="d">Real</span><div class="strip">${seg(info.stints)}</div>
        <b id="you">You</b><div id="edit"><div class="strip" id="ms"></div><div id="knobs"></div>${edit.plan.map((s, i) => `<input type="range" min="2" max="${n - 2}" value="${s[0]}" data-i="${i}" aria-label="Lap of stop ${i + 1}" style="left:calc(${pc(2)} - 17px);width:calc(${pc(n - 4)} + 34px)">`).join("")}</div>
        <span class="d">Lap</span><div id="rail">${rail}</div></div>
      <div class="wall2"><div><h3 id="what"></h3><div class="tyres"></div><p id="cost" class="d"></p>
        <div class="small"><button class="b sm" id="add">Add a stop</button><button class="b sm" id="cut">Remove this stop</button></div>
        <div class="acts" style="margin-top:30px!important"><button class="b go" id="run">Run the race</button><button class="b" id="each">Ask me every lap instead</button></div></div>
        <div><h3 id="nh"></h3><table id="near"></table></div></div>`;
    if (old) $("#" + old)?.focus();
    $("#wr").onchange = doing((e) => choose(e.target.value, null));
    $("#wd").onchange = doing((e) => choose(info.race, e.target.value));
    for (const q of $$("#edit input")) {
      q.oninput = () => {
        const i = +q.dataset.i, p = edit.plan;
        p[i][0] = clamp(+q.value, i ? p[i - 1][0] + 2 : 2, i < p.length - 1 ? p[i + 1][0] - 2 : n - 2);
        q.value = p[i][0]; edit.sel = i; paint();
      };
      q.onpointerdown = q.onfocus = () => { edit.sel = +q.dataset.i; paint(); };
      q.onblur = () => $(".knob.focus")?.classList.remove("focus");   // no redraw: it would eat the click
    }
    $("#add").onclick = () => {               // in the middle of your longest stint
      const all = [0, ...edit.plan.map((s) => s[0]), n];
      let k = 0;
      for (let i = 1; i < all.length - 1; i++) if (all[i + 1] - all[i] > all[k + 1] - all[k]) k = i;
      let L = Math.round((all[k] + all[k + 1]) / 2);
      if (change(edit.plan) == null) L = Math.min(L, info.last);     // while the real car was still running
      L = clamp(L, all[k] + 2, n - 2);
      const before = k ? edit.plan[k - 1][1] : info.stints[0][2];
      edit.plan.splice(k, 0, [L, ["S", "M", "H"].find((c) => c != before && (info.options[L] || "SMH").includes(c)) ?? "M"]);
      edit.sel = k; draw();
    };
    $("#cut").onclick = () => { edit.plan.splice(edit.sel, 1); edit.sel = clamp(edit.sel, 0, Math.max(0, edit.plan.length - 1)); draw(); };
    $("#run").onclick = doing(() => {
      const from = change(edit.plan) ?? info.stops[0]?.[0] ?? 2;
      if (from > info.last + 1) throw new Error(`The real ${info.name} retired on lap ${info.last}. Change something before then.`);
      call.start = from; call.question = null;
      return go(from, edit.plan.filter((s) => s[0] >= from));
    });
    $("#each").onclick = doing(() => {
      const L = edit.plan[edit.sel]?.[0] ?? Math.round(n / 2);
      return begin({ race: info.race, driver: info.driver, start: clamp(L, 2, Math.min(info.last, n - 2)) });
    });
    paint();
  }
  function paint() {
    if (!edit || !$("#ms")) return;
    const n = info.n, pc = (L) => L / n * 100 + "%", s = edit.plan[edit.sel], at = el.getRootNode().activeElement;
    $("#ms").innerHTML = preview(edit.plan).map(([a, b, c]) => `<i class="${c == "?" ? "X" : c}" style="left:${pc(a - 1)};width:${pc(b - a + 1)}">${CAP[c]}</i>`).join("");
    $("#knobs").innerHTML = edit.plan.map(([L], i) => {
      const on = i == edit.sel, near = !on && Math.abs(L - s[0]) < n * 0.11;
      return `<div class="knob${on ? " on" : ""}${at?.dataset?.i == i && at.matches(":focus-visible") ? " focus" : ""}" style="left:${pc(L)}">${near ? "" : `<b>${on ? "Pit lap " : ""}${L}</b>`}</div>`;
    }).join("");
    $("#cut").hidden = !s; $("#add").hidden = edit.plan.length >= 6;
    $("#what").textContent = s ? (edit.plan.length > 1 ? "Drag a white marker, then pick its tyres" : "Drag the white marker, then pick tyres") : "No stops yet";
    $(".tyres").innerHTML = s ? [..."SMHIW"].filter((c) => (info.options[s[0]] || "SMH").includes(c) || c == s[1]).map((c) => `<button data-c="${c}" aria-pressed="${c == s[1]}">${tyre(c)}${CAP[c]}</button>`).join("") : "";
    for (const b of $$(".tyres button")) b.onclick = () => { s[1] = b.dataset.c; paint(); $(`.tyres [data-c=${s[1]}]`).focus(); };
    const wet = s && !info.options[s[0]];
    $("#cost").textContent = !s ? "A dry race needs at least one stop, because you must use two types of tyre."
      : (slow(s[0]) ? `On lap ${s[0]} ${flag(s[0])}, so a stop costs about ${info.slowcost.toFixed(0)}s instead of ${info.cost.toFixed(0)}s.` : `On lap ${s[0]} everyone is at racing speed, so a stop costs about ${info.cost.toFixed(0)}s.`)
        + (wet ? " The field is on wet-weather tyres here, so dry tyres are a gamble." : "");
    const rows = s && info.around[s[0]];
    $("#nh").textContent = !s ? "" : rows ? `Around you after lap ${s[0] - 1} of the real race` : `The real ${info.name} was out by lap ${s[0]}`;
    $("#near").innerHTML = (rows || []).map(([p, name, g, c, age]) => {
      const me = name == info.name;
      return `<tr class="${me ? "me" : ""}"><td>P${p}</td><td>${me ? "You" : name}</td><td>${me ? "" : Math.abs(g).toFixed(1) + "s " + (g < 0 ? "ahead" : "behind")}</td><td><span class="in">${tyre(c)}${age} lap${age == 1 ? "" : "s"}</span></td></tr>`;
    }).join("");
  }

  /* ── Start ─────────────────────────────────────────────────────────────── */
  $("#logo").onclick = doing(home);
  $("#how .b").onclick = () => $("#how").close();
  $("#msg .b").onclick = () => ($("#msg").hidden = true);
  new ResizeObserver(() => !$("#result").hidden && figure()).observe(el);
  // Streamlit renames the browser tab for a moment on every answer. Put the name back.
  new MutationObserver(() => document.title != "Race Rewind" && (document.title = "Race Rewind"))
    .observe(document.querySelector("title"), { childList: true });
  const frame = $("#race");
  frame.onload = () => { R = frame.contentWindow.replay; doing(home)(); };
  frame.srcdoc = PAGE;
  return { update };
}
