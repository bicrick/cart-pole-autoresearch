import { loadPolicy } from "./policy.js";
import { createInput, createKeys } from "./input.js";
import { createCamera, draw } from "./render.js";
import { startLoop } from "./loop.js";
import { PLANTS, PLANT_ORDER, plantFromHash } from "./plants.js";
import { createPlantSwitch } from "./plant-switch.js";
import { applyEmbedTheme, bindTheme } from "./theme.js";
import { startRemoteLoop } from "./remote-loop.js";
import { loadMppiActor } from "./mppi/load.js";
import { runBench } from "./mppi/bench.js";
import { createReel, REEL_PLANT } from "./embed-reel.js";

const page = document.querySelector(".page");
const canvas = document.getElementById("stage");
const statusEl = document.getElementById("status");
const readoutEl = document.getElementById("readout");
const policyBtn = document.getElementById("policy-toggle");
const plantSwitchEl = document.getElementById("plant-switch");
const goalsNav = document.getElementById("goals");
const hintEl = document.querySelector(".hint");
const startEl = document.getElementById("start");
const captionEl = document.getElementById("embed-caption");
const ctx = canvas.getContext("2d");
const camera = createCamera();
const input = createInput(canvas, camera);

// The embed reel owns the plant, so a stale #hash in the host page cannot change it.
let plant = PLANTS[new URLSearchParams(window.location.search).has("embed") ? REEL_PLANT : plantFromHash()];
let currentGoal = plant.defaultGoal;
let policyOn = false;
let policyReady = false;
let started = false;
let loop = null;
let constants = plant.constants;
let activePolicy = null;

// The triple runs the MPPI teacher in the browser (Web Workers). With ?sim (or
// ?sim=ws://host:port) it instead renders the Python sim server
// (scripts/mppi-server.sh).
const params = new URLSearchParams(window.location.search);
const SIM_URL = params.has("sim") ? params.get("sim") || "ws://127.0.0.1:8765" : null;
// ?debug shows the engine line (backend, samples, fps, state) and status text.
const DEBUG = params.has("debug") || params.has("bench");
// ?embed=1 is the chromeless cut used inside the personal-site iframe.
// ?theme=light|dark selects the palette and does not touch localStorage.
const EMBED = params.has("embed");
// ?card=1 is the featured-tile cut. It follows the host theme, with a tinted paper.
const CARD = EMBED && params.has("card");
// ?layout=desktop keeps the wide controls inside a narrow iframe.
const DESKTOP = params.get("layout") === "desktop";
const THEME_MSG = "cart-pole-theme";
const TOUCH = window.matchMedia?.("(pointer: coarse)").matches ?? false;
// Plants with `autostart` switch the policy on this long after the controller loads.
const AUTOSTART_MS = 1200;
if (DEBUG) page.classList.add("is-debug");
if (DESKTOP) page.classList.add("is-desktop");
if (EMBED) {
  page.classList.add("is-embed");
  camera.embed = true;
}
if (CARD) document.documentElement.classList.add("is-card");
{
  const theme = params.get("theme");
  if (theme === "dark" || theme === "light") applyEmbedTheme(theme === "dark");
}

function isRemote(p) {
  return Boolean(p.serverCapable && SIM_URL);
}

function showBench(actor) {
  const pre = document.createElement("pre");
  pre.className = "bench";
  page.append(pre);
  runBench(actor, actor.spec, (text) => {
    pre.textContent = text;
  }).then((text) => {
    window.__benchResult = text;
  });
}

function currentActor() {
  return activePolicy;
}

/** Embed caption: which pendulum and which target the reel is showing. */
function updateCaption() {
  if (!captionEl) return;
  const key = `${plant.id}|${currentGoal}`;
  if (captionEl.dataset.key === key) return;
  captionEl.dataset.key = key;
  captionEl.replaceChildren(...field(plant.label, `target ${currentGoal}`));
}

function setGoal(goal) {
  if (!plant.goalIds.includes(goal)) return;
  currentGoal = goal;
  updateCaption();
  [...goalsNav.querySelectorAll("[data-goal]")].forEach((btn) => {
    const on = btn.dataset.goal === goal;
    btn.classList.toggle("is-active", on);
    btn.setAttribute("aria-pressed", on ? "true" : "false");
  });
  const slider = goalsNav.querySelector(".goal-slider");
  if (slider) {
    const idx = plant.goalIds.indexOf(goal);
    const max = Math.max(1, plant.goalIds.length - 1);
    slider.value = String(idx);
    slider.style.setProperty("--pct", `${(idx / max) * 100}%`);
    const countEl = goalsNav.querySelector(".goal-count");
    if (countEl) countEl.textContent = `${idx + 1}/${plant.goalIds.length}`;
    [...goalsNav.querySelectorAll(".link-toggle")].forEach((btn, i) => {
      const ch = goal[i] || "D";
      btn.textContent = ch;
      btn.classList.toggle("is-up", ch === "U");
      btn.setAttribute("aria-pressed", ch === "U" ? "true" : "false");
    });
  }
  if (isRemote(plant) || plant.mppiUrl) {
    policyReady = true;
    setPolicyOn(started);
  }
}

// Phones stack the goal grid in the footer (above state and hint) instead of the top bar.
const PHONE = window.matchMedia("(max-width: 760px)");
const navInner = document.querySelector(".nav-inner");
const barInner = document.querySelector(".bar-inner");

function placeGoals() {
  if (!DESKTOP && PHONE.matches) {
    if (goalsNav.parentElement !== barInner) barInner.prepend(goalsNav);
  } else if (goalsNav.parentElement !== navInner) {
    navInner.insertBefore(goalsNav, navInner.querySelector(".meta"));
  }
}

function renderGoalButtons() {
  goalsNav.replaceChildren();
  // For high link counts (5+ links = 32/64+ states), use per-link U/D toggles + a state slider.
  if (plant.goalIds.length > 16) {
    const wrap = document.createElement("div");
    wrap.className = "goal-picker";

    const pills = document.createElement("div");
    pills.className = "link-toggles";
    const nLinks = plant.goalIds[0].length;
    for (let i = 0; i < nLinks; i += 1) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "link-toggle";
      btn.title = `Toggle link ${i + 1} (U/D)`;
      btn.addEventListener("click", () => {
        begin();
        const chars = currentGoal.split("");
        chars[i] = chars[i] === "U" ? "D" : "U";
        setGoal(chars.join(""));
      });
      pills.append(btn);
    }

    const sliderBox = document.createElement("div");
    sliderBox.className = "goal-slider-box";

    const prevBtn = document.createElement("button");
    prevBtn.type = "button";
    prevBtn.className = "goal-nudge";
    prevBtn.textContent = "‹";
    prevBtn.title = "Previous equilibrium";
    prevBtn.addEventListener("click", () => {
      begin();
      cycleGoal(-1);
    });

    const slider = document.createElement("input");
    slider.type = "range";
    slider.className = "goal-slider";
    slider.min = "0";
    slider.max = String(plant.goalIds.length - 1);
    slider.step = "1";
    slider.setAttribute("aria-label", "Target equilibrium");
    slider.addEventListener("input", () => {
      begin();
      const idx = Number(slider.value);
      if (plant.goalIds[idx]) setGoal(plant.goalIds[idx]);
    });

    const nextBtn = document.createElement("button");
    nextBtn.type = "button";
    nextBtn.className = "goal-nudge";
    nextBtn.textContent = "›";
    nextBtn.title = "Next equilibrium";
    nextBtn.addEventListener("click", () => {
      begin();
      cycleGoal(1);
    });

    sliderBox.append(prevBtn, slider, nextBtn);

    const countEl = document.createElement("span");
    countEl.className = "goal-count";

    wrap.append(pills, sliderBox, countEl);
    goalsNav.append(wrap);
    setGoal(currentGoal);
    return;
  }

  plant.goalIds.forEach((id, i) => {
    if (i) {
      const dot = document.createElement("span");
      dot.className = "dot";
      dot.setAttribute("aria-hidden", "true");
      dot.textContent = "·";
      goalsNav.append(dot);
    }
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "text-btn";
    btn.dataset.goal = id;
    btn.textContent = id;
    btn.setAttribute("aria-pressed", "false");
    btn.addEventListener("click", () => {
      begin();
      setGoal(id);
    });
    goalsNav.append(btn);
  });
  setGoal(currentGoal);
}

function setPolicyOn(on) {
  policyOn = Boolean(on) && policyReady;
  if (!policyBtn) return;
  policyBtn.textContent = policyOn ? "controller on" : policyReady ? "controller off" : "no controller";
  policyBtn.classList.toggle("is-active", policyOn);
  policyBtn.disabled = !policyReady;
}

function cycleGoal(dir = 1) {
  const n = plant.goalIds.length;
  if (!n) return;
  const i = plant.goalIds.indexOf(currentGoal);
  setGoal(plant.goalIds[(i + dir + n) % n]);
}

/** Status text is engine detail (debug only) unless `alert` (loading, offline, errors). */
function setStatus(text, alert = false) {
  if (!statusEl) return;
  statusEl.textContent = text;
  statusEl.classList.toggle("is-alert", alert);
}

function begin() {
  if (started) return;
  started = true;
  page.classList.add("is-started");
  setPolicyOn(true);
}

function fmt(n, digits = 2) {
  const v = Number.isFinite(n) ? n : 0;
  return (v >= 0 ? "+" : "") + v.toFixed(digits);
}

function field(label, value) {
  const k = document.createElement("span");
  k.className = "k";
  k.textContent = label;
  const v = document.createElement("span");
  v.className = "v";
  v.textContent = value;
  return [k, v];
}

function updateReadout(state, force, goalId) {
  if (!readoutEl) return;
  const hit = plant.atGoal(state, goalId);
  if (!DEBUG) {
    const state = !policyOn ? "controller off" : hit ? "at goal" : "seeking";
    const key = `${goalId}|${state}`;
    if (readoutEl.dataset.key !== key) {
      readoutEl.dataset.key = key;
      readoutEl.replaceChildren(...field("target", goalId), ...field("state", state));
    }
    return;
  }
  delete readoutEl.dataset.key;
  const parts = [
    goalId,
    hit ? "at goal" : "seeking",
    `x ${fmt(state.x)}`,
  ];
  for (let i = 1; state[`th${i}`] != null; i += 1) parts.push(`θ${i} ${fmt(state[`th${i}`])}`);
  parts.push(`u ${fmt(force, 1)} N`);
  if (loop?.stats && (isRemote(plant) || plant.mppiUrl)) {
    const { rt, ms, samples, fps, stall, prior } = loop.stats();
    if (samples) parts.push(`mppi ${samples}${prior ? " + prior" : ""}`);
    parts.push(`${Math.round((rt ?? 0) * 100)}% speed · ${(ms ?? 0).toFixed(0)} ms/plan`);
    if (fps) parts.push(`${Math.round(fps)} fps${stall > 0.005 ? ` · ${Math.round(stall * 100)}% waits` : ""}`);
  }
  readoutEl.textContent = parts.join("  ·  ");
}

const plantSwitch = plantSwitchEl
  ? createPlantSwitch(plantSwitchEl, {
      ids: PLANT_ORDER,
      labelOf: (id) => PLANTS[id].label,
      onSelect: (id, dir) => switchPlant(id, dir),
    })
  : null;

function applyPlantChrome(dir = 1) {
  document.title = plant.label;
  plantSwitch?.set(plant.id, dir);
  page.dataset.plant = plant.id;
  updateCaption();
  if (hintEl) hintEl.textContent = TOUCH ? plant.touchHint ?? plant.hint : plant.hint;
  if (startEl) startEl.textContent = TOUCH ? "tap to start" : "click to start";
  if (window.location.hash.replace("#", "") !== plant.id) {
    history.replaceState(null, "", `#${plant.id}`);
  }
}

async function loadPlantPolicy(next) {
  if (next.mppiUrl) {
    try {
      const actor = await loadMppiActor(next.mppiUrl, next.step);
      const { backend, workers } = actor.stats();
      setStatus(backend === "workers" ? `mppi · ${workers} workers` : `mppi · ${backend}`);
      if (params.has("bench")) showBench(actor);
      if (DEBUG) window.__mppi = actor;
      return { nextPolicy: actor, nextConstants: { ...next.constants }, ready: true };
    } catch (err) {
      console.warn(err);
      setStatus("controller failed to load", true);
      return { nextPolicy: null, nextConstants: { ...next.constants }, ready: false };
    }
  }
  let nextPolicy = null;
  let nextConstants = { ...next.constants };
  let ready = false;
  try {
    nextPolicy = await loadPolicy(next.policyUrl);
    nextConstants = { ...next.constants, ...(nextPolicy.spec.physics || {}) };
    const dim = nextPolicy.spec.obs_dim ?? nextConstants.obsDim;
    ready = dim === next.obsDim;
    if (!ready) {
      setStatus(`policy obs_dim=${dim}`);
      nextPolicy = null;
    } else {
      const hidden = nextPolicy.spec.hidden ?? nextConstants.hidden;
      setStatus(`${hidden}d mlp · ${next.id}`);
    }
  } catch (err) {
    console.warn(err);
    setStatus("physics only", true);
    nextPolicy = null;
    ready = false;
  }
  return { nextPolicy, nextConstants, ready };
}

const reel = EMBED ? createReel() : null;
let reelAt = performance.now();
let reelBusy = false;

async function advanceReel(next) {
  if (next.plant) {
    reelBusy = true;
    await switchPlant(next.plant, 1);
    reelBusy = false;
  } else {
    setGoal(next.goal);
  }
}

function onPlantFrame({ state, tips, pointer, force, goalId, policyOn: driving, visual }) {
  if (reel && started && loop) {
    const now = performance.now();
    // A hidden tab pauses frames; clamp so coming back does not skip a target.
    const dt = Math.min(100, now - reelAt);
    reelAt = now;
    if (!reelBusy) {
      const next = reel.tick(dt, plant.atGoal(state, goalId));
      if (next) advanceReel(next);
    }
  }
  draw(canvas, ctx, state, tips, camera, pointer, constants, goalId, driving, visual, plant.ghostTips);
  const now = performance.now();
  if (now - hudAt > 80) {
    hudAt = now;
    updateReadout(state, force, goalId);
  }
}

function startPlantLoop(nextPolicy, nextConstants) {
  if (loop) loop.stop();
  constants = nextConstants;
  activePolicy = nextPolicy;
  if (isRemote(plant)) {
    loop = startRemoteLoop({
      url: SIM_URL,
      plant,
      input,
      constants,
      getGoal: () => currentGoal,
      getPolicyOn: () => policyOn,
      getStarted: () => started,
      getManualForce: () => keys.manualForce(constants.forceLimit ?? 40),
      onFrame: onPlantFrame,
      onStatus: (text) => setStatus(text, /offline|connecting/.test(text)),
    });
    return;
  }
  loop = startLoop({
    plant,
    input,
    policy: nextPolicy,
    getPolicy: currentActor,
    constants,
    getGoal: () => currentGoal,
    getPolicyOn: () => policyOn,
    getStarted: () => started,
    getManualForce: () => (started ? keys.manualForce(constants.forceLimit ?? 20) : 0),
    initialState: plant.initialState || plant.hanging,
    onFrame: onPlantFrame,
  });
}

async function switchPlant(id, dir = 1) {
  const next = PLANTS[id];
  if (!next || next.id === plant.id) return;
  plant = next;
  currentGoal = plant.defaultGoal;
  applyPlantChrome(dir);
  renderGoalButtons();
  setStatus("loading", true);
  if (isRemote(plant)) {
    startPlantLoop(null, { ...plant.constants });
    return;
  }
  const { nextPolicy, nextConstants, ready } = await loadPlantPolicy(plant);
  policyReady = ready;
  setPolicyOn(started && ready);
  startPlantLoop(nextPolicy, nextConstants);
}

const keys = createKeys({
  onGoal: (goal) => {
    if (started) setGoal(goal);
  },
  onTogglePolicy: () => {
    if (started) setPolicyOn(!policyOn);
  },
  onCycleGoal: (shift = false) => {
    if (started) cycleGoal(shift ? -1 : 1);
    if (document.activeElement?.blur) document.activeElement.blur();
  },
  getGoals: () => plant.goalIds,
});

let hudAt = 0;

async function boot() {
  placeGoals();
  PHONE.addEventListener("change", placeGoals);
  applyPlantChrome();
  renderGoalButtons();
  if (isRemote(plant)) {
    setPolicyOn(false);
    startPlantLoop(null, { ...plant.constants });
  } else {
    const { nextPolicy, nextConstants, ready } = await loadPlantPolicy(plant);
    policyReady = ready;
    setPolicyOn(false);
    startPlantLoop(nextPolicy, nextConstants);
    if (ready && plant.autostart && !params.has("bench")) setTimeout(begin, EMBED ? 400 : AUTOSTART_MS);
  }

  if (EMBED) {
    window.addEventListener("message", (event) => {
      const data = event.data;
      if (!data || data.type !== THEME_MSG) return;
      if (data.theme !== "dark" && data.theme !== "light") return;
      applyEmbedTheme(data.theme === "dark");
    });
  }

  const themeBtn = document.getElementById("theme-toggle");
  if (themeBtn && !EMBED) bindTheme(themeBtn);

  if (policyBtn) {
    policyBtn.addEventListener("click", () => setPolicyOn(!policyOn));
  }
  window.addEventListener("hashchange", () => {
    if (EMBED) return;
    const id = plantFromHash();
    const dir = Math.sign(PLANT_ORDER.indexOf(id) - PLANT_ORDER.indexOf(plant.id)) || 1;
    if (id !== plant.id) switchPlant(id, dir);
  });

  canvas.addEventListener("pointerdown", begin);
  window.addEventListener("keydown", (event) => {
    if (event.metaKey || event.ctrlKey || event.altKey) return;
    begin();
  });
}

boot();
