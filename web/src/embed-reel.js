/**
 * Show reel for the chromeless ?embed=1 cut. The embed stays on the double
 * pendulum and rolls through its four equilibria without stopping: each target
 * is held, then the pendulum moves to the next one from wherever it is. The
 * order flips one link per move (UU, UD, DD, DU, back to UU). Every scene has a
 * time limit so a missed swing never stalls the loop.
 *
 *   createReel() -> { plant, goal, tick(dt, atGoal) }
 *
 * `tick` returns null, or { goal } when the reel moves on. `plant` is only set
 * when the plant changes, which a single-plant reel never does.
 */
export const REEL = [
  { plant: "double", goals: ["UU", "UD", "DD", "DU"] },
];

/** The plant the embed opens on, whatever the URL hash says. */
export const REEL_PLANT = REEL[0].plant;

const HOLD_MS = 1600;
const LIMIT_MS = 12000;

export function createReel() {
  let scene = 0;
  let step = 0;
  let held = 0;
  let elapsed = 0;

  function advance() {
    held = 0;
    elapsed = 0;
    const from = REEL[scene];
    if (step + 1 < from.goals.length) {
      step += 1;
      return { goal: from.goals[step] };
    }
    scene = (scene + 1) % REEL.length;
    step = 0;
    const to = REEL[scene];
    return to.plant === from.plant ? { goal: to.goals[0] } : { plant: to.plant, goal: to.goals[0] };
  }

  return {
    get plant() {
      return REEL[scene].plant;
    },
    get goal() {
      return REEL[scene].goals[step];
    },
    tick(dt, atGoal) {
      elapsed += dt;
      held = atGoal ? held + dt : 0;
      if (held > HOLD_MS || elapsed > LIMIT_MS) return advance();
      return null;
    },
  };
}
