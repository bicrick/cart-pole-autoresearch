/**
 * Zero-allocation browser inference for Best-of-M Neural Proposal Priors
 * (exported by `train/mppi/nlink/prior.py export-json`).
 *
 * Runs once per replan (<0.15 ms in JS) to predict M diverse candidate knot
 * plans `mu_plans[M * T]` directly from the current state, which WebGPU MPPI
 * perturbs and scores using exact register-resident Cholesky physics.
 */

function silu(x) {
  return x / (1 + Math.exp(-x));
}

export function createPriorRunner(spec) {
  const n = spec.n_links;
  const T = spec.n_knots;
  const M = spec.n_modes;
  const H = spec.hidden;
  const scaleOut = 1.5 * spec.force_limit;
  const inDim = 2 + 3 * n;
  const targets = new Float32Array(n);
  for (let i = 0; i < n; i += 1) targets[i] = spec.goal[i] === "U" ? 0 : Math.PI;

  // Flatten weights into contiguous Float32Arrays for cache-friendly matmuls.
  const layers = spec.layers.map((L) => {
    const rows = L.w.length;
    const cols = L.w[0].length;
    const w = new Float32Array(rows * cols);
    for (let r = 0; r < rows; r += 1) {
      const row = L.w[r];
      const off = r * cols;
      for (let c = 0; c < cols; c += 1) w[off + c] = row[c];
    }
    return { rows, cols, w, b: Float32Array.from(L.b) };
  });

  const obs = new Float32Array(inDim);
  const h1 = new Float32Array(H);
  const h2 = new Float32Array(H);
  const out = new Float32Array(M * T);

  function matvec(layer, inp, dst, act) {
    const { rows, cols, w, b } = layer;
    for (let r = 0; r < rows; r += 1) {
      let sum = b[r];
      const off = r * cols;
      for (let c = 0; c < cols; c += 1) sum += w[off + c] * inp[c];
      dst[r] = act ? act(sum) : sum;
    }
  }

  return {
    nModes: M,
    nKnots: T,
    /** Predict M candidate knot plans into reusable Float32Array[M * T]. */
    predict(s0) {
      obs[0] = s0[0] / 2.4;
      obs[1] = s0[1] / 10.0;
      for (let i = 0; i < n; i += 1) {
        const th = s0[2 + 2 * i] - targets[i];
        obs[2 + i] = Math.cos(th);
        obs[2 + n + i] = Math.sin(th);
        obs[2 + 2 * n + i] = s0[3 + 2 * i] / 20.0;
      }
      matvec(layers[0], obs, h1, silu);
      matvec(layers[1], h1, h2, silu);
      matvec(layers[2], h2, out, null);
      for (let i = 0; i < out.length; i += 1) out[i] = Math.tanh(out[i]) * scaleOut;
      return out;
    },
  };
}

const cache = new Map();

/** Lazy-load a per-(plant, goal) proposal prior if one exists in /mppi/priors/. */
export async function loadPrior(plantId, goalId) {
  const key = `${plantId}-${goalId}`;
  if (cache.has(key)) return cache.get(key);
  const p = fetch(`/mppi/priors/${key}.json`)
    .then((r) => (r.ok && (r.headers.get("content-type") || "").includes("json") ? r.json() : null))
    .then((spec) => (spec && spec.layers ? createPriorRunner(spec) : null))
    .catch(() => null);
  cache.set(key, p);
  return p;
}
