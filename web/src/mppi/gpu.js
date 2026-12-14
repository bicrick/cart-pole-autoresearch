/**
 * WebGPU sample evaluator (same interface as pool.js):
 *   evaluate(goal, s0, U, n, seed) -> Promise<{samples: Float32Array[n*T], costs: Float32Array[n]}>
 * One compute dispatch generates and scores every sample; costs and samples are
 * read back for the (cheap) weighting on the CPU. Calls are serialized, and the
 * returned arrays are valid until the next call.
 */
import { WGSL, PRM_K, PRM_P, PRM_S0, PRM_LEN } from "./gpu-kernel.js";
import { nlinkKernel } from "./gpu-kernel-nlink.js";
import { toParams } from "./params.js";

const WG = 64;

/** The hand-written triple kernel, or the generated one for n-link specs. */
function kernelFor(spec) {
  if (spec.n_links) return nlinkKernel(spec.n_links);
  return { code: WGSL, K: PRM_K, P: PRM_P, S0: PRM_S0, LEN: PRM_LEN };
}

export async function createGpuEvaluator(spec) {
  if (!navigator.gpu) throw new Error("WebGPU unavailable");
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
  if (!adapter) throw new Error("no WebGPU adapter");
  const device = await adapter.requestDevice();
  const kernel = kernelFor(spec);
  const module = device.createShaderModule({ code: kernel.code });
  const info = await module.getCompilationInfo?.();
  const errors = info?.messages?.filter((m) => m.type === "error") ?? [];
  if (errors.length) throw new Error(`WGSL: ${errors.map((m) => `${m.lineNum}: ${m.message}`).join("; ")}`);
  const pipeline = await device.createComputePipelineAsync({ layout: "auto", compute: { module, entryPoint: "main" } });

  const goals = toParams(spec);
  const cfg = spec.mppi;
  const T = cfg.n_knots;
  const lim = 2 * spec.force_limit;
  const MAX_PRIOR_MODES = 8;
  const uniform = device.createBuffer({ size: 48, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  const prmBuf = device.createBuffer({ size: kernel.LEN * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
  const uBuf = device.createBuffer({ size: (1 + MAX_PRIOR_MODES) * T * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
  const prm = new Float32Array(kernel.LEN);
  const uF32 = new Float32Array((1 + MAX_PRIOR_MODES) * T);
  const cfgBytes = new ArrayBuffer(48);
  const cfgU32 = new Uint32Array(cfgBytes);
  const cfgF32 = new Float32Array(cfgBytes);

  // Bit-exact JS mirror of WGSL pcg/gauss in gpu-kernel.js so normal replans only
  // read back `costs` (n*4 B) instead of `samples` (n*T*4 B — ~40x less GPU->CPU copy).
  const TWO_PI = 6.28318530717959;
  function pcg(v) {
    const s = (Math.imul(v >>> 0, 747796405) + 2891336453) >>> 0;
    const shift = ((s >>> 28) + 4) >>> 0;
    const w = Math.imul((s >>> shift) ^ s, 277803737) >>> 0;
    return ((w >>> 22) ^ w) >>> 0;
  }
  function uni(h) {
    return ((h >>> 8) + 0.5) / 16777216.0;
  }
  function gauss(seedU32, i, t) {
    const h = pcg((seedU32 ^ pcg((i ^ pcg((t + 0x9e3779b9) >>> 0)) >>> 0)) >>> 0);
    const u1 = uni(h);
    const u2 = uni(pcg(h));
    return Math.sqrt(-2.0 * Math.log(u1)) * Math.cos(TWO_PI * u2);
  }
  const arScale = Math.sqrt(1.0 - cfg.noise_beta * cfg.noise_beta);

  let cap = 0;
  let samplesBuf, costsBuf, readSamples, readCosts, bindGroup;
  function ensure(n) {
    if (n <= cap) return;
    cap = Math.ceil(n / 1024) * 1024;
    [samplesBuf, costsBuf, readSamples, readCosts].forEach((b) => b?.destroy());
    const st = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
    samplesBuf = device.createBuffer({ size: cap * T * 4, usage: st });
    costsBuf = device.createBuffer({ size: cap * 4, usage: st });
    const rd = GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST;
    readSamples = device.createBuffer({ size: cap * T * 4, usage: rd });
    readCosts = device.createBuffer({ size: cap * 4, usage: rd });
    bindGroup = device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: uniform } },
        { binding: 1, resource: { buffer: prmBuf } },
        { binding: 2, resource: { buffer: uBuf } },
        { binding: 3, resource: { buffer: samplesBuf } },
        { binding: 4, resource: { buffer: costsBuf } },
      ],
    });
  }

  let outSamples = new Float32Array(0);
  let outCosts = new Float32Array(0);
  let queue = Promise.resolve();

  async function run(goal, s0, U, n, seed, plans, readBackSamples = true, opts = null) {
    ensure(n);
    const g = goals[goal];
    prm.set(g.p, 0);
    prm.set(g.K, kernel.K);
    prm.set(g.P, kernel.P);
    prm.set(s0, kernel.S0);
    for (let t = 0; t < T; t += 1) uF32[t] = U[t];
    const priorPlans = opts?.priorPlans ?? null;
    const priorModes = priorPlans ? Math.min(MAX_PRIOR_MODES, opts.priorModes | 0) : 0;
    const priorFrac = priorModes > 0 ? (opts?.priorFrac ?? 0.2) : 0;
    const sigmaScale = opts?.sigmaScale ?? 1.0;
    const sig = cfg.sigma * sigmaScale;
    const sigWide = cfg.sigma_wide * sigmaScale;
    const kPrior = priorModes > 0 ? Math.max(priorModes, Math.round(priorFrac * n)) : 0;
    const priorFrom = n - kPrior;
    const kBase = priorFrom;
    const wideFrom = kBase - Math.round(cfg.wide_frac * kBase);
    const priorSig = sig * (opts?.priorSigmaScale ?? 0.65);
    if (priorModes > 0) {
      uF32.set(priorPlans.subarray(0, priorModes * T), T);
    }
    device.queue.writeBuffer(prmBuf, 0, prm);
    device.queue.writeBuffer(uBuf, 0, uF32, 0, (1 + priorModes) * T);
    const seedU32 = seed >>> 0;
    cfgU32[0] = n;
    cfgU32[1] = T;
    cfgU32[2] = plans ? 1 : 0;
    cfgU32[3] = seedU32;
    cfgF32[4] = sig;
    cfgF32[5] = sigWide;
    cfgU32[6] = wideFrom;
    cfgF32[7] = cfg.noise_beta;
    cfgF32[8] = lim;
    cfgU32[9] = priorFrom;
    cfgU32[10] = priorModes;
    cfgF32[11] = priorSig;
    device.queue.writeBuffer(uniform, 0, cfgBytes);
    if (plans) device.queue.writeBuffer(samplesBuf, 0, Float32Array.from(plans));

    const enc = device.createCommandEncoder();
    const pass = enc.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bindGroup);
    pass.dispatchWorkgroups(Math.ceil(n / WG));
    pass.end();
    enc.copyBufferToBuffer(costsBuf, 0, readCosts, 0, n * 4);
    if (readBackSamples) enc.copyBufferToBuffer(samplesBuf, 0, readSamples, 0, n * T * 4);
    device.queue.submit([enc.finish()]);

    if (readBackSamples) {
      await Promise.all([readCosts.mapAsync(GPUMapMode.READ, 0, n * 4), readSamples.mapAsync(GPUMapMode.READ, 0, n * T * 4)]);
      if (outCosts.length < n) outCosts = new Float32Array(cap);
      if (outSamples.length < n * T) outSamples = new Float32Array(cap * T);
      const costs = outCosts.subarray(0, n);
      const samples = outSamples.subarray(0, n * T);
      costs.set(new Float32Array(readCosts.getMappedRange(0, n * 4)));
      samples.set(new Float32Array(readSamples.getMappedRange(0, n * T * 4)));
      readCosts.unmap();
      readSamples.unmap();
      return { samples, costs };
    }

    await readCosts.mapAsync(GPUMapMode.READ, 0, n * 4);
    if (outCosts.length < n) outCosts = new Float32Array(cap);
    const costs = outCosts.subarray(0, n);
    costs.set(new Float32Array(readCosts.getMappedRange(0, n * 4)));
    readCosts.unmap();
    const uSnap = Float32Array.from(uF32.subarray(0, (1 + priorModes) * T));
    const reconstruct = (i, out) => {
      if (i === 0) {
        for (let t = 0; t < T; t += 1) {
          const v = uSnap[t];
          out[t] = v < -lim ? -lim : v > lim ? lim : v;
        }
        return out;
      }
      if (priorModes > 0 && i >= priorFrom) {
        const rel = i - priorFrom;
        const baseOff = (1 + (rel % priorModes)) * T;
        if (rel < priorModes) {
          for (let t = 0; t < T; t += 1) {
            const v = uSnap[baseOff + t];
            out[t] = v < -lim ? -lim : v > lim ? lim : v;
          }
          return out;
        }
        let e = gauss(seedU32, i, 0);
        for (let t = 0; t < T; t += 1) {
          if (t > 0) e = cfg.noise_beta * e + arScale * gauss(seedU32, i, t);
          const v = uSnap[baseOff + t] + priorSig * e;
          out[t] = v < -lim ? -lim : v > lim ? lim : v;
        }
        return out;
      }
      const sScale = i >= wideFrom ? sigWide : sig;
      let e = gauss(seedU32, i, 0);
      for (let t = 0; t < T; t += 1) {
        if (t > 0) e = cfg.noise_beta * e + arScale * gauss(seedU32, i, t);
        const v = uSnap[t] + sScale * e;
        out[t] = v < -lim ? -lim : v > lim ? lim : v;
      }
      return out;
    };
    return { costs, reconstruct };
  }

  function serialized(fn) {
    const p = queue.then(fn, fn);
    queue = p.catch(() => {});
    return p;
  }

  return {
    size: 1,
    backend: "webgpu",
    adapter: adapter.info?.description || adapter.info?.vendor || "gpu",
    evaluate(goal, s0, U, n, seed) {
      return serialized(() => run(goal, s0, U, n, seed, null, true, null));
    },
    /** Fast path: read back costs only (40x less GPU->CPU copy) + reconstruct weighted samples on CPU. */
    evaluateCosts(goal, s0, U, n, seed, opts = null) {
      return serialized(() => run(goal, s0, U, n, seed, null, false, opts));
    },
    /** Score given plans (row-major [n, T]) from s0: parity tests. */
    score(goal, s0, plans, n) {
      return serialized(() => run(goal, s0, new Float32Array(T), n, 0, plans, true, null));
    },
    terminate() {
      device.destroy();
    },
  };
}
