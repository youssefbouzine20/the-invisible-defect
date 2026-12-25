// Imported only on a Bottle lab run. Everything is served by the Space.
import * as ort from "./runtime/ort.wasm.min.mjs";

ort.env.wasm.numThreads = 1;
ort.env.wasm.wasmPaths = new URL("./runtime/", import.meta.url).href;

const size = 224;
const pixels = size * size;
const sessions = new Map();

async function getSession(name) {
  if (!sessions.has(name)) {
    const url = new URL("./models/" + name + ".onnx", import.meta.url);
    const session = await ort.InferenceSession.create(url.href, { executionProviders: ["wasm"] });
    sessions.set(name, session);
  }
  return sessions.get(name);
}

// Match the widening triangular filter used by Pillow's bilinear downsampling.
// Bound the filter at each edge, normalize, and round to bytes after each pass.
function weights(n) {
  const scale = n / size, support = Math.max(1, scale);
  return Array.from({ length: size }, (_, i) => {
    const center = (i + 0.5) * scale;
    const start = Math.max(0, Math.floor(center - support + 0.5));
    const end = Math.min(n, Math.floor(center + support + 0.5));
    const coeff = [];
    let sum = 0;
    for (let x = start; x < end; x++) {
      const w = Math.max(0, 1 - Math.abs(x + 0.5 - center) / support);
      coeff.push(w);
      sum += w;
    }
    return { start, coeff: coeff.map(w => Math.round(w * 4194304 / sum)) };
  });
}

function resize(rgba, width, height) {
  const xs = weights(width), ys = weights(height);
  const buffer = new Uint8Array(size * height * 3);
  const input = new Float32Array(3 * pixels);
  const rounded = v => Math.min(255, Math.floor((v + 2097152) / 4194304));
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < size; x++) {
      const { start, coeff } = xs[x];
      for (let channel = 0; channel < 3; channel++) {
        let sum = 0, j = 4 * (y * width + start) + channel;
        for (const w of coeff) {
          sum += w * rgba[j];
          j += 4;
        }
        buffer[(y * size + x) * 3 + channel] = rounded(sum);
      }
    }
  }
  for (let y = 0; y < size; y++) {
    const { start, coeff } = ys[y];
    for (let x = 0; x < size; x++) {
      for (let channel = 0; channel < 3; channel++) {
        let sum = 0, j = (start * size + x) * 3 + channel;
        for (const w of coeff) {
          sum += w * buffer[j];
          j += size * 3;
        }
        input[channel * pixels + y * size + x] = rounded(sum) / 255;
      }
    }
  }
  return new ort.Tensor("float32", input, [1, 3, size, size]);
}

async function decode(blob) {
  const image = await createImageBitmap(blob, { colorSpaceConversion: "none" });
  try {
    const { width, height } = image;
    if (width * height > 12000000 || Math.max(width, height) > 16384)
      throw new RangeError("Image exceeds the browser canvas limits.");
    const canvas = document.createElement("canvas");
    canvas.width = width;
    canvas.height = height;
    const ctx = canvas.getContext("2d", { willReadFrequently: true });
    ctx.drawImage(image, 0, 0);
    return resize(ctx.getImageData(0, 0, width, height).data, width, height);
  } finally {
    image.close();
  }
}

function paint(values, lut) {
  const canvas = document.createElement("canvas");
  canvas.width = canvas.height = size;
  const ctx = canvas.getContext("2d");
  const img = ctx.createImageData(size, size);
  let min = Infinity, max = -Infinity;
  for (const v of values) {
    min = Math.min(min, v);
    max = Math.max(max, v);
  }
  if (values.length !== pixels || !Number.isFinite(max - min))
    throw new Error("Invalid reconstruction map");
  const span = max - min || 1;
  for (let i = 0; i < pixels; i++) {
    const color = lut[Math.round(255 * (values[i] - min) / span)];
    img.data.set(color, i * 4);
    img.data[i * 4 + 3] = 255;
  }
  ctx.putImageData(img, 0, 0);
  return canvas.toDataURL();
}

export async function predict(blob, pair, lut) {
  const image = await decode(blob);
  const results = {};
  for (const name of ["CAE-16", "CAE-8"]) {
    const session = await getSession(name);
    const { score, heatmap } = await session.run({ image });
    const value = score.data[0], cutoff = pair[name].cutoff;
    if (!Number.isFinite(value) || !Number.isFinite(cutoff)) throw new Error("Invalid score");
    results[name] = { score: value, cutoff, alert: value > cutoff, map: paint(heatmap.data, lut) };
  }
  return results;
}
