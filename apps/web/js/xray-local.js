const N_QUBITS = 4;
const Q_LAYERS = 2;
const INPUT_SIZE = 224;
const IMAGENET_MEAN = [0.485, 0.456, 0.406];
const IMAGENET_STD = [0.229, 0.224, 0.225];
const CLASS_NAMES = [
  "KL-0 (Normal)",
  "KL-1 (Doubtful)",
  "KL-2 (Mild)",
  "KL-3 (Moderate)",
  "KL-4 (Severe)"
];

function softmaxNorm(arr){
  const s = arr.reduce((a,b)=>a+b, 0);
  return arr.map(v => v / s);
}

function applyRy(state, n, wire, theta){
  const c = Math.cos(theta / 2);
  const s = Math.sin(theta / 2);
  const bit = 1 << (n - 1 - wire);
  const out = new Array(state.length);
  for(let i=0;i<state.length;i++){
    if(i & bit) continue;
    const j = i | bit;
    const a = state[i], b = state[j];
    out[i] = [c*a[0] - s*b[0], c*a[1] - s*b[1]];
    out[j] = [s*a[0] + c*b[0], s*a[1] + c*b[1]];
  }
  for(let i=0;i<state.length;i++){
    if(out[i] === undefined) out[i] = state[i];
  }
  return out;
}

function applyCnot(state, n, control, target){
  const cbit = 1 << (n - 1 - control);
  const tbit = 1 << (n - 1 - target);
  const out = new Array(state.length);
  for(let i=0;i<state.length;i++){
    if(i & cbit) out[i ^ tbit] = state[i];
    else out[i] = state[i];
  }
  return out;
}

function expvalZ(state, n, wire){
  const bit = 1 << (n - 1 - wire);
  let acc = 0;
  for(let i=0;i<state.length;i++){
    const p = state[i][0]*state[i][0] + state[i][1]*state[i][1];
    acc += (i & bit) ? -p : p;
  }
  return acc;
}

function quantumFeatures(angles, weights){
  let state = Array.from({length: 1 << N_QUBITS}, ()=> [0, 0]);
  state[0] = [1, 0];
  for(let i=0;i<N_QUBITS;i++) state = applyRy(state, N_QUBITS, i, angles[i]);
  for(let layer=0; layer<Q_LAYERS; layer++){
    for(let i=0;i<N_QUBITS;i++) state = applyCnot(state, N_QUBITS, i, (i + 1) % N_QUBITS);
    for(let i=0;i<N_QUBITS;i++) state = applyRy(state, N_QUBITS, i, weights[layer][i]);
  }
  return Array.from({length: N_QUBITS}, (_, i)=> expvalZ(state, N_QUBITS, i));
}

function getQuantumState(features4){
  const thetas = features4.map(v => v * Math.PI / 2);
  const qubits = thetas.map(th => [Math.cos(th / 2), Math.sin(th / 2)]);
  let states = qubits[0].slice();
  for(let i=1;i<N_QUBITS;i++){
    const next = [];
    for(let a=0;a<states.length;a++){
      next.push(states[a] * qubits[i][0], states[a] * qubits[i][1]);
    }
    states = next;
  }
  return states;
}

function sigmoidPredict(decision, a, b){
  const f = decision * a + b;
  if(f >= 0){
    const e = Math.exp(-f);
    return e / (1 + e);
  }
  return 1 / (1 + Math.exp(f));
}

function multiclassProbability(r){
  const k = r.length;
  const p = Array(k).fill(1 / k);
  const Q = Array.from({length:k}, ()=> Array(k).fill(0));
  for(let t=0;t<k;t++){
    for(let j=0;j<t;j++){
      Q[t][t] += r[j][t] * r[j][t];
      Q[t][j] = Q[j][t];
    }
    for(let j=t+1;j<k;j++){
      Q[t][t] += r[j][t] * r[j][t];
      Q[t][j] = -r[j][t] * r[t][j];
    }
  }
  const maxIter = Math.max(100, k);
  const eps = 0.005 / k;
  const Qp = Array(k).fill(0);
  for(let iter=0; iter<maxIter; iter++){
    let pQp = 0;
    for(let t=0;t<k;t++){
      Qp[t] = 0;
      for(let j=0;j<k;j++) Qp[t] += Q[t][j] * p[j];
      pQp += p[t] * Qp[t];
    }
    let maxErr = 0;
    for(let t=0;t<k;t++) maxErr = Math.max(maxErr, Math.abs(Qp[t] - pQp));
    if(maxErr < eps) break;
    for(let t=0;t<k;t++){
      const diff = (-Qp[t] + pQp) / Q[t][t];
      p[t] += diff;
      pQp = (pQp + diff * (diff * Q[t][t] + 2 * Qp[t])) / (1 + diff) / (1 + diff);
      for(let j=0;j<k;j++){
        Qp[j] = (Qp[j] + diff * Q[j][t]) / (1 + diff);
        p[j] /= (1 + diff);
      }
    }
  }
  return p;
}

function binarySvcProba(kRow, est){
  let dec = est.intercept;
  const support = est.support;
  const dual = est.dual_coef;
  for(let i=0;i<support.length;i++) dec += dual[i] * kRow[support[i]];
  const sRaw = sigmoidPredict(-dec, est.probA, est.probB);
  const s = Math.min(Math.max(sRaw, 1e-7), 1 - 1e-7);
  return multiclassProbability([[0, s], [1 - s, 0]]);
}

function labToRgb(L, a, b){
  const fy = (L + 16) / 116;
  const fx = a / 500 + fy;
  const fz = fy - b / 200;
  const finv = t => {
    const t3 = t * t * t;
    return t3 > 0.008856 ? t3 : (t - 16 / 116) / 7.787;
  };
  const x = 0.95047 * finv(fx);
  const y = finv(fy);
  const z = 1.08883 * finv(fz);
  let R =  3.2406 * x - 1.5372 * y - 0.4986 * z;
  let G = -0.9689 * x + 1.8758 * y + 0.0415 * z;
  let B =  0.0557 * x - 0.2040 * y + 1.0570 * z;
  const gamma = v => v > 0.0031308 ? 1.055 * Math.pow(v, 1 / 2.4) - 0.055 : 12.92 * v;
  R = gamma(R); G = gamma(G); B = gamma(B);
  return [
    Math.max(0, Math.min(255, Math.round(R * 255))),
    Math.max(0, Math.min(255, Math.round(G * 255))),
    Math.max(0, Math.min(255, Math.round(B * 255)))
  ];
}

function rgbToLab(r, g, b){
  let R = r / 255, G = g / 255, B = b / 255;
  const lin = v => v > 0.04045 ? Math.pow((v + 0.055) / 1.055, 2.4) : v / 12.92;
  R = lin(R); G = lin(G); B = lin(B);
  const x = (0.412453 * R + 0.357580 * G + 0.180423 * B) / 0.95047;
  const y =  0.212671 * R + 0.715160 * G + 0.072169 * B;
  const z = (0.019334 * R + 0.119193 * G + 0.950227 * B) / 1.08883;
  const f = t => t > 0.008856 ? Math.cbrt(t) : (7.787 * t + 16 / 116);
  const fx = f(x), fy = f(y), fz = f(z);
  return [116 * fy - 16, 500 * (fx - fy), 200 * (fy - fz)];
}

function applyCLAHE(channel, width, height, clipLimit, tilesX, tilesY){
  const histSize = 256;
  const tileW = Math.max(1, Math.floor(width / tilesX));
  const tileH = Math.max(1, Math.floor(height / tilesY));
  tilesX = Math.max(1, Math.floor(width / tileW));
  tilesY = Math.max(1, Math.floor(height / tileH));
  let clip = Math.floor(clipLimit * tileW * tileH / histSize);
  if(clip < 1) clip = 1;
  const luts = [];
  for(let ty=0; ty<tilesY; ty++){
    luts[ty] = [];
    for(let tx=0; tx<tilesX; tx++){
      const x0 = tx * tileW;
      const y0 = ty * tileH;
      const x1 = tx === tilesX - 1 ? width : x0 + tileW;
      const y1 = ty === tilesY - 1 ? height : y0 + tileH;
      const hist = new Array(histSize).fill(0);
      for(let y=y0; y<y1; y++){
        for(let x=x0; x<x1; x++) hist[channel[y * width + x]]++;
      }
      const pixels = (x1 - x0) * (y1 - y0);
      let clipped = 0;
      for(let i=0;i<histSize;i++){
        if(hist[i] > clip){
          clipped += hist[i] - clip;
          hist[i] = clip;
        }
      }
      const redist = Math.floor(clipped / histSize);
      let residual = clipped - redist * histSize;
      for(let i=0;i<histSize;i++) hist[i] += redist;
      for(let i=0; residual>0; i=(i+1)%histSize, residual--) hist[i]++;
      const lut = new Array(histSize);
      let cdf = 0;
      const scale = 255 / pixels;
      for(let i=0;i<histSize;i++){
        cdf += hist[i];
        lut[i] = Math.max(0, Math.min(255, Math.round(cdf * scale)));
      }
      luts[ty][tx] = lut;
    }
  }
  const out = new Uint8Array(channel.length);
  for(let y=0; y<height; y++){
    const ty = Math.min(tilesY - 1, y / tileH);
    const ty0 = Math.min(tilesY - 1, Math.max(0, Math.floor(ty - 0.5)));
    const ty1 = Math.min(tilesY - 1, ty0 + 1);
    const yFrac = tilesY === 1 ? 0 : (y + 0.5) / tileH - 0.5 - ty0;
    for(let x=0; x<width; x++){
      const tx = Math.min(tilesX - 1, x / tileW);
      const tx0 = Math.min(tilesX - 1, Math.max(0, Math.floor(tx - 0.5)));
      const tx1 = Math.min(tilesX - 1, tx0 + 1);
      const xFrac = tilesX === 1 ? 0 : (x + 0.5) / tileW - 0.5 - tx0;
      const v = channel[y * width + x];
      const a = luts[ty0][tx0][v];
      const b = luts[ty0][tx1][v];
      const c = luts[ty1][tx0][v];
      const d = luts[ty1][tx1][v];
      const top = a * (1 - xFrac) + b * xFrac;
      const bot = c * (1 - xFrac) + d * xFrac;
      out[y * width + x] = Math.max(0, Math.min(255, Math.round(top * (1 - yFrac) + bot * yFrac)));
    }
  }
  return out;
}

function claheRgb(data, width, height, clipLimit){
  const n = width * height;
  const L = new Uint8Array(n);
  const aCh = new Float32Array(n);
  const bCh = new Float32Array(n);
  for(let i=0, p=0; i<n; i++, p+=4){
    const lab = rgbToLab(data[p], data[p+1], data[p+2]);
    L[i] = Math.max(0, Math.min(255, Math.round(lab[0] * 255 / 100)));
    aCh[i] = lab[1];
    bCh[i] = lab[2];
  }
  const Lc = applyCLAHE(L, width, height, clipLimit, 8, 8);
  const out = new Uint8ClampedArray(data.length);
  for(let i=0, p=0; i<n; i++, p+=4){
    const rgb = labToRgb(Lc[i] * 100 / 255, aCh[i], bCh[i]);
    out[p] = rgb[0]; out[p+1] = rgb[1]; out[p+2] = rgb[2]; out[p+3] = 255;
  }
  return out;
}

function imageToRgb224(img){
  const src = document.createElement("canvas");
  src.width = img.naturalWidth || img.width;
  src.height = img.naturalHeight || img.height;
  const sctx = src.getContext("2d", { willReadFrequently: true });
  sctx.drawImage(img, 0, 0);
  const srcData = sctx.getImageData(0, 0, src.width, src.height);
  const enhanced = claheRgb(srcData.data, src.width, src.height, 2.0);
  const tmp = document.createElement("canvas");
  tmp.width = src.width;
  tmp.height = src.height;
  tmp.getContext("2d").putImageData(new ImageData(enhanced, src.width, src.height), 0, 0);
  const dst = document.createElement("canvas");
  dst.width = INPUT_SIZE;
  dst.height = INPUT_SIZE;
  dst.getContext("2d").drawImage(tmp, 0, 0, INPUT_SIZE, INPUT_SIZE);
  return dst.getContext("2d").getImageData(0, 0, INPUT_SIZE, INPUT_SIZE).data;
}

function toNchwTensor(rgba){
  const size = INPUT_SIZE * INPUT_SIZE;
  const arr = new Float32Array(3 * size);
  for(let i=0;i<size;i++){
    const r = rgba[i*4] / 255;
    const g = rgba[i*4+1] / 255;
    const b = rgba[i*4+2] / 255;
    arr[i] = (r - IMAGENET_MEAN[0]) / IMAGENET_STD[0];
    arr[size + i] = (g - IMAGENET_MEAN[1]) / IMAGENET_STD[1];
    arr[2*size + i] = (b - IMAGENET_MEAN[2]) / IMAGENET_STD[2];
  }
  return arr;
}

const XrayLocal = {
  ready: false,
  _session: null,
  _cfg: null,
  _supportStates: null,

  async load(){
    if(this.ready) return true;
    if(!window.ort) throw new Error("ORT_MISSING");
    window.ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.21.0/dist/";
    const [session, cfg] = await Promise.all([
      window.ort.InferenceSession.create("models/xray_hqnn_features.onnx", {
        executionProviders: ["wasm"]
      }),
      fetch("models/xray_qsvm.json").then(r=>{
        if(!r.ok) throw new Error("MODEL_NOT_CONNECTED");
        return r.json();
      })
    ]);
    this._session = session;
    this._cfg = cfg;
    this._supportStates = cfg.support_vectors_quantum.map(getQuantumState);
    this.ready = true;
    return true;
  },

  _kernelRow(qVec){
    const test = getQuantumState(qVec);
    const row = new Float64Array(this._supportStates.length);
    for(let i=0;i<this._supportStates.length;i++){
      const sv = this._supportStates[i];
      let dot = 0;
      for(let j=0;j<test.length;j++) dot += test[j] * sv[j];
      row[i] = dot * dot;
    }
    return row;
  },

  async predictFromImage(imgEl){
    await this.load();
    if(!(imgEl.naturalWidth || imgEl.width)) throw new Error("PREDICT_FAILED");
    const rgba = imageToRgb224(imgEl);
    const nchw = toNchwTensor(rgba);
    const input = new window.ort.Tensor("float32", nchw, [1, 3, INPUT_SIZE, INPUT_SIZE]);
    const out = await this._session.run({ input });
    const angles = Array.from(out.angles.data);
    const qIn = angles.map(v => v * Math.PI / 2);
    const qVec = quantumFeatures(qIn, this._cfg.q_weights);
    const kRow = this._kernelRow(qVec);
    const estimators = this._cfg.estimators;
    const decisions = estimators.map(est=>{
      let dec = est.intercept;
      for(let i=0;i<est.support.length;i++) dec += est.dual_coef[i] * kRow[est.support[i]];
      return dec;
    });
    let pred = 0;
    for(let i=1;i<decisions.length;i++) if(decisions[i] > decisions[pred]) pred = i;
    const pos = estimators.map(est => binarySvcProba(kRow, est)[1]);
    const probs = softmaxNorm(pos.map(p => Math.min(Math.max(p, 1e-15), 1)));
    const oaProbability = probs[2] + probs[3] + probs[4];
    return {
      probability: oaProbability,
      klGrade: pred,
      confidence: probs[pred],
      gradeLabel: (this._cfg.class_names && this._cfg.class_names[pred]) || CLASS_NAMES[pred]
    };
  }
};

window.XrayLocal = XrayLocal;
