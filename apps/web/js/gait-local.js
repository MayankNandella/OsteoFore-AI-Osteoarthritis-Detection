import {
  FilesetResolver,
  PoseLandmarker
} from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.18/+esm";

const CLASS_NAMES = ["EL", "MD", "SV", "NL"];
const CLASS_LABELS = {
  EL: "Early Risk",
  MD: "Moderate Risk",
  SV: "Severe",
  NL: "Normal"
};
const MIN_POSE_FRAMES = 20;
const MAX_FRAMES = 360;
const TARGET_FPS = 15;

function softmax(logits){
  const m = Math.max.apply(null, logits);
  const exps = logits.map(v => Math.exp(v - m));
  const sum = exps.reduce((a,b)=>a+b, 0);
  return exps.map(v => v / sum);
}

function waitEvent(el, name){
  return new Promise(resolve => el.addEventListener(name, resolve, { once:true }));
}

async function ensureVideoReady(video){
  if(video.readyState >= 2 && Number.isFinite(video.duration) && video.duration > 0){
    return;
  }
  await Promise.race([
    waitEvent(video, "loadedmetadata"),
    new Promise((_, reject)=> setTimeout(()=> reject(new Error("VIDEO_LOAD")), 12000))
  ]);
  if(!Number.isFinite(video.duration) || video.duration <= 0){
    throw new Error("VIDEO_LOAD");
  }
}

function seekVideo(video, time){
  return new Promise((resolve, reject)=>{
    const target = Math.min(Math.max(0, time), Math.max(0, video.duration - 0.001));
    if(Math.abs(video.currentTime - target) < 0.001){
      resolve();
      return;
    }
    const onSeeked = ()=> { cleanup(); resolve(); };
    const onErr = ()=> { cleanup(); reject(new Error("VIDEO_SEEK")); };
    const cleanup = ()=>{
      video.removeEventListener("seeked", onSeeked);
      video.removeEventListener("error", onErr);
    };
    video.addEventListener("seeked", onSeeked);
    video.addEventListener("error", onErr);
    video.currentTime = target;
  });
}

const GaitLocal = {
  ready: false,
  _session: null,
  _landmarker: null,

  async load(){
    if(this.ready) return true;
    if(!window.ort) throw new Error("ORT_MISSING");
    window.ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.21.0/dist/";
    this._session = await window.ort.InferenceSession.create("models/gait_oa_classifier.onnx", {
      executionProviders: ["wasm"]
    });
    const vision = await FilesetResolver.forVisionTasks(
      "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.18/wasm"
    );
    this._landmarker = await PoseLandmarker.createFromOptions(vision, {
      baseOptions: { modelAssetPath: "models/pose_landmarker_lite.task" },
      runningMode: "VIDEO",
      numPoses: 1,
      minPoseDetectionConfidence: 0.5,
      minPosePresenceConfidence: 0.5,
      minTrackingConfidence: 0.5
    });
    this.ready = true;
    return true;
  },

  async extractLandmarks(video){
    await ensureVideoReady(video);
    const duration = video.duration;
    const step = 1 / TARGET_FPS;
    const landmarks = [];
    let ts = 0;
    for(let t=0; t<duration && landmarks.length < MAX_FRAMES; t+=step){
      await seekVideo(video, t);
      const result = this._landmarker.detectForVideo(video, ts);
      ts += Math.round(step * 1000);
      if(result.landmarks && result.landmarks[0] && result.landmarks[0].length){
        landmarks.push(result.landmarks[0].map(p => [
          p.x, p.y, p.z ?? 0, p.visibility ?? 1
        ]));
      }else{
        landmarks.push(Array.from({length:33}, ()=> [NaN, NaN, NaN, NaN]));
      }
    }
    return landmarks;
  },

  async _run(features){
    const flat = new Float32Array(GAIT_SEQ_LEN * GAIT_FEATURE_DIM);
    for(let t=0;t<GAIT_SEQ_LEN;t++){
      for(let d=0;d<GAIT_FEATURE_DIM;d++){
        flat[t * GAIT_FEATURE_DIM + d] = features[t][d];
      }
    }
    const input = new window.ort.Tensor("float32", flat, [1, GAIT_SEQ_LEN, GAIT_FEATURE_DIM]);
    const out = await this._session.run({ features: input });
    const key = Object.keys(out)[0];
    const logits = Array.from(out[key].data);
    const probs = softmax(logits);
    let pred = 0;
    for(let i=1;i<probs.length;i++) if(probs[i] > probs[pred]) pred = i;
    const code = CLASS_NAMES[pred];
    const probabilities = {};
    CLASS_NAMES.forEach((name,i)=> { probabilities[name] = probs[i]; });
    return {
      predicted_class: code,
      predicted_label: CLASS_LABELS[code],
      confidence: probs[pred],
      probabilities,
      num_frames: features.length
    };
  },

  async predictFromVideo(video){
    await this.load();
    const landmarks = await this.extractLandmarks(video);
    const features = gaitPrepareFeatures(landmarks);
    const poseOk = landmarks.filter(frame => Number.isFinite(frame[0][0])).length;
    if(landmarks.length < MIN_POSE_FRAMES || poseOk < MIN_POSE_FRAMES){
      throw new Error("NOT_ENOUGH_POSE");
    }
    const result = await this._run(features);
    result.num_frames = landmarks.length;
    return result;
  }
};

window.GaitLocal = GaitLocal;
