/* Gait feature pipeline (matches gait-oa-pose/src/features.py). */
const GAIT_FEATURE_DIM = 74;
const GAIT_SEQ_LEN = 128;
const GAIT_LS = 11, GAIT_RS = 12, GAIT_LH = 23, GAIT_RH = 24;
const GAIT_LK = 25, GAIT_RK = 26, GAIT_LA = 27, GAIT_RA = 28;

function gaitAngle(a, b, c){
  const bax = a[0]-b[0], bay = a[1]-b[1];
  const bcx = c[0]-b[0], bcy = c[1]-b[1];
  const denom = Math.hypot(bax, bay) * Math.hypot(bcx, bcy);
  if(denom < 1e-8) return 0;
  const cos = Math.min(1, Math.max(-1, (bax*bcx + bay*bcy) / denom));
  return Math.acos(cos) * 180 / Math.PI;
}

function gaitInterp(xs, ys, x){
  if(x <= xs[0]) return ys[0];
  if(x >= xs[xs.length-1]) return ys[ys.length-1];
  let i = 1;
  while(i < xs.length && xs[i] < x) i++;
  const x0 = xs[i-1], x1 = xs[i];
  const y0 = ys[i-1], y1 = ys[i];
  const t = (x - x0) / (x1 - x0 || 1e-8);
  return y0 + (y1 - y0) * t;
}

function gaitFillMissing(landmarks){
  const t = landmarks.length;
  const out = landmarks.map(frame => frame.map(pt => pt.slice()));
  for(let j=0;j<33;j++){
    for(let k=0;k<4;k++){
      const series = new Array(t);
      let any = false, allNan = true;
      for(let i=0;i<t;i++){
        const v = out[i][j][k];
        series[i] = v;
        if(Number.isFinite(v)){ any = true; allNan = false; }
      }
      if(allNan){
        for(let i=0;i<t;i++) out[i][j][k] = 0;
        continue;
      }
      if(!any) continue;
      const xs = [], ys = [];
      for(let i=0;i<t;i++){
        if(Number.isFinite(series[i])){ xs.push(i); ys.push(series[i]); }
      }
      for(let i=0;i<t;i++){
        if(!Number.isFinite(series[i])) out[i][j][k] = gaitInterp(xs, ys, i);
      }
    }
  }
  return out;
}

function gaitNormalize(landmarks){
  return landmarks.map(frame=>{
    const lm = frame.map(pt => pt.slice());
    const hip = [(lm[GAIT_LH][0]+lm[GAIT_RH][0])/2, (lm[GAIT_LH][1]+lm[GAIT_RH][1])/2];
    const sh = [(lm[GAIT_LS][0]+lm[GAIT_RS][0])/2, (lm[GAIT_LS][1]+lm[GAIT_RS][1])/2];
    const torso = Math.max(1e-3, Math.hypot(sh[0]-hip[0], sh[1]-hip[1]));
    for(let j=0;j<33;j++){
      lm[j][0] = (lm[j][0] - hip[0]) / torso;
      lm[j][1] = (lm[j][1] - hip[1]) / torso;
    }
    return lm;
  });
}

function gaitJointAngles(landmarks){
  return landmarks.map(lm=>{
    const xy = i => [lm[i][0], lm[i][1]];
    return [
      gaitAngle(xy(GAIT_LS), xy(GAIT_LH), xy(GAIT_LK)),
      gaitAngle(xy(GAIT_RS), xy(GAIT_RH), xy(GAIT_RK)),
      gaitAngle(xy(GAIT_LH), xy(GAIT_LK), xy(GAIT_LA)),
      gaitAngle(xy(GAIT_RH), xy(GAIT_RK), xy(GAIT_RA))
    ];
  });
}

function gaitResample(features, targetLen){
  const t = features.length;
  const d = features[0].length;
  if(t === targetLen) return features;
  if(t < 2){
    return Array.from({length:targetLen}, ()=> features[0].slice());
  }
  const src = Array.from({length:t}, (_,i)=> t===1 ? 0 : i/(t-1));
  const out = [];
  for(let i=0;i<targetLen;i++){
    const x = targetLen===1 ? 0 : i/(targetLen-1);
    const row = new Array(d);
    for(let j=0;j<d;j++){
      const col = features.map(r=> r[j]);
      row[j] = gaitInterp(src, col, x);
    }
    out.push(row);
  }
  return out;
}

function gaitPrepareFeatures(landmarks){
  const lm = gaitNormalize(gaitFillMissing(landmarks));
  const feats = lm.map((frame, tIdx)=>{
    const xy = [];
    for(let j=0;j<33;j++){ xy.push(frame[j][0], frame[j][1]); }
    return xy;
  });
  const angles = gaitJointAngles(lm);
  const vel = angles.map((row,i)=>{
    if(i===0) return [0,0,0,0];
    return row.map((v,j)=> v - angles[i-1][j]);
  });
  const combined = feats.map((xy,i)=> xy.concat(angles[i], vel[i]));
  if(combined[0].length !== GAIT_FEATURE_DIM){
    throw new Error("FEATURE_DIM");
  }
  return gaitResample(combined, GAIT_SEQ_LEN);
}
