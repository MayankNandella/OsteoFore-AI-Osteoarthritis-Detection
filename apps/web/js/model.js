const OAModel = {
  connected: false,
  async load(){
    if(!API_BASE) return false;
    try{
      const res = await fetch(API_BASE + "/health");
      if(!res.ok) return false;
      const body = await res.json();
      return body.model_loaded === true;
    }catch(err){
      return false;
    }
  },
  async predict(imgEl){
    if(!API_BASE || !this.connected) throw new Error("MODEL_NOT_CONNECTED");
    const blob = xrayFile || await (await fetch(imgEl.src)).blob();
    const form = new FormData();
    form.append("image", blob, xrayFile ? xrayFile.name : "xray.png");
    const res = await fetch(API_BASE + "/predict", { method:"POST", body:form });
    if(!res.ok) throw new Error("PREDICT_FAILED");
    const body = await res.json();
    return {
      probability: body.probability,
      klGrade: body.kl_grade,
      confidence: body.confidence
    };
  }
};

const GaitModel = {
  connected: false,
  async load(){
    if(!API_BASE) return false;
    try{
      const res = await fetch(API_BASE + "/health");
      if(!res.ok) return false;
      const body = await res.json();
      return body.gait_model_loaded === true;
    }catch(err){
      return false;
    }
  },
  async predict(file){
    if(!API_BASE || !this.connected) throw new Error("MODEL_NOT_CONNECTED");
    const form = new FormData();
    form.append("video", file, file.name || "walk.webm");
    const res = await fetch(API_BASE + "/predict-gait", { method:"POST", body:form });
    if(!res.ok) throw new Error("PREDICT_FAILED");
    return await res.json();
  }
};
