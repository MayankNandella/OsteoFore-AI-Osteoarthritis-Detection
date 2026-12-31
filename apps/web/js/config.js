const TOTAL_STEPS = 7;
const RESULTS_STEP = 6;
const XRAY_STEP = 5;
const GAIT_STEP = 4;
const MAX_XRAY_BYTES = 12 * 1024 * 1024;
const MAX_GAIT_VIDEO_BYTES = 40 * 1024 * 1024;
const GAIT_LIVE_SECONDS = 5;

/* Point at the backend URL for optional server-side X-ray/gait analysis.
   Empty on Vercel. X-ray and gait both run in the browser by default. */
const API_BASE = (typeof location !== "undefined"
  && (location.hostname === "localhost" || location.hostname === "127.0.0.1"))
  ? "http://localhost:8000"
  : "";
