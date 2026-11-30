/**
 * In-Browser ONNX Runtime Web (WASM) inference & preprocessing engine.
 * Mirrors Phase 4's feature_schema.json contract 1-to-1.
 */

const ORT_WASM_CDN = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";

let session = null;
let featureSchema = null;
let initLatencyMs = null;

export function normalizeCategoryString(val) {
  if (val === null || val === undefined) return "";
  return String(val).trim().replace(/\s+/g, " ");
}

export function buildFeatureVector(formInput, schema = featureSchema) {
  if (!schema) {
    throw new Error("Feature schema is not loaded.");
  }

  const prep = schema.preprocessing;
  const nFeatures = Number(schema.n_features);
  const vec = new Float32Array(nFeatures);

  const cropYear = Number(formInput.Crop_Year);
  const area = Number(formInput.Area);
  const rainfall = Number(formInput.Annual_Rainfall);
  const fert = Number(formInput.Fertilizer);
  const pest = Number(formInput.Pesticide);

  const safeArea = Number.isFinite(area) ? Math.max(area, 1e-6) : 1e-6;
  const safeFert = Number.isFinite(fert) ? Math.max(fert, 0) : 0;
  const safePest = Number.isFinite(pest) ? Math.max(pest, 0) : 0;

  const fertPerHa = safeFert / safeArea;
  const pestPerHa = safePest / safeArea;

  const numericValues = {
    Crop_Year: cropYear,
    Area: area,
    Annual_Rainfall: rainfall,
    Fertilizer: fert,
    Pesticide: pest,
    Fertilizer_per_Ha: fertPerHa,
    Pesticide_per_Ha: pestPerHa,
    Log_Area: Number.isFinite(area) ? Math.log1p(Math.max(area, 0)) : NaN,
    Log_Fertilizer: Number.isFinite(fert) ? Math.log1p(safeFert) : NaN,
    Log_Pesticide: Number.isFinite(pest) ? Math.log1p(safePest) : NaN,
  };

  let offset = 0;
  const scaleNumeric = Boolean(prep.scale_numeric);
  const numericStats = prep.numeric_stats;

  for (const col of prep.numeric_cols) {
    const stats = numericStats[col];
    let val = numericValues[col];
    if (!Number.isFinite(val)) {
      val = Number(stats.median);
    }
    if (scaleNumeric) {
      val = (val - Number(stats.mean)) / Number(stats.std);
    }
    vec[offset] = val;
    offset += 1;
  }

  for (const col of prep.categorical_cols) {
    const cats = prep.categories[col];
    const normVal = normalizeCategoryString(formInput[col]);
    const idx = cats.indexOf(normVal);
    if (idx !== -1) {
      vec[offset + idx] = 1.0;
    }
    offset += cats.length;
  }

  if (offset !== nFeatures) {
    throw new Error(`Feature vector length mismatch: ${offset} !== ${nFeatures}`);
  }

  return {
    vec,
    engineered: {
      fertPerHa,
      pestPerHa,
    },
  };
}

export function computeBaselineComparison(crop, state, predictedYield, schema = featureSchema) {
  const baselines = schema?.ui_metadata?.historical_baselines || {};
  const normCrop = normalizeCategoryString(crop);
  const normState = normalizeCategoryString(state);
  const pairKey = `${normCrop}||${normState}`;

  const cropStateMedian = baselines.by_crop_state?.[pairKey] ?? null;
  const cropMedian = baselines.by_crop?.[normCrop] ?? null;
  const reference = cropStateMedian ?? cropMedian;
  const scope = cropStateMedian !== null ? `${normCrop} in ${normState}` : `${normCrop} (national)`;

  if (reference === null || reference <= 0) {
    return {
      referenceMedian: reference,
      pctDiff: null,
      scope,
      cropMedian,
      cropStateMedian,
    };
  }

  const pctDiff = ((predictedYield - reference) / reference) * 100.0;
  return {
    referenceMedian: reference,
    pctDiff,
    scope,
    cropMedian,
    cropStateMedian,
  };
}

export async function initInferenceEngine() {
  if (typeof globalThis.ort === "undefined") {
    throw new Error("ONNX Runtime Web (ort) failed to load from CDN.");
  }

  const t0 = performance.now();
  globalThis.ort.env.wasm.wasmPaths = ORT_WASM_CDN;
  globalThis.ort.env.wasm.numThreads = 1;

  const schemaResp = await fetch("./artifacts/feature_schema.json");
  if (!schemaResp.ok) {
    throw new Error(`Failed to fetch feature_schema.json (HTTP ${schemaResp.status})`);
  }
  featureSchema = await schemaResp.json();

  session = await globalThis.ort.InferenceSession.create("./artifacts/model.onnx", {
    executionProviders: ["wasm"],
  });

  // Startup self-check on sample preset #1
  const preset0 = featureSchema?.ui_metadata?.sample_presets?.[0];
  let selfCheck = null;
  if (preset0) {
    selfCheck = await predictYield(preset0.inputs);
    if (!Number.isFinite(selfCheck.predictedYield) || selfCheck.predictedYield < 0) {
      throw new Error("Startup self-check failed: invalid prediction output.");
    }
    console.info(
      `[ONNX Self-Check] Preset "${preset0.label}" -> predicted=${selfCheck.predictedYield.toFixed(4)} (actual=${preset0.actual_yield}, ${selfCheck.latencyMs.toFixed(2)} ms)`
    );
  }

  initLatencyMs = performance.now() - t0;
  return {
    schema: featureSchema,
    initLatencyMs,
    selfCheck,
  };
}

export async function predictYield(formInput) {
  if (!session || !featureSchema) {
    throw new Error("ONNX inference session is not initialized.");
  }

  const t0 = performance.now();
  const { vec, engineered } = buildFeatureVector(formInput, featureSchema);
  const inputTensor = new globalThis.ort.Tensor("float32", vec, [1, featureSchema.n_features]);

  const feeds = { [featureSchema.model_input_name]: inputTensor };
  const results = await session.run(feeds);
  const outTensor = results[featureSchema.model_output_name];
  const logPred = Number(outTensor.data[0]);

  const clipMin = Number(featureSchema.clip_min ?? 0.0);
  const predictedYield =
    featureSchema.target_transform === "log1p"
      ? Math.max(Math.expm1(logPred), clipMin)
      : Math.max(logPred, clipMin);

  const area = Math.max(Number(formInput.Area) || 0, 0);
  const estimatedProduction = predictedYield * area;
  const latencyMs = performance.now() - t0;

  const baselineComparison = computeBaselineComparison(
    formInput.Crop,
    formInput.State,
    predictedYield,
    featureSchema
  );

  return {
    predictedYield,
    estimatedProduction,
    logPred,
    latencyMs,
    baselineComparison,
    engineered,
  };
}

export function getFeatureSchema() {
  return featureSchema;
}
