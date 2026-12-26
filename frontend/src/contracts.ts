// Public web DTOs mirrored by src/web/models.py and docs/frontend/api.openapi.json.
// Runtime input/output validation is implemented by the server.
// Numeric bounds, task/cohort alignment and model identity must be checked by the server.

export type Issue = {
  code: string;
  field: string | null;
  message: string;
  severity: "error" | "warning";
};

export type Error = {
  code: string;
  message: string;
  request_id: string;
  issues: Array<Issue>;
};

export type Reference = { sofa?: number | null };

export type Mode = "original" | "experimental" | "both";
export type Input = {
  model_mode?: Mode;
  shared_only?: boolean;
  cohort: "sepsis" | "peritonitis" | "ihd" | "il2_postcovid";
  case_id: string;
  contract_hash: string;
  revision: number;
  values: Record<string, string | number | null>;
  reference: Reference;
};

export type InputReport = {
  name: string;
  method: "catboost" | "coefficient" | "trees";
  used: number;
  total: number;
  excluded: number;
  priority: string[];
  missing: string[];
  withheld: string[];
  reference_rows: number | null;
  approximate?: boolean;
  unchecked: string[];
  below: string[];
  above: string[];
};

export type Validation = {
  reports?: InputReport[];
  units?: Record<string, string>;
  valid: boolean;
  normalized_input: Input;
  filled_count: number;
  total_count: number;
  filled_feature_names: Array<string>;
  profile_filled_count: number;
  profile_total_count: number;
  issues: Array<Issue>;
};

export type ModelIdentity = {
  id: string;
  schema_version: number;
  contract_hash: string;
  task: "regression" | "classification" | "multiclass";
  target_col: string;
};

export type Probability = { label: string | number; probability: number };

export type Regression = { task: "regression"; value: number; unit: "баллы" };

export type Binary = {
  task: "classification";
  predicted_label: 0 | 1;
  positive_probability: number;
  threshold: number;
  source_class_labels: Array<string | number>;
};

export type Multiclass = {
  task: "multiclass";
  predicted_label: string | number;
  probabilities: Array<Probability>;
  top3: Array<Probability>;
};

export type Prediction = Regression | Binary | Multiclass;

export type Explanation = {
  method: "shap" | "linear" | "path";
  label: string | null;
  base: number;
  score: number;
  contributions: Record<string, number>;
};

export type StabilityReport = {
  source: "original" | "experimental";
  status: "ready" | "insufficient" | "unavailable";
  omissions: number;
  variations: number;
  flips: number;
  max_shift: number | null;
  examples: Array<{
    fields: string[];
    value: number | null;
    shift: number;
    flipped: boolean;
    prediction: Prediction;
  }>;
};

export type Snapshot = {
  stability?: StabilityReport[];
  explanation?: Explanation;
  other_scope?: Prediction;
  experiment?: {
    explanation?: Explanation;
    id: string;
    name: string;
    used: string[];
    total: number;
    prediction: Prediction;
  };
  input: Input;
  prediction: Prediction;
  model: ModelIdentity;
  quality: Validation;
  created_at: string;
};

export type Analysis = {
  id: string;
  kind: "baseline" | "scenario";
  parent_id: string | null;
  snapshot: Snapshot;
};

export type SavedCalculation = {
  persistence: "saved";
  calculation_id: string;
  analysis: Analysis;
};

export type UnsavedCalculation = {
  persistence: "pending_retry";
  calculation_id: string;
  snapshot: Snapshot;
  retry_until: string;
  message: string;
};

export type Calculation = SavedCalculation | UnsavedCalculation;

export type OperationStatus = {
  status: "not_found" | "saved" | "pending_retry";
  calculation: Calculation | null;
};

export type DraftArchive = {
  id: string;
  input: Input;
  version: number;
  created_at: string;
};

export type ScenarioInput = { input: Input };

export type ScenarioPreview = {
  preview_id: string;
  parent_id: string;
  snapshot: Snapshot;
  changed_features: Array<string>;
  expires_at: string;
};

export type ScenarioSave = { preview_id: string };

export type ImportPreviewRequest = {
  source: "text" | "json";
  cohort: "sepsis" | "peritonitis" | "ihd" | "il2_postcovid";
  contract_hash: string;
  content: string;
  row_index?: number;
  mapping?: Record<string, string>;
};

export type ImportSelection = {
  upload_id: string;
  cohort: "sepsis" | "peritonitis" | "ihd" | "il2_postcovid";
  contract_hash: string;
  sheet: string | null;
  row_index: number;
  mapping?: Record<string, string>;
};

export type Upload = {
  upload_id: string;
  sheets: Array<{ name: string; row_count: number }>;
  expires_at: string;
};

export type ImportPreview = {
  values: Record<string, string | number | null>;
  record_count: number;
  selected_row: number;
  recognized_columns: Array<string>;
  unrecognized_columns: Array<string>;
  issues: Array<Issue>;
};

export type Example = {
  id: string;
  synthetic: true;
  title: string;
  variant: "minimal" | "extended";
  input: Input;
};

export type Draft = {
  id?: string | null;
  input: Input;
  version: number;
  updated_at: string;
};
export type CaseDraft = { id: string; input: Input; updated_at: string };
export type CaseSummary = {
  id: string;
  case_id: string;
  cohort: Input["cohort"];
  updated_at: string;
  contract_hash: string;
  filled_count: number;
  field_count: number;
};
export type CasePage = {
  items: CaseSummary[];
  active_id: string | null;
  next_cursor: string | null;
};

export type DraftWrite = { input: Input; expected_version: number };

export type User = {
  username: string;
  display_name: string;
  specialization: string | null;
};

export type Session = { user: User; csrf_token: string };

export type Login = { username: string; password: string };

export type ProfileUpdate = {
  display_name: string;
  specialization: string | null;
};

export type Field = {
  name: string;
  label: string;
  type: "numeric" | "categorical";
  required: boolean;
  unit: string | null;
  hint?: string | null;
  unit_status: "reviewed" | "needs_review";
  section: string;
  options: Array<string> | null;
};

export type Cohort = {
  versions?: {
    id: string;
    name: string;
    features: string[];
    historical: string | null;
    evaluation: string;
    note: string;
    unavailable: string | null;
  } | null;
  cohort: "sepsis" | "peritonitis" | "ihd" | "il2_postcovid";
  display_name: string;
  task: "regression" | "classification" | "multiclass";
  target_col: string;
  feature_count: number;
  available: boolean;
  model_id: string | null;
  contract_hash: string;
};

export type CohortSchema = {
  cohort: "sepsis" | "peritonitis" | "ihd" | "il2_postcovid";
  schema_version: number;
  contract_hash: string;
  features: Array<Field>;
  min_present_features: number;
};

export type AnalysisPage = {
  items: Array<Analysis>;
  next_cursor: string | null;
};
