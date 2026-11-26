export type ParamType =
  | "int"
  | "float"
  | "bool"
  | "select"
  | "multi_select"
  | "edge_list"
  | "range"
  | "int_or_null"
  | "float_or_auto";

export type ParamDef = {
  id: string;
  label?: string;
  type: ParamType;
  default?: unknown;
  options?: unknown[];
  min?: number;
  max?: number | string;
  max_edges?: number;
  max_hz?: number;
};

export type GroupDef = {
  id: string;
  label: string;
  features: string[];
  params: ParamDef[];
  channels: number[];
};

export type ModelDef = {
  id: string;
  label: string;
  available: boolean;
  params: ParamDef[];
};

export type PreprocessDef = {
  id: string;
  label: string;
  params: ParamDef[];
  code_api?: number;
};

export type SplitDef = {
  id: string;
  label: string;
  available: boolean;
  reason?: string | null;
  params: ParamDef[];
};

export type FamilyDef = {
  id: "manual" | "compound" | "custom";
  label: string;
  groups: GroupDef[];
  available: boolean;
  code_api?: number;
};

export type PlanSchema = {
  schema_version: 2;
  dataset_version_id: string;
  dataset: {
    version_id: string;
    name: string;
    sample_rate_hz: number;
    window: number;
    band_limit_hz: number;
    channels: Array<{
      index: number;
      name: string;
      role: string;
      unit: string;
      source_column: string;
      label: string;
    }>;
    class_count: number;
    file_count: number;
    group_count: number;
    classes: Array<{ id: string; name: string }>;
    groups: string[];
    files: string[];
    first_file: string | null;
    metadata_facets: Record<string, string[]>;
    metadata_labels?: Record<string, string>;
  };
  tasks: Array<{ id: "single" | "multilabel"; label: string; available: boolean; reason: string | null }>;
  representations: Array<{
    id: "features" | "scalogram";
    available: boolean;
    families?: FamilyDef[];
    params?: ParamDef[];
  }>;
  preprocessing_ops: PreprocessDef[];
  models: ModelDef[];
  splits: SplitDef[];
  limits: { max_dimension: number; max_windows: number; max_channels: number };
  custom_code_enabled: boolean;
  defaults: {
    task_type: "single" | "multilabel";
    representation: "features" | "scalogram";
    family: "manual" | "compound" | "custom";
    model_id: string;
    split_strategy: string;
  };
};

export type FeatureGroupSpec = {
  id: string;
  enabled: boolean;
  channels: number[];
  features: string[];
  params: Record<string, unknown>;
};

export type PreprocessOp = {
  op: string;
  enabled: boolean;
  scope: "file" | "window";
  channels: "all" | "analysis" | "selected";
  selected_channels: number[];
  params: Record<string, unknown>;
  custom?: {
    language: "python";
    api_version: 1;
    source: string;
    sha256?: string | null;
  } | null;
};

export type Plan = {
  schema_version: 2;
  dataset_version_id: string;
  name: string;
  dataset_scope: {
    class_filter: string[];
    group_filter: string[];
    metadata_filter: Record<string, string>;
  };
  task: { type: "single" | "multilabel" };
  representation: {
    kind: "features" | "scalogram";
    features?: {
      family: "manual" | "compound" | "custom";
      channels: number[];
      groups: FeatureGroupSpec[];
      custom?: {
        language: "python";
        api_version: 1;
        source: string;
        output_names: string[];
        sha256?: string | null;
      } | null;
    } | null;
    scalogram?: {
      channels: number[];
      engine: "auto" | "ptwt" | "pywt";
      wavelet: string;
      n_scales: number;
      f_lo_hz: number;
      f_hi_hz: number | null;
      t_bins: number;
    } | null;
  };
  preprocessing: { steps: PreprocessOp[] };
  split: {
    strategy: "file_temporal" | "file_disjoint" | "random_grouped";
    ratios: Record<string, number>;
    gap_windows: number;
    cv_folds: number;
    seed: number;
  };
  model: {
    model_id: string;
    params: Record<string, unknown>;
    search: {
      mode: "none" | "grid" | "random";
      budget: number;
      metric: "macro_f1" | "accuracy" | "weighted_f1";
      space: Record<string, unknown[]>;
    };
  };
  seed: number;
};

export type PreviewCounts = {
  files: number;
  groups: number;
  train: number;
  gap: number;
  validation: number;
  test: number;
  per_class: Array<{ id: string; name: string; train: number; gap: number; validation: number; test: number }>;
};

export type PlanIssue = {
  code: string;
  severity?: "error" | "warning" | "info";
  step?: string;
  message: string;
  hint?: string | null;
};

export type PlanPreview = {
  ok: boolean;
  schema_version: 2;
  dataset: { version_id: string; name: string };
  resolution: {
    route: string;
    feature_mode: string | null;
    dimension: number;
    window: number;
    sample_rate_hz: number;
    channels: number[];
    preprocessing_steps: string[];
    split: { mode: string; description: string };
  };
  counts: PreviewCounts;
  warnings: PlanIssue[];
  blockers: PlanIssue[];
  estimate: { fit_seconds: number; search_fits: number; dimension: number; windows: number };
  feature_names_sample: string[];
};
