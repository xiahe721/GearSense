export type Page =
  | "dashboard"
  | "datasets"
  | "dataset-import"
  | "workflow"
  | "jobs"
  | "models"
  | "predict"
  | "profile"
  | "admin";

// The assistant is a dock on every page; only configuration screens keep it out.
export const ASSISTANT_HIDDEN_PAGES = new Set<Page>(["admin"]);

export const STEP_LABELS: Record<string, string> = {
  data: "数据范围",
  route: "任务与表征",
  preprocess: "预处理",
  features: "特征构建",
  scalogram: "时频与网络",
  split: "切分与评估",
  model: "模型参数",
  review: "复核提交",
};

export function stepSuggestions(step: string | undefined): string[] {
  switch (step) {
    case "data":
      return ["这个范围会切出多少样本？", "类别够训练吗？"];
    case "route":
      return ["选手工特征还是 CWT？", "复合故障该用哪条路线？"];
    case "preprocess":
      return ["需要去趋势或带通吗？", "启动段怎么裁？"];
    case "features":
      return ["这组特征够吗？", "写一个包络谱特征"];
    case "scalogram":
      return ["尺度和频带怎么定？"];
    case "split":
      return ["比例合理吗？会不会泄漏？", "为什么不能用整份文件隔离？"];
    case "model":
      return ["参数怎么设？", "帮我写一个搜索空间"];
    case "review":
      return ["还有哪些阻断项？", "可以提交了吗？"];
    default:
      return ["这个数据集适合怎么训练？"];
  }
}

export const nav: Array<[Page, string, string]> = [
  ["dashboard", "概览", "dashboard"],
  ["datasets", "数据总览", "storage"],
  ["dataset-import", "导入数据集", "upload"],
  ["workflow", "训练工作流", "auto_awesome"],
  ["jobs", "任务与评估", "monitor-heart"],
  ["models", "模型列表", "model_training"],
  ["predict", "在线预测", "play_arrow"],
  ["profile", "账户", "account_circle"],
  ["admin", "管理", "admin_panel_settings"],
];

export function routeToPage(pathname: string): Page {
  const value = pathname.replace(/^\/+/, "") as Page;
  return nav.some(([id]) => id === value) ? value : "dashboard";
}
