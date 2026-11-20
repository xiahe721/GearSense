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

// Pages where the assistant has something useful to say; elsewhere it stays out of the way.
export const ASSISTANT_PAGES = new Set<Page>(["datasets", "workflow", "jobs"]);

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
