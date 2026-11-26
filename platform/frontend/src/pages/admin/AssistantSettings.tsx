import { useEffect, useState } from "react";
import type { FormEvent } from "react";
import { useQuery } from "@tanstack/react-query";
import {
  assistantConfig,
  clearAssistantKey,
  saveAssistantConfig,
  verifyAssistant,
} from "../../api/client";
import { MduiSelect } from "../../components/MduiSelect";
import { Notice } from "../../components/Notice";
import { Panel } from "../../components/Panel";

function AssistantSettings() {
  const config = useQuery({
    queryKey: ["assistant-config"],
    queryFn: assistantConfig,
  });
  const [provider, setProvider] = useState("openai-compatible");
  const [model, setModel] = useState("");
  const [baseUrl, setBaseUrl] = useState("");
  const [apiKey, setApiKey] = useState("");
  const [label, setLabel] = useState("");
  const [message, setMessage] = useState("");
  const [busy, setBusy] = useState(false);
  const [loaded, setLoaded] = useState(false);
  useEffect(() => {
    if (!config.data || loaded) return;
    setProvider(config.data.provider);
    setModel(config.data.model);
    setBaseUrl(config.data.base_url ?? "");
    setLabel(config.data.api_key_label ?? "");
    setLoaded(true);
  }, [config.data, loaded]);

  async function run(action: () => Promise<string>) {
    setBusy(true);
    try {
      setMessage(await action());
      setApiKey("");
      await config.refetch();
    } catch (error) {
      setMessage(error instanceof Error ? error.message : "操作失败");
    } finally {
      setBusy(false);
    }
  }

  function save(event: FormEvent) {
    event.preventDefault();
    void run(async () => {
      await saveAssistantConfig({
        provider,
        model,
        base_url: baseUrl.trim() || null,
        label,
        ...(apiKey.trim() ? { api_key: apiKey.trim() } : {}),
      });
      return "已保存";
    });
  }

  const source = config.data?.source;
  return (
    <Panel
      title="助手模型"
      action={
        config.data ? (
          <span
            className={`status ${config.data.enabled ? "completed" : "queued"}`}
          >
            {source === "database"
              ? "数据库配置"
              : source === "environment"
                ? "环境变量"
                : "未配置"}
          </span>
        ) : undefined
      }
    >
      <form className="form" onSubmit={save}>
        <MduiSelect
          label="服务类型"
          variant="outlined"
          value={provider}
          onChange={(event) => setProvider((event.target as HTMLInputElement).value)}
        >
          <mdui-menu-item value="openai-compatible">OpenAI 兼容接口</mdui-menu-item>
          <mdui-menu-item value="ollama">本地 Ollama</mdui-menu-item>
          <mdui-menu-item value="mock">离线模拟（演示用）</mdui-menu-item>
        </MduiSelect>
        <mdui-text-field
          label="模型名称"
          variant="outlined"
          value={model}
          onInput={(event) =>
            setModel((event.target as HTMLInputElement).value)
          }
          required
        />
        <mdui-text-field
          label="接口地址（可选）"
          variant="outlined"
          value={baseUrl}
          onInput={(event) =>
            setBaseUrl((event.target as HTMLInputElement).value)
          }
          placeholder="https://api.deepseek.com/v1"
        />
        <p className="muted">
          留空使用官方地址；使用中转或本地模型时，填以 /v1 结尾的地址。
        </p>
        <mdui-text-field
          label={
            config.data?.api_key_set ? "API 密钥（留空表示不修改）" : "API 密钥"
          }
          variant="outlined"
          type="password"
          autocomplete="new-password"
          value={apiKey}
          onInput={(event) =>
            setApiKey((event.target as HTMLInputElement).value)
          }
        />
        <mdui-text-field
          label="密钥备注（可选）"
          variant="outlined"
          value={label}
          onInput={(event) =>
            setLabel((event.target as HTMLInputElement).value)
          }
          placeholder="例如：团队 key A"
        />
        <div className="inline-controls">
          <mdui-button type="submit" variant="filled" disabled={busy}>
            保存配置
          </mdui-button>
          <mdui-button
            type="button"
            variant="outlined"
            disabled={busy || !config.data?.enabled}
            onClick={() =>
              void run(async () => (await verifyAssistant()).message)
            }
          >
            测试连接
          </mdui-button>
          {config.data?.api_key_set && (
            <mdui-button
              type="button"
              variant="text"
              disabled={busy}
              onClick={() => {
                if (!window.confirm("确认清除已保存的 API 密钥吗？")) return;
                void run(async () => {
                  await clearAssistantKey();
                  return "密钥已清除";
                });
              }}
            >
              清除密钥
            </mdui-button>
          )}
        </div>
        <p className="muted">
          密钥保存后不会再显示，只能覆盖或清除。
          {config.data?.api_key_set ? "当前已保存一枚密钥。" : ""}
          {source === "environment"
            ? " 当前生效的是环境变量配置，保存后会优先使用数据库配置。"
            : ""}
        </p>
        {message && <Notice tone="info">{message}</Notice>}
      </form>
    </Panel>
  );
}

export { AssistantSettings };
