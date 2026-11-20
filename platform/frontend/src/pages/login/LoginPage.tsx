import { createElement, useState } from "react";
import type { FormEvent } from "react";
import { signIn } from "../../api/client";
import type { User } from "../../api/client";

function LoginPage({ onLogin }: { onLogin: (user: User) => void }) {
  const [username, setUsername] = useState("admin");
  const [password, setPassword] = useState("");
  const [error, setError] = useState("");
  async function submit(e: FormEvent) {
    e.preventDefault();
    try {
      onLogin(await signIn(username, password));
    } catch (err) {
      setError(err instanceof Error ? err.message : "登录失败");
    }
  }
  return (
    <main className="login">
      <mdui-card variant="elevated" className="login-card">
        <div className="login-mark" aria-hidden="true">
          {createElement("mdui-icon-analytics")}
        </div>
        <h1>旋转机械故障诊断平台</h1>
        <p>数据版本、训练任务、评估结果和模型文件统一留存。</p>
        <form className="form" onSubmit={submit}>
          <mdui-text-field
            label="用户名"
            variant="outlined"
            value={username}
            autocomplete="username"
            onInput={(e) => setUsername((e.target as HTMLInputElement).value)}
          />
          <mdui-text-field
            label="密码"
            variant="outlined"
            type="password"
            toggle-password
            value={password}
            autocomplete="current-password"
            onInput={(e) => setPassword((e.target as HTMLInputElement).value)}
          />
          {error && <div className="error">{error}</div>}
          <mdui-button type="submit" variant="filled">
            {createElement("mdui-icon-login", { slot: "icon" })}
            登录
          </mdui-button>
        </form>
      </mdui-card>
    </main>
  );
}

export { LoginPage };
