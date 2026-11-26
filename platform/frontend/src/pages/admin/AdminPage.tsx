import { createElement, useState } from "react";
import type { FormEvent } from "react";
import { useQuery } from "@tanstack/react-query";
import { request } from "../../api/client";
import type { User } from "../../api/client";
import { roleLabel } from "../../app/formatters";
import { MduiSelect } from "../../components/MduiSelect";
import { Notice } from "../../components/Notice";
import { Panel } from "../../components/Panel";
import { AssistantSettings } from "./AssistantSettings";

function AdminPage() {
  const users = useQuery({
    queryKey: ["users"],
    queryFn: () => request<User[]>("/api/v1/users"),
  });
  const [username, setUsername] = useState("");
  const [password, setPassword] = useState("");
  const [role, setRole] = useState("researcher");
  const [message, setMessage] = useState("");
  async function create(e: FormEvent) {
    e.preventDefault();
    try {
      await request("/api/v1/users", {
        method: "POST",
        body: JSON.stringify({ username, password, role }),
      });
      setUsername("");
      setPassword("");
      setMessage("用户已创建");
      users.refetch();
    } catch (err) {
      setMessage(err instanceof Error ? err.message : "创建失败");
    }
  }
  async function toggle(item: User) {
    await request(`/api/v1/users/${item.id}`, {
      method: "PATCH",
      body: JSON.stringify({ is_active: !item.is_active }),
    });
    users.refetch();
  }
  async function changeRole(item: User, nextRole: string) {
    await request(`/api/v1/users/${item.id}`, {
      method: "PATCH",
      body: JSON.stringify({ role: nextRole }),
    });
    users.refetch();
  }
  return (
    <section className="page">
      <div className="heading">
        <div>
          <h2>用户与运行管理</h2>
          <p>
            管理员可以创建账户、调整角色、停用账户，并配置分析助手使用的模型。
          </p>
        </div>
      </div>
      <div className="grid admin-grid">
        <Panel title="创建用户">
          <form className="form" onSubmit={create}>
            <mdui-text-field
              label="用户名"
              variant="outlined"
              value={username}
              onInput={(e) => setUsername((e.target as HTMLInputElement).value)}
              required
              minlength={3}
            />
            <mdui-text-field
              label="初始密码"
              variant="outlined"
              type="password"
              toggle-password
              value={password}
              onInput={(e) => setPassword((e.target as HTMLInputElement).value)}
              required
              minlength={8}
            />
            <MduiSelect
              label="角色"
              variant="outlined"
              value={role}
              onChange={(e) => setRole((e.target as HTMLInputElement).value)}
            >
              <mdui-menu-item value="researcher">研究员</mdui-menu-item>
              <mdui-menu-item value="viewer">只读</mdui-menu-item>
              <mdui-menu-item value="admin">管理员</mdui-menu-item>
            </MduiSelect>
            <mdui-button variant="filled" type="submit">
              {createElement("mdui-icon-add", { slot: "icon" })}
              创建账户
            </mdui-button>
            {message && (
              <Notice tone={message.includes("失败") ? "error" : "success"}>
                {message}
              </Notice>
            )}
          </form>
        </Panel>
        <Panel title="账户列表">
          <div className="list">
            {users.data?.map((item) => (
              <div className="row" key={item.id}>
                <div>
                  <b>{item.username}</b>
                  <small>{item.is_active ? "启用中" : "已停用"} · {roleLabel(item.role)}</small>
                </div>
                <div className="row-actions">
                  <MduiSelect
                    className="compact role-select"
                    label="角色"
                    variant="outlined"
                    value={item.role}
                    onChange={(event) =>
                      changeRole(item, (event.target as HTMLInputElement).value)
                    }
                  >
                    <mdui-menu-item value="researcher">研究员</mdui-menu-item>
                    <mdui-menu-item value="viewer">只读</mdui-menu-item>
                    <mdui-menu-item value="admin">管理员</mdui-menu-item>
                  </MduiSelect>
                  <mdui-button
                    variant={item.is_active ? "outlined" : "tonal"}
                    className={item.is_active ? "compact" : "status completed"}
                    onClick={() => toggle(item)}
                  >
                    {item.is_active ? (
                      <>
                        {createElement("mdui-icon-cancel", { slot: "icon" })}
                        停用
                      </>
                    ) : (
                      <>
                        {createElement("mdui-icon-check-circle", {
                          slot: "icon",
                        })}
                        启用
                      </>
                    )}
                  </mdui-button>
                </div>
              </div>
            ))}
          </div>
        </Panel>
        <AssistantSettings />
      </div>
    </section>
  );
}

export { AdminPage };
