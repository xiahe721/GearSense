import type { User } from "../../api/client";
import { Notice } from "../../components/Notice";
import { Panel } from "../../components/Panel";

function ProfilePage({ user }: { user: User }) {
  return (
    <section className="page">
      <div className="heading">
        <div>
          <h2>账户信息</h2>
          <p>当前登录账户和权限范围。</p>
        </div>
      </div>
      <Panel title="当前账户">
        <div className="metadata-grid">
          <div>
            <b>用户名</b>
            <span>{user.username}</span>
          </div>
          <div>
            <b>角色</b>
            <span>{user.role}</span>
          </div>
          <div>
            <b>状态</b>
            <span>{user.is_active ? "active" : "disabled"}</span>
          </div>
          <div>
            <b>账户创建</b>
            <span>
              {user.created_at
                ? new Date(user.created_at).toLocaleString()
                : "—"}
            </span>
          </div>
        </div>
        <Notice>
          权限由管理员分配。数据、任务、模型和预测记录会按账户权限隔离。
        </Notice>
      </Panel>
    </section>
  );
}

export { ProfilePage };
