import type { User } from "../../api/client";
import { dateTimeLabel, roleLabel } from "../../app/formatters";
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
        <div className="metadata-grid profile-grid">
          <div>
            <b>用户名</b>
            <span>{user.username}</span>
          </div>
          <div>
            <b>角色</b>
            <span>{roleLabel(user.role)}</span>
          </div>
          <div>
            <b>状态</b>
            <span>{user.is_active ? "启用中" : "已停用"}</span>
          </div>
          <div>
            <b>账户创建</b>
            <span>
              {dateTimeLabel(user.created_at)}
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
