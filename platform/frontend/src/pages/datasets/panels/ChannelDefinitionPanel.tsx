import { channelRoleLabel } from "../../../app/formatters";
import { Notice } from "../../../components/Notice";
import { Panel } from "../../../components/Panel";

export function ChannelDefinitionPanel({ channels }: { channels: any[] }) {
  return (
    <Panel title="通道定义">
      {channels.length ? (
        <div className="table-scroll">
          <table>
            <thead>
              <tr>
                <th>通道</th>
                <th>来源字段</th>
                <th>角色</th>
                <th>单位</th>
              </tr>
            </thead>
            <tbody>
              {channels.map((channel: any, index: number) => (
                <tr key={channel.id ?? index}>
                  <td>{channel.name ?? `通道 ${index + 1}`}</td>
                  <td>{channel.source_column ?? "—"}</td>
                  <td>{channelRoleLabel(channel.role ?? "signal")}</td>
                  <td>{channel.unit || "—"}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      ) : (
        <Notice>该数据集没有保存通道定义。</Notice>
      )}
    </Panel>
  );
}
