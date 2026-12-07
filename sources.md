# 数据来源与版本边界

核对日期为 2026-12-07。

| 来源 | 官方入口 | 实现 |
| --- | --- | --- |
| Codex | https://developers.openai.com/codex/config-basic/ 、 https://learn.chatgpt.com/docs/config-file/environment-variables | 使用 CODEX_HOME 或 ~/.codex；扫描 sessions、archived_sessions |
| Codex rollout | https://github.com/openai/codex/tree/main/codex-rs/rollout | 解析 JSONL 中的 session_meta、response_item、event_msg |
| OpenCode | https://opencode.ai/docs/cli/commands | 自动调用 session list --format json、session export；兼容旧命令 export |
| OpenCode 诊断 | https://opencode.ai/docs/troubleshooting/ | 目前文档显示日志在 ~/.local/share/opencode/log；会话读取优先走官方导出功能 |
| 豆包 | https://www.doubao.com/ | 官方可访问页面未给出可确认的完整本地历史文件路径；当前提供显式导入 JSON 的入口 |

OpenCode 的导出结构、可见会话范围和 CLI 子命令可能因版本变化。导入错误会报告给用户，准备数据时保存 sources.json 以记录部分失败。

豆包当前导入的具体 schema 是项目定义的统一导出或 ShareGPT JSON。这不表示已经适配桌面应用的内部数据库。取得真实、合法可读的客户端样本后，可在 history.py 的来源适配层扩展。
