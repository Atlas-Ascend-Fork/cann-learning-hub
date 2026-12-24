# 迁移说明（ui/html）

本目录迁自 GitHub Pages 站点 <https://schihhsin.github.io/AscendCANN/cann-learning-hub/>，
源仓库为 `SchihHsin/AscendCANN` 的 `cann-learning-hub/` 目录（提交 `b8455f7520e1b56c2b62b57138a4e639744c4cd3`，2026-12-24），
仅收录实现该页面所需的运行文件：

| 路径 | 作用 |
|---|---|
| `index.html` | 页面入口（壳页面，内容由 JS 渲染） |
| `css/hub.css` | 页面样式 |
| `js/hub.js` | 页面渲染与交互逻辑 |
| `data/site-data.js` / `data/site.json` | 站点数据（由 `scripts/sync_content.py` 从 `cann/cann-learning-hub` 生成） |
| `assets/` | Logo、背景图、图标、教师与高校校徽等静态资源 |
| `downloads/cann-learning-journey-gitcode.zip` | 「下载路径 Skill」按钮对应的压缩包 |
| `course-graph/` | 课程路线图子页面（独立入口 `course-graph/index.html`） |
| `scripts/sync_content.py` | 数据同步脚本，重新生成 `data/` |

未迁移：`reference/`（设计参考截图）、`index-v2.html`、`index-legacy.html`、`design-report.html`（历史版本与设计报告）。

页面内所有相对路径引用保持不变，可直接以 `ui/html/` 为站点根目录静态部署。
以下为上游原始 README。

---

