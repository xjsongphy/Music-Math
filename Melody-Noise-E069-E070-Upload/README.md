# 扩散生成旋律的微扰实验

本目录是 E069 和 E070 的五题听辨版。共 5 条对照音频，每条 33 秒。保留两次实验在 32 个种子上的完整统计，听辨选例仅用于说明和讨论。

**准备参与听辨时，请先读[听感指南](LISTENING.md)，独立记录后再阅读报告。**

## 在线试听和评分（仅仓库成员）

1. 登录有仓库权限的 GitHub 账号，[打开五题版 Codespaces 创建页](https://codespaces.new/xjsongphy/Music-Math/tree/study/noise-perturbation-e069-e070)。检查分支为 `study/noise-perturbation-e069-e070`，选择最小机型并确认用量后创建。如果之前已在该分支创建过环境，可从 [Codespaces 列表](https://github.com/codespaces) 恢复自己的环境。
2. 在网页编辑器的终端中，从仓库根目录运行以下命令。无需安装依赖。

   ```sh
   python3 Melody-Noise-E069-E070-Upload/listen.py
   ```

3. 打开下方 **Ports（端口）** 面板，确认 `8070` 的可见性为 **Private（私有）**，点地球图标在浏览器打开。未列出时点 **Forward a Port** 并输入 `8070`。请保持私有，每位听者单独启动，分享本说明即可。
4. 从首页进入“开始初听”，用“改名”设置听者编号。完成五题，再切换到“跟谱复听”。两轮各自保存。点“导出与合并”选择“当前听者”，下载 CSV、Markdown 和 JSON 备份。
5. 记录只保存在当前浏览器的该站点下，更换环境、浏览器或网址前先导出。完成后在终端按 Ctrl+C，再到 Codespaces 列表停止运行，以免继续计算用量。请勿把听者记录提交至仓库。

GitHub 的文件预览只显示 HTML 源码。若账号无法使用 Codespaces，也可以下载此分支，进入本文件夹后双击 `index.html`。详细说明见 GitHub 的[端口转发指南](https://docs.github.com/en/codespaces/developing-in-a-codespace/forwarding-ports-in-your-codespace)。

## 文件导航

| 入口 | 用途 |
|---|---|
| [本地首页](index.html) | 完整下载目录后，使用浏览器打开 |
| [无谱初听](scores/index.html#blind) | 五题按人记录，单轮连续播放 2 分 45 秒 |
| [跟谱复听](scores/index.html#score) | 逐题回听、循环小节、记录评分与文字分析 |
| [空白评分表](listening/ratings.csv) | 需要手工记录时，每人每轮各存一份 |
| [Markdown 研究材料](REPORT.md) | 直接在仓库中阅读实验设计、统计分析及两组代表性谱例 |
| [浏览器阅读版](REPORT.html) | 离线阅读相同的研究材料 |

## 文件说明

- `listening` 仅含 A3、B1、B4、D1、D4 五个无损 FLAC 对照文件和空白表。编号沿用原实验。
- `scores` 含同步播放器、三张精简对照谱和选例数据。正文展示两张，另一张可在 A3 跟谱时查看。
- `E069` 和 `E070` 含统计图、汇总表、逐种子记录与运行设置。E070 另含配对差值和区间。

网页均使用相对路径。下载后保持子目录结构，在 Edge 或 Chrome 打开 `index.html`。仓库文件预览不运行播放器。请将个人评分与备份另存，避免将其公开。
