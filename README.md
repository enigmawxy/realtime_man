# GNM Studio · 实时数字人语言教练

一个运行在浏览器里的**实时数字人语言陪练**：把 DeepSeek 结构化对话、微软 Edge 语音合成、浏览器端人脸关键点检测和 WebGL 口型驱动整合到**一个 Express 进程**里。你可以和三内置的虚拟导师用中英文对话，也可以**上传自己的照片**生成一个会说话的数字人，刷新或重启后依然能复用。

> 本项目的大模型依赖参考 [`naunce-labs`](../naunce-labs) 项目：LLM 用 DeepSeek（OpenAI 兼容接口，原生 `fetch`，无需厂商 SDK），TTS 用免费的 `msedge-tts`，语音识别用浏览器 Web Speech API。

---

## 一、核心能力

| 能力 | 说明 |
| --- | --- |
| **多轮结构化对话** | DeepSeek `json_object` 模式，一次返回回复、翻译、发音提示、情绪、词汇点、追问建议 |
| **实时语音对话** | 浏览器 STT 识别 → `/live` WebSocket → DeepSeek → TTS 音频分片流式下行 |
| **语音合成** | Edge TTS（免费、无 key），按**回复文本的实际语言**自动匹配中/英音色；失败自动回退浏览器语音 |
| **口型同步** | 音频经 `AnalyserNode` 实时取频谱，驱动 WebGL shader 的张嘴、微笑、眨眼 |
| **上传照片换人像** | 本地 MediaPipe 检测 478 个真实面部关键点，精确定位眼/嘴/下巴，避免口型错位 |
| **人像持久化** | 自定义形象落盘到 `data/tutors/`，刷新 / 重启后自动恢复 |
| **GNM 3D 表情** | 71 个 OpenXR blendshape 通道，支持 PBR / 解剖 / 线框三种渲染与口型肌理特写 |

---

## 二、快速开始

### 环境要求

- Node.js 18+（含 npm）
- Windows 下可直接双击 `start.bat`

### 启动

```bash
npm install          # 首次安装依赖
npm run dev          # 开发模式，默认 http://localhost:3000
```

Windows 用户直接双击 **`start.bat`**：它会自动检查 Node/npm、从 `.env.example` 创建 `.env`、首次安装依赖，并**自动挑选空闲端口**（默认 3000，被占用则递增），HMR 端口取应用端口 +1000，避免多实例冲突。

生产模式：

```bash
npm run build        # 产出 dist/
npm start            # NODE_ENV 未设置时仍为开发托管；设 NODE_ENV=production 则托管 dist/
```

### 配置

复制 `.env.example` 为 `.env`，最关键的是填入 DeepSeek 密钥：

```ini
PORT=3000
DEEPSEEK_API_KEY=sk-xxxx        # 必填，否则 LLM 路由返回 503
DEEPSEEK_BASE_URL=https://api.deepseek.com
DEEPSEEK_MODEL=deepseek-chat

# 可选：Edge TTS 音色映射（免费，无需 key）
EDGE_TTS_VOICE_ZEPHYR=en-US-AriaNeural
EDGE_TTS_VOICE_XIAOYA=zh-CN-XiaoxiaoNeural
```

`start.bat` 首次运行会自动创建 `.env`；请手动填入 `DEEPSEEK_API_KEY` 后**重启服务**。健康接口 `GET /api/health` 可确认 `llm: true`。

---

## 三、技术架构

![GNM Studio 技术架构图](docs/architecture.svg)

整张图自上而下分为四层，右侧箭头标注层间的主数据流：

1. **浏览器前端层** — React 19 + TypeScript + Vite 8。包含右侧控制面板 `StudioDock`（对话 / 课程 / GNM / 架构四个标签）、`RealisticPortraitStage` 的人像 WebGL 渲染、`GnmViewport` 的 3D 头模、`VoiceAudioEngine` 的音频播放与频谱分析、`MediaPipe FaceLandmarker` 的人脸检测，以及 `Web Speech API` 的语音识别。

2. **Express 服务端层** — `server.ts` 单进程、单端口。开发模式下用 Vite 的 `middlewareMode` 把前端嵌入同一进程，生产模式托管 `dist/`。对外暴露 REST API 与 `/live` WebSocket，并负责图片静态服务。

3. **外部 AI 服务** — `DeepSeek`（OpenAI 兼容 `/chat/completions`，原生 `fetch`）负责所有文本生成；`Edge TTS`（`msedge-tts`）负责语音合成，输出 MP3 后本地解码为 24kHz WAV。

4. **本地资源与持久化** — MediaPipe 模型与 wasm 放在 `public/`，浏览器端离线推理；自定义人像落盘到 `data/tutors/index.json` 与 `<id>.jpg`，刷新 / 重启后复用。

**主数据流**：用户输入 → 前端 → 服务端 → DeepSeek 结构化回复 → Edge TTS → 音频引擎播放 → 频谱驱动 WebGL 口型。实时语音通道把麦克风输入换成浏览器 STT 文本，其余链路一致；TTS 失败时服务端发 `tts_failed`，前端改用浏览器语音兜底，保证"一定能出声"。

---

## 四、上传照片换人像流程

![上传照片换人像处理流程](docs/photo-upload-flow.svg)

**这不是换脸，也不是把照片贴上去就完事**。核心是先用真实人脸关键点定位五官，再把照片当纹理、用 WebGL 叠加动效。流程分为五个阶段：

1. **浏览器预处理** — 校验格式（JPG/PNG/WebP），等比居中裁剪到 **896×1200**（与内置导师肖像尺寸完全一致，避免拉伸变形），转 JPEG 质量 0.85 得到 base64。

2. **本地关键点检测** — 用 MediaPipe `FaceLandmarker` 在浏览器本地检测 478 个面部点，映射出眼中心、嘴中心（点 13/14）、下巴（点 152）、嘴宽等，并校验"嘴必须在眼下方"。检测失败会明确提示并中止，**避免口型错位**（如嘴长到"第三只眼"位置）。

3. **服务端人像拟合** — `POST /api/tutor/from-image`。注意：DeepSeek 没有视觉能力，这里用图片哈希 + `mulberry32` 做**确定性启发式**，生成姓名、肤色、发色、瞳色、音色和面部比例 `identity`——同一张照片结果稳定，但不是真正的视觉识别。

4. **组装与落盘** — 前端组装 `TutorProfile`，**用浏览器检测的真实 landmarks 覆盖服务端随机值**；`POST /api/tutors` 把档案写入 `index.json`、人像写入 `<id>.jpg`。保存失败也不影响当前会话。

5. **切换与渲染** — `setTutor` 立即把新形象设为当前数字人，切回 portrait / pbr 机位并重置对话；照片上传为 WebGL 纹理，landmarks 决定口型位置，音频频谱驱动说话时的嘴唇开合。刷新或重启后，`GET /api/tutors` 读取已保存形象并自动设为当前数字人。

---

## 五、API 一览

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| `GET` | `/api/health` | 健康检查，返回 LLM 是否启用、模型名 |
| `POST` | `/api/tutor/chat` | 多轮结构化对话（DeepSeek JSON 模式） |
| `POST` | `/api/tutor/tts` | 语音合成，返回 `{ audioBase64, mimeType }` |
| `POST` | `/api/tutor/from-image` | 人像参数启发式拟合 |
| `GET` | `/api/tutors` | 列出已保存的自定义形象 |
| `POST` | `/api/tutors` | 保存形象（档案 + 图片） |
| `DELETE` | `/api/tutors/:id` | 删除形象（同步删磁盘文件） |
| `GET` | `/api/tutors/asset/:id.jpg` | 已保存人像图片静态服务 |
| `WS` | `/live` | 实时语音对话通道 |

`/live` 消息协议：客户端发 `start` / `update_context` / `text` / `stop`；服务端回 `ready` / `input_transcript` / `output_transcript` / `expression` / `audio`（base64 PCM） / `tts_failed` / `turn_complete` / `error`。

---

## 六、目录结构

```
realtime_man/
├── server.ts                    # Express + WebSocket 服务端（LLM / TTS / 持久化）
├── start.bat                    # Windows 一键启动（自动选端口）
├── vite.config.ts               # Vite 中间件 / HMR 端口配置
├── .env.example / .env          # 环境变量模板 / 实际配置
├── public/
│   ├── models/face_landmarker.task   # MediaPipe 人脸模型
│   └── mediapipe-wasm/                # wasm 推理内核
├── docs/
│   ├── architecture.svg         # 技术架构图
│   └── photo-upload-flow.svg    # 上传处理流程图
├── data/tutors/                 # 运行时生成：自定义形象（已加入 .gitignore）
│   ├── index.json
│   └── <id>.jpg
└── src/
    ├── App.tsx                  # 主应用：状态、上传流程、对话编排
    ├── types.ts                 # 数据类型定义
    ├── audio/voiceEngine.ts     # 音频播放 / 采集 / 频谱分析
    ├── face/landmarks.ts        # MediaPipe 关键点 → PortraitLandmarks 映射
    ├── components/
    │   ├── StudioDock.tsx       # 右侧控制面板
    │   ├── RealisticPortraitStage.tsx  # WebGL 人像口型 shader
    │   └── GnmViewport.tsx      # GNM 3D 头模视口
    └── gnm/                     # GNM 头模、OpenXR blendshape、纹理与预设
```

---

## 七、说明与限制

- **必须配置 `DEEPSEEK_API_KEY`** 才能有真实对话；未配置时 `/api/health` 显示 `llm: false`，对话接口返回 503。
- **照片拟合的姓名 / 肤色 / 发色是确定性猜测**，不是真实视觉分析；五官位置则来自 MediaPipe 真实检测，口型定位准确。可在面板"身份参数"里手动微调。
- **侧脸、遮挡或无清晰人脸**的照片会导致关键点检测失败并提示，此时不会生成形象。
- **TTS 依赖微软免费端点**，偶发抖动已通过重试 + 浏览器语音兜底处理；Edge TTS 正常时口型同步效果最佳，兜底语音不经过音频分析器，口型为模拟节奏。
- `data/` 已加入 `.gitignore`，你的照片不会被误提交。
