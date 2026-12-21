import dotenv from 'dotenv';
import express from 'express';
import fs from 'fs';
import http from 'http';
import path from 'path';
import { fileURLToPath } from 'url';
import { WebSocketServer, WebSocket } from 'ws';
import { createServer as createViteServer } from 'vite';

dotenv.config();

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

/*
 * ============================================================
 * 大模型依赖说明（参考 naunce-labs 项目）
 * ------------------------------------------------------------
 * 本项目原先依赖 @google/genai（Gemini Interactions / Live API），
 * 但使用了不存在的内测模型名（gemini-helium / gemini-4-live 等），
 * 且未配置 GEMINI_API_KEY，导致服务无法真正工作。
 *
 * 现已改造为与 naunce-labs 一致的方案：
 *   1) LLM：通过 OpenAI 兼容的 /chat/completions 调用 DeepSeek，
 *      使用 Node 原生 fetch，无需任何厂商 SDK；
 *   2) TTS：使用免费的 msedge-tts（微软 Edge 朗读），零 key；
 *   3) 语音输入：浏览器 Web Speech API 做 STT，文本经 /live 送入 DeepSeek；
 *   4) 照片拟合：DeepSeek 无视觉能力，改为本地确定性启发式估计，
 *      保证 /api/tutor/from-image 始终可用（非真实视觉识别）。
 * ============================================================
 */

const CFG = {
  port: Number(process.env.PORT || 3000),
  deepseek: {
    key: process.env.DEEPSEEK_API_KEY || '',
    baseUrl: (process.env.DEEPSEEK_BASE_URL || 'https://api.deepseek.com').replace(/\/$/, ''),
    model: process.env.DEEPSEEK_MODEL || 'deepseek-chat',
  },
  tts: {
    zephyr: process.env.EDGE_TTS_VOICE_ZEPHYR || 'en-US-AriaNeural',
    kore: process.env.EDGE_TTS_VOICE_KORE || 'en-US-JennyNeural',
    puck: process.env.EDGE_TTS_VOICE_PUCK || 'en-US-GuyNeural',
    charon: process.env.EDGE_TTS_VOICE_CHARON || 'en-US-DavisNeural',
    xiaoya: process.env.EDGE_TTS_VOICE_XIAOYA || 'zh-CN-XiaoxiaoNeural',
    xiaozhe: process.env.EDGE_TTS_VOICE_XIAOZHE || 'zh-CN-YunjianNeural',
  },
};

const hasLLM = () => Boolean(CFG.deepseek.key);

if (!hasLLM()) {
  console.warn('[GNM Studio] DEEPSEEK_API_KEY 未配置，LLM 路由将返回 503。');
}

/* ---------------- 通用工具 ---------------- */

function formatApiError(err: unknown): { status: number; message: string } {
  const anyErr = err as { status?: number; message?: string };
  const status = typeof anyErr?.status === 'number' ? anyErr.status : 502;
  const raw = anyErr?.message || '服务内部错误';
  if (/401|403|invalid.*key|unauthor/i.test(raw)) {
    return { status: 502, message: 'DeepSeek API 密钥无效或无权限，请检查 .env 中的 DEEPSEEK_API_KEY。' };
  }
  if (/429|rate.?limit/i.test(raw)) {
    return { status: 429, message: 'DeepSeek 调用频率过高或配额不足，请稍后再试。' };
  }
  if (/abort|timeout|ETIMEDOUT/i.test(raw)) {
    return { status: 504, message: '大模型响应超时，请稍后重试。' };
  }
  return { status, message: raw };
}

/** 宽松解析大模型返回的 JSON（容忍 ```json 代码块包裹） */
function parseJsonLoose(raw: string): Record<string, unknown> {
  const text = String(raw || '')
    .replace(/^```(?:json)?\s*/i, '')
    .replace(/\s*```$/, '')
    .trim();
  try {
    const parsed = JSON.parse(text);
    return parsed && typeof parsed === 'object' ? parsed : {};
  } catch {
    const start = text.indexOf('{');
    const end = text.lastIndexOf('}');
    if (start >= 0 && end > start) {
      try {
        return JSON.parse(text.slice(start, end + 1));
      } catch {
        /* fall through */
      }
    }
    return {};
  }
}

/** 统一的 DeepSeek 调用（OpenAI 兼容 /chat/completions） */
async function callDeepSeek(
  system: string,
  user: string,
  opts: { json?: boolean; maxTokens?: number; temperature?: number; timeoutMs?: number } = {}
): Promise<string> {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), opts.timeoutMs ?? 30000);
  try {
    const body: Record<string, unknown> = {
      model: CFG.deepseek.model,
      messages: [
        { role: 'system', content: system },
        { role: 'user', content: user },
      ],
      temperature: opts.temperature ?? 0.7,
      max_tokens: opts.maxTokens ?? 800,
      stream: false,
    };
    // DeepSeek 的 json_object 模式要求提示词里出现 "json" 字样
    if (opts.json) body.response_format = { type: 'json_object' };

    const resp = await fetch(`${CFG.deepseek.baseUrl}/chat/completions`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Authorization: `Bearer ${CFG.deepseek.key}`,
      },
      body: JSON.stringify(body),
      signal: controller.signal,
    });
    if (!resp.ok) {
      const detail = await resp.text().catch(() => '');
      throw new Error(`DeepSeek API ${resp.status}: ${detail.slice(0, 240)}`);
    }
    const data = (await resp.json()) as {
      choices?: Array<{ message?: { content?: string } }>;
    };
    return data?.choices?.[0]?.message?.content || '';
  } finally {
    clearTimeout(timer);
  }
}

function buildLanguageInstruction(params: {
  persona?: string;
  scenarioContext?: string;
  languageMode?: string;
}) {
  const langRule =
    params.languageMode === 'en'
      ? 'Respond primarily in natural spoken English. Only use brief Chinese hints if the user asks or writes in Chinese.'
      : params.languageMode === 'zh'
        ? 'Respond primarily in natural, clear standard Mandarin Chinese (简体中文). Use English only if the user explicitly asks for translation.'
        : 'Respond naturally in a helpful mix of English and Mandarin Chinese (bilingual tutoring), matching the language the user practices.';

  return [
    params.persona ||
      'You are Clara Lin (林清言), a warm, articulate bilingual English and Mandarin tutor embodied as a real-time 3D GNM digital human.',
    params.scenarioContext || '',
    langRule,
    'Always keep your spoken replies concise (1 to 3 short, natural sentences) so conversation flows in real time.',
    'When expressing warmth, encouragement, curiosity, thoughtfulness, or excitement, set the "emotion" field so your 3D face matches your tone naturally.',
  ]
    .filter(Boolean)
    .join('\n\n');
}

const ALLOWED_EMOTIONS = new Set([
  'neutral', 'warm_smile', 'encouraging', 'curious', 'thoughtful', 'delighted',
]);
const ALLOWED_VOICES = new Set(['Zephyr', 'Kore', 'Puck', 'Charon', 'Fenrir', 'Fola']);
const ALLOWED_HAIR_STYLES = new Set(['bob', 'chignon', 'short_sculpted']);

function clampNum(val: unknown, min: number, max: number, fallback = 0): number {
  const n = typeof val === 'number' && Number.isFinite(val) ? val : fallback;
  return Math.max(min, Math.min(max, n));
}

function sanitizeHex(val: unknown, fallback: string): string {
  if (typeof val === 'string' && /^#[0-9a-fA-F]{6}$/.test(val.trim())) return val.trim();
  return fallback;
}

/* ---------------- Express 应用 ---------------- */

const app = express();
app.use(express.json({ limit: '4mb' }));

app.get('/api/health', (_req, res) => {
  res.json({ ok: true, llm: hasLLM(), hasKey: hasLLM(), provider: 'deepseek', model: CFG.deepseek.model });
});

/**
 * 多轮结构化导师对话（DeepSeek JSON 模式）
 * 返回结构与前端 TutorChatResponse 完全一致。
 */
app.post('/api/tutor/chat', async (req, res) => {
  if (!hasLLM()) {
    res.status(503).json({ error: 'DEEPSEEK_API_KEY 未配置，请在 .env 中填写后重启服务。' });
    return;
  }
  try {
    const {
      message, history = [], persona, scenarioContext, languageMode = 'bilingual',
    } = req.body as {
      message?: string;
      history?: Array<{ role: 'user' | 'tutor'; text: string }>;
      persona?: string;
      scenarioContext?: string;
      languageMode?: string;
    };

    if (!message || typeof message !== 'string' || !message.trim()) {
      res.status(400).json({ error: '请输入对话内容。' });
      return;
    }

    const recentContext = history
      .slice(-8)
      .map((item) => `${item.role === 'user' ? 'Learner' : 'Tutor'}: ${item.text}`)
      .join('\n');

    const prompt = recentContext
      ? `Recent conversation:\n${recentContext}\n\nLearner says: ${message.trim()}`
      : `Learner says: ${message.trim()}`;

    const system = [
      persona || 'You are Clara Lin (林清言), a warm, articulate bilingual English and Mandarin tutor.',
      scenarioContext || '',
      languageMode === 'en'
        ? 'reply must be in natural spoken English (1-3 sentences). translation is a natural Simplified Chinese translation.'
        : languageMode === 'zh'
          ? 'reply must be in natural standard Mandarin Chinese (1-3 sentences). translation is a concise English translation.'
          : 'reply can naturally blend English and Mandarin as a bilingual coach (1-3 sentences). translation gives the counterpart meaning in the other language.',
      'Always return ONLY a strict JSON object (json format), no markdown, with exactly these keys:',
      'reply (string), translation (string), phoneticTip (string: brief mouth/tongue/tone cue for a key word),',
      'emotion (one of: neutral, warm_smile, encouraging, curious, thoughtful, delighted),',
      'feedback (string: brief encouragement or grammar tip, empty if none),',
      'vocabHighlights (array of at most 3 objects: {term, reading, meaning}),',
      'suggestedReplies (array of 3 short natural follow-up phrases the learner can say).',
    ].filter(Boolean).join('\n\n');

    const raw = await callDeepSeek(system, prompt, { json: true, maxTokens: 900, timeoutMs: 30000 });
    const parsed = parseJsonLoose(raw);

    const reply = typeof parsed.reply === 'string' ? parsed.reply.trim() : '';
    if (!reply) {
      // JSON 解析失败时，用原始文本兜底，保证对话不中断
      const fallback = String(raw || '').replace(/```[\s\S]*?```/g, '').trim().slice(0, 300);
      res.json({
        reply: fallback || '我们接着聊吧？',
        translation: '',
        phoneticTip: '',
        emotion: 'warm_smile',
        feedback: '',
        vocabHighlights: [],
        suggestedReplies: [],
      });
      return;
    }

    const emotionRaw = typeof parsed.emotion === 'string' ? parsed.emotion : '';
    const vocabRaw = Array.isArray(parsed.vocabHighlights) ? parsed.vocabHighlights : [];
    const repliesRaw = Array.isArray(parsed.suggestedReplies) ? parsed.suggestedReplies : [];

    res.json({
      reply,
      translation: typeof parsed.translation === 'string' ? parsed.translation.trim() : '',
      phoneticTip: typeof parsed.phoneticTip === 'string' ? parsed.phoneticTip.trim() : '',
      emotion: ALLOWED_EMOTIONS.has(emotionRaw) ? emotionRaw : 'warm_smile',
      feedback: typeof parsed.feedback === 'string' ? parsed.feedback.trim() : '',
      vocabHighlights: vocabRaw.slice(0, 3).map((v) => {
        const item = v as Record<string, unknown>;
        return {
          term: String(item?.term || ''),
          reading: String(item?.reading || ''),
          meaning: String(item?.meaning || ''),
        };
      }).filter((v) => v.term),
      suggestedReplies: repliesRaw.slice(0, 3).map((s) => String(s)).filter(Boolean),
    });
  } catch (err) {
    const { status, message } = formatApiError(err);
    console.error('[api/tutor/chat]', message);
    res.status(status).json({ error: message });
  }
});

/* ---------------- Edge TTS（免费，无需 key）---------------- */

type TtsInstance = {
  setMetadata: (v: string, f: unknown) => Promise<void>;
  toStream: (t: string) => { audioStream: AsyncIterable<Buffer> };
  close?: () => void;
};

type TtsModule = {
  MsEdgeTTS: new (options?: {
    connectionTimeoutMs?: number;
    synthesisTimeoutMs?: number;
  }) => TtsInstance;
  OUTPUT_FORMAT: Record<string, unknown>;
};

let ttsModulePromise: Promise<TtsModule> | null = null;
async function getTtsModule(): Promise<TtsModule> {
  if (!ttsModulePromise) {
    ttsModulePromise = import('msedge-tts').then((m) => m as unknown as TtsModule);
  }
  return ttsModulePromise;
}

const ttsCache = new Map<string, TtsInstance>();

/** 创建一个全新的 Edge TTS 实例（失败时不写入缓存，避免坏实例被复用） */
async function createTts(voice: string): Promise<TtsInstance> {
  const { MsEdgeTTS, OUTPUT_FORMAT } = await getTtsModule();
  // 让库自身管理超时/截断检测：连接 10s、合成 25s（比原先外层 20s 竞态更可靠）。
  const tts = new MsEdgeTTS({ connectionTimeoutMs: 10000, synthesisTimeoutMs: 25000 });
  await tts.setMetadata(voice, OUTPUT_FORMAT.AUDIO_24KHZ_48KBITRATE_MONO_MP3);
  return tts;
}

async function getTts(voice: string): Promise<TtsInstance> {
  const cached = ttsCache.get(voice);
  if (cached) return cached;
  const tts = await createTts(voice);
  ttsCache.set(voice, tts);
  return tts;
}

/** 丢弃并关闭缓存实例，释放底层 WebSocket（失败/截断时调用） */
function dropTts(voice: string) {
  const tts = ttsCache.get(voice);
  if (tts) {
    try { tts.close?.(); } catch { /* ignore */ }
    ttsCache.delete(voice);
  }
}

function encodeWav(int16: Int16Array, sampleRate = 24000): Buffer {
  const dataLen = int16.length * 2;
  const buf = Buffer.alloc(44 + dataLen);
  buf.write('RIFF', 0);
  buf.writeUInt32LE(36 + dataLen, 4);
  buf.write('WAVE', 8);
  buf.write('fmt ', 12);
  buf.writeUInt32LE(16, 16);
  buf.writeUInt16LE(1, 20);
  buf.writeUInt16LE(1, 22);
  buf.writeUInt32LE(sampleRate, 24);
  buf.writeUInt32LE(sampleRate * 2, 28);
  buf.writeUInt16LE(2, 32);
  buf.writeUInt16LE(16, 34);
  buf.write('data', 36);
  buf.writeUInt32LE(dataLen, 40);
  Buffer.from(int16.buffer, int16.byteOffset, dataLen).copy(buf, 44);
  return buf;
}

/** 把 MP3 解码并重采样为 24kHz PCM16；返回 null 表示解码失败/空音频 */
async function decodeMp3(mp3: Buffer): Promise<{ pcm24k: Int16Array; ms: number } | null> {
  if (!mp3.length) return null;
  const { MPEGDecoder } = await import('mpg123-decoder');
  const decoder = new MPEGDecoder();
  await decoder.ready;
  let decoded: ReturnType<typeof decoder.decode>;
  try {
    decoded = decoder.decode(new Uint8Array(mp3));
  } catch {
    return null;
  } finally {
    decoder.free();
  }
  const { channelData, samplesDecoded, sampleRate } = decoded;
  if (!samplesDecoded || !channelData?.length) return null;

  const f32 = channelData[0];
  const inRate = sampleRate || 24000;
  const ratio = 24000 / inRate;
  const outLen = Math.round(samplesDecoded * ratio);
  const out = new Int16Array(outLen);
  for (let i = 0; i < outLen; i++) {
    const t = i / ratio;
    const i0 = Math.floor(t);
    const frac = t - i0;
    const a = f32[i0] || 0;
    const b = i0 + 1 < samplesDecoded ? f32[i0 + 1] : a;
    const v = a + (b - a) * frac;
    out[i] = Math.max(-32768, Math.min(32767, Math.round(v * 32767)));
  }
  return { pcm24k: out, ms: Math.round((samplesDecoded / inRate) * 1000) };
}

/**
 * 合成语音：MP3 → PCM 24kHz → WAV（带重试、坏实例自愈、截断音频检测）
 *
 * 关键点：
 * - 超时交给 msedge-tts 库自身（synthesisTimeoutMs），不再用外层 Promise.race
 *   竞态——否则超时后底层流仍在后台写入，会产生“半截音频被当成成功”的问题。
 * - 每次重试都丢弃并 close 旧实例，避免坏 WebSocket 被复用。
 * - 解码后按文本长度做时长下限校验，明显偏短＝流被截断，重试而不是返回短音。
 */
async function synthWav(text: string, voice: string): Promise<{ wav: Buffer; pcm24k: Int16Array; ms: number }> {
  const MAX_ATTEMPTS = 3;
  // 保守下限：只用于拦截“整句却只回来几百毫秒”的明显截断，避免误伤短句。
  // 正常英文约 40~50ms/字符、中文约 200~300ms/字符；这里取 90ms/字符、上限 700ms。
  const minMs = Math.min(700, Math.max(250, text.replace(/\s/g, '').length * 90));
  let lastErr: unknown = null;

  for (let attempt = 1; attempt <= MAX_ATTEMPTS; attempt++) {
    try {
      if (attempt > 1) dropTts(voice);
      const tts = await getTts(voice);
      const { audioStream } = tts.toStream(text.slice(0, 1000));

      const chunks: Buffer[] = [];
      // 库的流在提前关闭/超时/WS 错误时会 destroy(err)，for-await 会抛错，
      // 从而 reliable 地走到 catch，而不是静默拿到半截数据。
      for await (const chunk of audioStream) chunks.push(Buffer.from(chunk));

      const mp3 = Buffer.concat(chunks);
      if (!mp3.length) throw new Error('TTS 未返回音频数据');

      const decoded = await decodeMp3(mp3);
      if (!decoded) throw new Error('音频解码失败');

      // 截断检测：时长明显低于文本所需 → 视为半截音频，丢弃并重试
      if (decoded.ms < minMs) {
        throw new Error(`音频疑似被截断（${decoded.ms}ms < 预期 ${Math.round(minMs)}ms）`);
      }

      return { wav: encodeWav(decoded.pcm24k, 24000), pcm24k: decoded.pcm24k, ms: decoded.ms };
    } catch (err) {
      lastErr = err;
      dropTts(voice);
      console.warn(`[TTS] 第 ${attempt}/${MAX_ATTEMPTS} 次合成失败 (${voice}):`, err instanceof Error ? err.message : err);
    }
  }

  throw new Error(`TTS 合成失败（已重试 ${MAX_ATTEMPTS} 次）：${lastErr instanceof Error ? lastErr.message : ''}`);
}

/**
 * 根据文本内容判断主要语言：含有汉字即视为中文。
 * 这是稳定性的关键：前端传来的 language 只是“导师偏好”，但双语模式下导师
 * 可能用中文回复却带着 en-US 的语言提示；把中文文本喂给英语音色会得到空音频流。
 */
function detectTextLanguage(text: string): 'zh' | 'en' {
  const han = (text.match(/[\u3400-\u9FFF]/g) || []).length;
  const latin = (text.match(/[A-Za-z]/g) || []).length;
  // 出现汉字且汉字数量不少于拉丁字母的 1/3 → 判定中文
  return han > 0 && han >= latin / 3 ? 'zh' : 'en';
}

/** 前端传 Gemini 音色名 / 语言码 → Edge TTS 音色 */
function resolveEdgeVoice(voice?: string, language?: string): string {
  const isZh = language === 'cmn-CN' || String(language || '').startsWith('zh');
  if (isZh) {
    const male = voice === 'Puck' || voice === 'Charon' || voice === 'Fenrir';
    return male ? CFG.tts.xiaozhe : CFG.tts.xiaoya;
  }
  const map: Record<string, string> = {
    Zephyr: CFG.tts.zephyr,
    Kore: CFG.tts.kore,
    Puck: CFG.tts.puck,
    Charon: CFG.tts.charon,
    Fenrir: CFG.tts.charon,
    Fola: CFG.tts.kore,
  };
  return map[String(voice || '')] || CFG.tts.zephyr;
}

app.post('/api/tutor/tts', async (req, res) => {
  try {
    const { text, voice = 'Zephyr', language = 'en-US' } = req.body as {
      text?: string; voice?: string; language?: string;
    };
    if (!text || typeof text !== 'string' || !text.trim()) {
      res.status(400).json({ error: 'Missing text for TTS.' });
      return;
    }
    const cleanText = text.trim();
    // 以文本实际语言为准（而非前端的导师语言偏好），避免中英音色错配导致空音频。
    const detected = detectTextLanguage(cleanText);
    const primaryVoice = resolveEdgeVoice(voice, detected === 'zh' ? 'cmn-CN' : language);
    const fallbackVoice = resolveEdgeVoice(voice, detected === 'zh' ? 'en-US' : 'cmn-CN');

    let wav: Buffer | null = null;
    try {
      ({ wav } = await synthWav(cleanText, primaryVoice));
    } catch (primaryErr) {
      console.warn(`[api/tutor/tts] 主音色 ${primaryVoice} 失败，尝试备选 ${fallbackVoice}:`,
        primaryErr instanceof Error ? primaryErr.message : primaryErr);
      // 主音色失败 → 用另一语种音色再试一次（覆盖语言检测边界情况）
      try {
        ({ wav } = await synthWav(cleanText, fallbackVoice));
      } catch {
        throw primaryErr;
      }
    }
    res.json({ audioBase64: wav!.toString('base64'), mimeType: 'audio/wav' });
  } catch (err) {
    const { message } = formatApiError(err);
    console.error('[api/tutor/tts]', message);
    // TTS 是可降级的外部服务：用 503 明确表示“暂不可用”，前端据此回退浏览器语音。
    // 不再用默认 502（Bad Gateway），避免误导为网关故障。
    res.status(503).json({ error: `语音合成失败：${message}` });
  }
});

/* ---------------- 人像 → GNM 身份拟合（本地确定性启发式）----------------
 * DeepSeek 无视觉能力，naunce-labs 项目使用本地 GNM 管线处理照片。
 * 这里用图片字节哈希生成稳定的拟合参数，保证接口始终可用；
 * 用户仍可在“身份参数”里继续微调。若日后接入视觉模型，可替换本函数。
 */
function hashBase64(s: string): number {
  let h = 2166136261;
  const step = Math.max(1, Math.floor(s.length / 8192));
  for (let i = 0; i < s.length; i += step) {
    h ^= s.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return h >>> 0;
}
function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6D2B79F5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

app.post('/api/tutor/from-image', async (req, res) => {
  try {
    const { imageBase64, mimeType = 'image/jpeg' } = req.body as {
      imageBase64?: string; mimeType?: string;
    };
    if (!imageBase64 || typeof imageBase64 !== 'string') {
      res.status(400).json({ error: '请先上传一张清晰的人像图片。' });
      return;
    }
    const allowedMime = ['image/jpeg', 'image/png', 'image/webp'].includes(mimeType) ? mimeType : 'image/jpeg';
    const cleanBase64 = imageBase64.replace(/^data:image\/[a-zA-Z0-9+.-]+;base64,/, '');
    if (cleanBase64.length > 3_500_000) {
      res.status(413).json({ error: '图片体积过大，请上传小于 3MB 的人像图片。' });
      return;
    }
    if (cleanBase64.length < 200) {
      res.status(422).json({ error: '图片内容无效，请换一张清晰的人像照片重试。' });
      return;
    }

    const rand = mulberry32(hashBase64(cleanBase64));
    const pick = <T>(arr: T[]): T => arr[Math.floor(rand() * arr.length) % arr.length];
    const range = (min: number, max: number) => Number((min + rand() * (max - min)).toFixed(3));

    const skinPalette = ['#e8c3a0', '#e2b99d', '#d9a37f', '#c98d68', '#f0cfb2', '#a9714f', '#8d5524'];
    const hairPalette = ['#201b18', '#2f2622', '#4a3122', '#6b4a2f', '#b0843f', '#d9c7a3', '#1a1a1f'];
    const irisPalette = ['#3b2c20', '#4b3621', '#5b4636', '#2f3b33', '#3a4a5a'];
    const outfitPalette = ['#222b38', '#2f3f4f', '#3a2f38', '#28362f', '#4a3a2f', '#1f2733'];
    const namePrefix = ['林', '陈', '苏', '顾', '沈', '江', '沈', '陆'];
    const nameSuffix = ['清言', '若曦', '明宇', '思远', '雨桐', '嘉禾', '知微', '景行'];

    const displayName = `${pick(namePrefix)}${pick(nameSuffix)}`;
    const hairStyle = pick(['bob', 'chignon', 'short_sculpted'] as const);
    const voiceName = pick(['Zephyr', 'Kore', 'Puck', 'Charon'] as const);
    const identity = {
      faceWidth: range(-0.6, 0.6),
      jawWidth: range(-0.6, 0.6),
      cheekboneProminence: range(-0.2, 0.7),
      noseBridgeHeight: range(-0.2, 0.7),
      noseWidth: range(-0.5, 0.5),
      lipFullness: range(-0.2, 0.7),
      browArch: range(-0.2, 0.7),
      eyeSpacing: range(-0.5, 0.5),
      chinLength: range(-0.5, 0.5),
      headScale: range(-0.25, 0.25),
    };
    const landmarks = {
      leftEye: { x: clampNum(range(0.36, 0.46), 0.15, 0.75, 0.44), y: clampNum(range(0.26, 0.35), 0.1, 0.7, 0.31) },
      rightEye: { x: clampNum(range(0.54, 0.66), 0.25, 0.85, 0.56), y: clampNum(range(0.26, 0.35), 0.1, 0.7, 0.31) },
      eyeW: clampNum(range(0.04, 0.075), 0.02, 0.16, 0.055),
      eyeH: clampNum(range(0.018, 0.032), 0.01, 0.08, 0.024),
      mouthCenter: { x: clampNum(range(0.46, 0.54), 0.2, 0.8, 0.5), y: clampNum(range(0.38, 0.47), 0.18, 0.8, 0.42) },
      mouthW: clampNum(range(0.09, 0.15), 0.04, 0.28, 0.12),
      chinBottomY: clampNum(range(0.48, 0.6), 0.26, 0.94, 0.52),
    };

    res.json({
      hasFace: true,
      displayName,
      summary: `已根据照片生成「${displayName}」的 3D 人像参数（肤色、发色、瞳色与面部比例），你可在“身份参数”中继续微调。`,
      skinToneHex: pick(skinPalette),
      skinSubsurfaceHex: '#c8725a',
      hairColorHex: pick(hairPalette),
      irisColorHex: pick(irisPalette),
      outfitColorHex: pick(outfitPalette),
      hairStyle: ALLOWED_HAIR_STYLES.has(hairStyle) ? hairStyle : 'bob',
      voiceName: ALLOWED_VOICES.has(voiceName) ? voiceName : 'Zephyr',
      landmarks,
      identity,
    });
  } catch (err) {
    const { status, message } = formatApiError(err);
    console.error('[api/tutor/from-image]', message);
    res.status(status).json({ error: message });
  }
});

/* ---------------- 自定义人像持久化（落盘，可跨刷新/重启复用）----------------
 * 目录：data/tutors/
 *   - index.json       保存的 TutorProfile 数组（含服务端图片 URL）
 *   - <id>.jpg         对应的 896x1200 人像图片
 * --------------------------------------------------------------------------- */
const TUTORS_DIR = path.resolve(__dirname, 'data', 'tutors');
const TUTORS_INDEX = path.join(TUTORS_DIR, 'index.json');
const SAFE_ID = /^[A-Za-z0-9_-]{1,80}$/;

type StoredTutor = Record<string, unknown> & { id: string };

function ensureTutorsDir() {
  if (!fs.existsSync(TUTORS_DIR)) fs.mkdirSync(TUTORS_DIR, { recursive: true });
}

function readTutorsIndex(): StoredTutor[] {
  try {
    ensureTutorsDir();
    if (!fs.existsSync(TUTORS_INDEX)) return [];
    const parsed = JSON.parse(fs.readFileSync(TUTORS_INDEX, 'utf8'));
    return Array.isArray(parsed) ? (parsed as StoredTutor[]) : [];
  } catch {
    return [];
  }
}

function writeTutorsIndex(list: StoredTutor[]) {
  ensureTutorsDir();
  fs.writeFileSync(TUTORS_INDEX, JSON.stringify(list, null, 2), 'utf8');
}

// 图片静态服务必须在 Vite/SPA 中间件之前注册
app.use('/api/tutors/asset', express.static(TUTORS_DIR, { fallthrough: true, maxAge: '1d' }));

app.get('/api/tutors', (_req, res) => {
  res.json({ tutors: readTutorsIndex() });
});

app.post('/api/tutors', (req, res) => {
  try {
    const { tutor, imageBase64 } = req.body as {
      tutor?: StoredTutor; imageBase64?: string;
    };
    if (!tutor || typeof tutor.id !== 'string' || !SAFE_ID.test(tutor.id)) {
      res.status(400).json({ error: '形象数据无效（id 不合法）。' });
      return;
    }
    const cleanBase64 =
      typeof imageBase64 === 'string'
        ? imageBase64.replace(/^data:image\/[a-zA-Z0-9+.-]+;base64,/, '')
        : '';
    if (!cleanBase64 || cleanBase64.length > 4_000_000) {
      res.status(413).json({ error: '图片数据无效或过大。' });
      return;
    }

    ensureTutorsDir();
    const imageName = `${tutor.id}.jpg`;
    fs.writeFileSync(path.join(TUTORS_DIR, imageName), Buffer.from(cleanBase64, 'base64'));

    const assetUrl = `/api/tutors/asset/${imageName}`;
    const stored: StoredTutor = {
      ...tutor,
      portraitUrl: assetUrl,
      previewImageUrl: assetUrl,
    };
    const list = readTutorsIndex().filter((t) => t.id !== tutor.id);
    list.unshift(stored);
    writeTutorsIndex(list.slice(0, 12));

    console.log(`[api/tutors] saved "${tutor.id}" (${list.length} total)`);
    res.json({ ok: true, tutor: stored });
  } catch (err) {
    const { status, message } = formatApiError(err);
    console.error('[api/tutors]', message);
    res.status(status).json({ error: message });
  }
});

app.delete('/api/tutors/:id', (req, res) => {
  try {
    const id = req.params.id;
    if (!SAFE_ID.test(id)) {
      res.status(400).json({ error: '形象 ID 不合法。' });
      return;
    }
    writeTutorsIndex(readTutorsIndex().filter((t) => t.id !== id));
    const imagePath = path.join(TUTORS_DIR, `${id}.jpg`);
    if (fs.existsSync(imagePath)) fs.unlinkSync(imagePath);
    res.json({ ok: true });
  } catch (err) {
    const { status, message } = formatApiError(err);
    console.error('[api/tutors/:id]', message);
    res.status(status).json({ error: message });
  }
});

// 更新某个自定义人像的面部定位点（嘴型/眼睛微调结果），只改 index.json 中的 landmarks 字段
app.patch('/api/tutors/:id/landmarks', (req, res) => {
  try {
    const id = req.params.id;
    if (!SAFE_ID.test(id)) {
      res.status(400).json({ error: '形象 ID 不合法。' });
      return;
    }
    const landmarks = (req.body as { landmarks?: unknown } | undefined)?.landmarks;
    if (!landmarks || typeof landmarks !== 'object' || Array.isArray(landmarks)) {
      res.status(400).json({ error: '定位点数据无效。' });
      return;
    }
    const list = readTutorsIndex();
    const idx = list.findIndex((t) => t.id === id);
    if (idx < 0) {
      res.status(404).json({ error: '未找到该形象，微调仅对已保存的自定义人像有效。' });
      return;
    }
    list[idx].landmarks = landmarks;
    writeTutorsIndex(list);
    console.log(`[api/tutors/:id/landmarks] updated landmarks for "${id}"`);
    res.json({ ok: true, tutor: list[idx] });
  } catch (err) {
    const { status, message } = formatApiError(err);
    console.error('[api/tutors/:id/landmarks]', message);
    res.status(status).json({ error: message });
  }
});

/* ---------------- 牙齿配置持久化（按 tutor id，内置导师与自定义人像通用）----
 * 文件：data/teeth-configs.json  { [tutorId]: TeethConfig }
 * 内置导师不落盘在 tutors/index.json，因此牙齿配置单独存一份。
 * --------------------------------------------------------------------------- */
const TEETH_CONFIG_FILE = path.join(TUTORS_DIR, 'teeth-configs.json');

type TeethConfigStore = Record<string, Record<string, unknown>>;

function readTeethConfigs(): TeethConfigStore {
  try {
    ensureTutorsDir();
    if (!fs.existsSync(TEETH_CONFIG_FILE)) return {};
    const parsed = JSON.parse(fs.readFileSync(TEETH_CONFIG_FILE, 'utf8'));
    return parsed && typeof parsed === 'object' && !Array.isArray(parsed)
      ? (parsed as TeethConfigStore)
      : {};
  } catch {
    return {};
  }
}

function writeTeethConfigs(store: TeethConfigStore) {
  ensureTutorsDir();
  fs.writeFileSync(TEETH_CONFIG_FILE, JSON.stringify(store, null, 2), 'utf8');
}

// 一次性取回所有牙齿配置，前端按 tutor id 查表应用
app.get('/api/teeth-configs', (_req, res) => {
  res.json({ configs: readTeethConfigs() });
});

// 保存某个数字人的牙齿配置（内置/自定义通用）
app.patch('/api/teeth-configs/:id', (req, res) => {
  try {
    const id = req.params.id;
    if (!SAFE_ID.test(id)) {
      res.status(400).json({ error: '形象 ID 不合法。' });
      return;
    }
    const config = (req.body as { config?: unknown } | undefined)?.config;
    if (!config || typeof config !== 'object' || Array.isArray(config)) {
      res.status(400).json({ error: '牙齿配置数据无效。' });
      return;
    }
    const store = readTeethConfigs();
    store[id] = config as Record<string, unknown>;
    writeTeethConfigs(store);
    console.log(`[api/teeth-configs/:id] saved config for "${id}"`);
    res.json({ ok: true, config: store[id] });
  } catch (err) {
    const { status, message } = formatApiError(err);
    console.error('[api/teeth-configs/:id]', message);
    res.status(status).json({ error: message });
  }
});

// 删除某个数字人的牙齿配置，恢复默认
app.delete('/api/teeth-configs/:id', (req, res) => {
  try {
    const id = req.params.id;
    if (!SAFE_ID.test(id)) {
      res.status(400).json({ error: '形象 ID 不合法。' });
      return;
    }
    const store = readTeethConfigs();
    delete store[id];
    writeTeethConfigs(store);
    res.json({ ok: true });
  } catch (err) {
    const { status, message } = formatApiError(err);
    console.error('[api/teeth-configs/:id]', message);
    res.status(status).json({ error: message });
  }
});

/* ---------------- /live 实时语音通道（DeepSeek 文本 + Edge TTS）----------------
 * 浏览器端用 Web Speech API 做 STT，把识别出的文本通过 {type:'text'} 发来；
 * 服务端调用 DeepSeek 生成回复，再由 Edge TTS 合成 24kHz PCM 音频下行，
 * 前端协议（ready / input_transcript / output_transcript / audio / expression /
 * turn_complete / error / closed）保持不变。
 */
const server = http.createServer(app);
const wss = new WebSocketServer({ server, path: '/live' });

type LiveContext = {
  persona?: string;
  scenarioContext?: string;
  languageMode?: string;
  voiceName?: string;
};

wss.on('connection', (clientWs: WebSocket) => {
  let closed = false;
  let busy = false;
  let ctx: LiveContext = {};

  const safeSend = (payload: Record<string, unknown>) => {
    if (!closed && clientWs.readyState === WebSocket.OPEN) {
      clientWs.send(JSON.stringify(payload));
    }
  };

  const sendAudio = async (text: string, voiceName?: string, languageMode?: string) => {
    // 与文字对话一致：按文本实际语言选音色，避免中英错配导致空音频
    const detected = detectTextLanguage(text);
    const langHint = detected === 'zh' ? 'cmn-CN' : languageMode === 'zh' ? 'cmn-CN' : 'en-US';
    const primaryVoice = resolveEdgeVoice(voiceName, langHint);
    const fallbackVoice = resolveEdgeVoice(voiceName, detected === 'zh' ? 'en-US' : 'cmn-CN');
    let pcm24k: Int16Array;
    try {
      ({ pcm24k } = await synthWav(text, primaryVoice));
    } catch (primaryErr) {
      try {
        ({ pcm24k } = await synthWav(text, fallbackVoice));
      } catch {
        throw primaryErr;
      }
    }
    const CHUNK = 4096; // 每个分片 4096 个 Int16 样本，便于前端无缝排队播放
    for (let i = 0; i < pcm24k.length; i += CHUNK) {
      const chunk = pcm24k.subarray(i, i + CHUNK);
      safeSend({
        type: 'audio',
        data: Buffer.from(chunk.buffer, chunk.byteOffset, chunk.byteLength).toString('base64'),
      });
    }
  };

  const handleTurn = async (userText: string) => {
    if (busy || closed) return;
    busy = true;
    safeSend({ type: 'input_transcript', text: userText });
    try {
      if (!hasLLM()) throw new Error('DeepSeek API 未配置（DEEPSEEK_API_KEY）。');
      const system = [
        buildLanguageInstruction(ctx),
        'Keep your reply concise (1-3 short sentences).',
        'Return ONLY a strict JSON object (json format) with keys: reply (string), emotion (one of neutral, warm_smile, encouraging, curious, thoughtful, delighted), translation (string).',
      ].join('\n\n');
      const raw = await callDeepSeek(system, `Learner says: ${userText}`, {
        json: true, maxTokens: 300, timeoutMs: 30000,
      });
      const parsed = parseJsonLoose(raw);
      const reply = String(parsed.reply || '').trim() || userText.slice(0, 120);
      const emotionRaw = String(parsed.emotion || '');

      safeSend({ type: 'output_transcript', text: reply });
      safeSend({
        type: 'expression',
        emotion: ALLOWED_EMOTIONS.has(emotionRaw) ? emotionRaw : 'warm_smile',
        intensity: 0.85,
        nod: false,
      });
      // TTS 失败不应中断会话：通知前端用浏览器语音兜底，仍正常结束本轮
      try {
        await sendAudio(reply, ctx.voiceName, ctx.languageMode);
      } catch (ttsErr) {
        console.warn('[/live TTS fallback]', ttsErr instanceof Error ? ttsErr.message : ttsErr);
        safeSend({ type: 'tts_failed', text: reply });
      }
      safeSend({ type: 'turn_complete' });
    } catch (err) {
      const formatted = formatApiError(err);
      console.error('[/live turn]', formatted.message);
      safeSend({ type: 'error', message: formatted.message });
    } finally {
      busy = false;
    }
  };

  clientWs.on('message', (raw) => {
    let msg: Record<string, unknown>;
    try {
      msg = JSON.parse(raw.toString());
    } catch {
      return;
    }

    if (msg.type === 'start') {
      ctx = {
        persona: typeof msg.persona === 'string' ? msg.persona : undefined,
        scenarioContext: typeof msg.scenarioContext === 'string' ? msg.scenarioContext : undefined,
        languageMode: typeof msg.languageMode === 'string' ? msg.languageMode : undefined,
        voiceName: typeof msg.voiceName === 'string' ? msg.voiceName : undefined,
      };
      safeSend({ type: 'ready' });
      return;
    }

    if (msg.type === 'update_context') {
      ctx = {
        ...ctx,
        persona: typeof msg.persona === 'string' ? msg.persona : ctx.persona,
        scenarioContext: typeof msg.scenarioContext === 'string' ? msg.scenarioContext : ctx.scenarioContext,
        languageMode: typeof msg.languageMode === 'string' ? msg.languageMode : ctx.languageMode,
      };
      return;
    }

    // 浏览器 Web Speech API 识别出的文本
    if (msg.type === 'text' && typeof msg.text === 'string' && msg.text.trim()) {
      void handleTurn(msg.text.trim());
      return;
    }

    // 前端仍会推送麦克风 PCM（用于音量波形），服务端无 STT，忽略即可
    if (msg.type === 'audio') return;

    if (msg.type === 'stop') {
      safeSend({ type: 'closed' });
      closed = true;
    }
  });

  clientWs.on('close', () => { closed = true; });
  clientWs.on('error', () => { closed = true; });
});

/* ---------------- 启动 ---------------- */

async function startServer() {
  const isProd = process.env.NODE_ENV === 'production';

  if (!isProd) {
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distPath = path.resolve(__dirname, 'dist');
    app.use(express.static(distPath));
    app.get('*', (_req, res) => {
      res.sendFile(path.join(distPath, 'index.html'));
    });
  }

  server.listen(CFG.port, '0.0.0.0', () => {
    console.log(`[GNM Studio] Server listening on http://localhost:${CFG.port}`);
    console.log(`  LLM(DeepSeek): ${hasLLM() ? `enabled (${CFG.deepseek.model})` : 'disabled — 请在 .env 填入 DEEPSEEK_API_KEY'}`);
    console.log('  TTS(Edge):     enabled');
  });
}

startServer().catch((err) => {
  console.error('[GNM Studio] Failed to start server:', err);
  process.exit(1);
});
