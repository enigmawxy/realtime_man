import dotenv from 'dotenv';
import express from 'express';
import http from 'http';
import path from 'path';
import { fileURLToPath } from 'url';
import { WebSocketServer, WebSocket } from 'ws';
import { GoogleGenAI, LiveServerMessage, Modality, Type } from '@google/genai';
import { createServer as createViteServer } from 'vite';

dotenv.config();

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const apiKey = process.env.GEMINI_API_KEY;
if (!apiKey) {
  console.warn('[GNM Studio] GEMINI_API_KEY is not set in environment.');
}

// Standard Interactions API client (default v1/v1beta per SDK 2.x)
const ai = new GoogleGenAI({
  apiKey: apiKey || '',
  httpOptions: { headers: { 'User-Agent': 'aistudio-build' } },
});

// Dedicated v1beta client for Live API (BidiGenerateContent)
const liveAi = new GoogleGenAI({
  apiKey: apiKey || '',
  apiVersion: 'v1beta',
  httpOptions: { headers: { 'User-Agent': 'aistudio-build' } },
});

// Dedicated v1beta client for TTS & transcription
const audioAi = new GoogleGenAI({
  apiKey: apiKey || '',
  apiVersion: 'v1beta',
  httpOptions: { headers: { 'User-Agent': 'aistudio-build' } },
});

const app = express();
app.use(express.json({ limit: '4mb' }));

function formatGeminiError(err: unknown): { status: number; message: string } {
  const anyErr = err as { status?: number; message?: string; code?: string };
  const status = typeof anyErr?.status === 'number' ? anyErr.status : 500;
  const rawMessage = anyErr?.message || 'Unknown server error';
  if (rawMessage.includes('API_KEY') || status === 401 || status === 403) {
    return {
      status: status === 500 ? 403 : status,
      message: 'Gemini API 密钥未配置或无权限，请在 Settings > Secrets 中检查 GEMINI_API_KEY。',
    };
  }
  if (status === 429 || rawMessage.includes('RESOURCE_EXHAUSTED')) {
    return {
      status: 429,
      message: '当前 API 配额已达上限，请稍后再试或升级计费层。',
    };
  }
  return { status, message: rawMessage };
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
    'When expressing warmth, encouragement, curiosity, thoughtfulness, or excitement, call set_facial_expression so your 3D face matches your tone naturally.',
  ]
    .filter(Boolean)
    .join('\n\n');
}

app.get('/api/health', (_req, res) => {
  res.json({ ok: true, hasKey: Boolean(process.env.GEMINI_API_KEY) });
});

/**
 * Multi-turn structured tutor chat route powered by Interactions API (gemini-helium).
 * Returns natural reply + translation + phonetic articulation tip + emotion + vocab highlights.
 */
app.post('/api/tutor/chat', async (req, res) => {
  try {
    const {
      message,
      history = [],
      persona,
      scenarioContext,
      languageMode = 'bilingual',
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

    const systemInstruction = [
      persona ||
        'You are Clara Lin (林清言), a warm, articulate bilingual English and Mandarin tutor.',
      scenarioContext || '',
      languageMode === 'en'
        ? 'reply must be in natural spoken English (1-3 sentences). translation should be a natural Simplified Chinese translation.'
        : languageMode === 'zh'
          ? 'reply must be in natural standard Mandarin Chinese (1-3 sentences). translation should be a concise English translation.'
          : 'reply can naturally blend English and Mandarin as a bilingual coach (1-3 sentences). translation gives the counterpart meaning in the other language.',
      'Return crisp JSON matching the schema. Pick emotion accurately from: neutral, warm_smile, encouraging, curious, thoughtful, delighted.',
      'In phoneticTip, include a brief, practical mouth/tongue/tone cue (e.g. IPA or Pinyin tone reminder) for a key word in your reply.',
      'In suggestedReplies, give 3 short, natural follow-up phrases the learner can say next.',
    ]
      .filter(Boolean)
      .join('\n\n');

    const interaction = await ai.interactions.create({
      model: 'gemini-helium',
      input: prompt,
      system_instruction: systemInstruction,
      generation_config: { thinking_level: 'low' },
      store: false,
      response_format: {
        type: 'text',
        mime_type: 'application/json',
        schema: {
          type: 'object',
          properties: {
            reply: {
              type: 'string',
              description: 'Natural conversational spoken reply (1-3 sentences).',
            },
            translation: {
              type: 'string',
              description: 'Natural translation in the counterpart language.',
            },
            phoneticTip: {
              type: 'string',
              description: 'Short pronunciation, tone, or mouth/tongue articulation cue.',
            },
            emotion: {
              type: 'string',
              description:
                'One of: neutral, warm_smile, encouraging, curious, thoughtful, delighted.',
            },
            feedback: {
              type: 'string',
              description: 'Brief encouraging phrasing or grammar tip (empty if none needed).',
            },
            vocabHighlights: {
              type: 'array',
              items: {
                type: 'object',
                properties: {
                  term: { type: 'string' },
                  reading: { type: 'string' },
                  meaning: { type: 'string' },
                },
                required: ['term', 'reading', 'meaning'],
              },
            },
            suggestedReplies: {
              type: 'array',
              items: { type: 'string' },
            },
          },
          required: [
            'reply',
            'translation',
            'phoneticTip',
            'emotion',
            'feedback',
            'vocabHighlights',
            'suggestedReplies',
          ],
        },
      },
    });

    const rawJson = interaction.output_text?.trim() || '{}';
    const parsed = JSON.parse(rawJson);
    res.json({
      reply: parsed.reply || '',
      translation: parsed.translation || '',
      phoneticTip: parsed.phoneticTip || '',
      emotion: parsed.emotion || 'warm_smile',
      feedback: parsed.feedback || '',
      vocabHighlights: Array.isArray(parsed.vocabHighlights) ? parsed.vocabHighlights.slice(0, 3) : [],
      suggestedReplies: Array.isArray(parsed.suggestedReplies) ? parsed.suggestedReplies.slice(0, 3) : [],
    });
  } catch (err) {
    const { status, message } = formatGeminiError(err);
    console.error('[api/tutor/chat]', message);
    res.status(status).json({ error: message });
  }
});

/**
 * Unary TTS synthesis using gemini-3.8-flash-lite-tts on v1beta.
 * Returns complete 24kHz mono WAV base64 audio.
 */
app.post('/api/tutor/tts', async (req, res) => {
  try {
    const {
      text,
      voice = 'Zephyr',
      language = 'en-US',
      style = 'Warm, clear, encouraging language tutor',
    } = req.body as {
      text?: string;
      voice?: string;
      language?: string;
      style?: string;
    };

    if (!text || typeof text !== 'string' || !text.trim()) {
      res.status(400).json({ error: 'Missing text for TTS.' });
      return;
    }

    const interaction = await audioAi.interactions.create({
      model: 'gemini-3.8-flash-lite-tts',
      input: [
        {
          type: 'text',
          text: text.trim().slice(0, 1000),
          annotations: [
            {
              type: 'speech_metadata',
              style,
            },
          ],
        },
      ],
      response_format: { type: 'audio' },
      generation_config: {
        speech_config: [
          {
            language,
            voice,
          },
        ],
      },
      store: false,
    });

    const audio = interaction.output_audio;
    if (!audio?.data) {
      res.status(502).json({ error: '语音生成未返回音频数据。' });
      return;
    }

    res.json({
      audioBase64: audio.data,
      mimeType: audio.mime_type || 'audio/wav',
    });
  } catch (err) {
    const { status, message } = formatGeminiError(err);
    console.error('[api/tutor/tts]', message);
    res.status(status).json({ error: message });
  }
});

const ALLOWED_VOICES = new Set(['Zephyr', 'Kore', 'Puck', 'Charon', 'Fenrir', 'Fola']);
const ALLOWED_HAIR_STYLES = new Set(['bob', 'chignon', 'short_sculpted']);

function clampNum(val: unknown, min: number, max: number, fallback = 0): number {
  const n = typeof val === 'number' && Number.isFinite(val) ? val : fallback;
  return Math.max(min, Math.min(max, n));
}

function sanitizeHex(val: unknown, fallback: string): string {
  if (typeof val === 'string' && /^#[0-9a-fA-F]{6}$/.test(val.trim())) {
    return val.trim();
  }
  return fallback;
}

/**
 * Multimodal portrait-to-GNM-identity fitting route (gemini-helium).
 * Estimates disentangled GNM identity vector (β), skin/subsurface/hair/iris/outfit PBR colors,
 * closest hairstyle, and matching voice preset from an uploaded portrait photo.
 */
app.post('/api/tutor/from-image', async (req, res) => {
  try {
    const { imageBase64, mimeType = 'image/jpeg' } = req.body as {
      imageBase64?: string;
      mimeType?: string;
    };

    if (!imageBase64 || typeof imageBase64 !== 'string') {
      res.status(400).json({ error: '请先上传一张清晰的人像图片。' });
      return;
    }

    const allowedMime = ['image/jpeg', 'image/png', 'image/webp'].includes(mimeType)
      ? mimeType
      : 'image/jpeg';

    const cleanBase64 = imageBase64.replace(/^data:image\/[a-zA-Z0-9+.-]+;base64,/, '');
    if (cleanBase64.length > 3_500_000) {
      res.status(413).json({ error: '图片体积过大，请上传小于 3MB 的人像图片。' });
      return;
    }

    const interaction = await ai.interactions.create({
      model: 'gemini-helium',
      input: [
        {
          type: 'image',
          mime_type: allowedMime,
          data: cleanBase64,
        },
        {
          type: 'text',
          text: [
            'Analyze the primary human/character portrait in this image to configure a parametric 3D digital human head (Google GNM architecture).',
            'Estimate accurate facial proportions for the identity vector β (each value clamped in [-1.0, 1.0], except headScale in [-0.35, 0.35]).',
            'Also pick realistic hex colors (#rrggbb) for skinToneHex, skinSubsurfaceHex (warmer rosy cheek/SSS tint), hairColorHex, irisColorHex, and outfitColorHex.',
            'Choose hairStyle strictly from: "bob" (medium/long/chin-length hair framing face), "chignon" (pulled-back hair, ponytail, bun, updo), or "short_sculpted" (short hair/crop).',
            'Choose voiceName strictly from: "Zephyr" (warm gentle female), "Kore" (crisp articulate female), "Puck" (friendly bright male), "Charon" (calm deep male).',
            'Write a short, friendly Chinese description in summary (1 sentence) describing the recreated digital human appearance.',
            'Also return highly accurate normalized facial landmarks in [0, 1] full-image space (x left-to-right, y top-to-bottom): leftEye (exact viewer-left pupil center), rightEye (exact viewer-right pupil center), eyeW (single eye corner-to-corner width ratio), eyeH (single eye vertical opening height ratio), mouthCenter (exact center of the horizontal lip parting line between upper and lower lip — NOT the nose and NOT the chin), mouthW (mouth corner-to-corner width ratio), chinBottomY (bottom edge of the chin).',
            'If there is no clear face or portrait in the image, set hasFace to false and explain briefly in summary.',
          ].join(' '),
        },
      ],
      system_instruction:
        'You are a 3D facial reconstruction assistant outputting calibrated parametric JSON for a real-time GNM digital human.',
      generation_config: { thinking_level: 'low' },
      store: false,
      response_format: {
        type: 'text',
        mime_type: 'application/json',
        schema: {
          type: 'object',
          properties: {
            hasFace: { type: 'boolean' },
            displayName: { type: 'string', description: 'Short pleasing bilingual or Chinese avatar name matching the look.' },
            summary: { type: 'string', description: '1-sentence Chinese summary of extracted features.' },
            skinToneHex: { type: 'string' },
            skinSubsurfaceHex: { type: 'string' },
            hairColorHex: { type: 'string' },
            irisColorHex: { type: 'string' },
            outfitColorHex: { type: 'string' },
            hairStyle: { type: 'string' },
            voiceName: { type: 'string' },
            landmarks: {
              type: 'object',
              properties: {
                leftEyeX: { type: 'number' },
                leftEyeY: { type: 'number' },
                rightEyeX: { type: 'number' },
                rightEyeY: { type: 'number' },
                eyeW: { type: 'number' },
                eyeH: { type: 'number' },
                mouthX: { type: 'number' },
                mouthY: { type: 'number' },
                mouthW: { type: 'number' },
                chinBottomY: { type: 'number' },
              },
              required: [
                'leftEyeX',
                'leftEyeY',
                'rightEyeX',
                'rightEyeY',
                'eyeW',
                'eyeH',
                'mouthX',
                'mouthY',
                'mouthW',
                'chinBottomY',
              ],
            },
            identity: {
              type: 'object',
              properties: {
                faceWidth: { type: 'number' },
                jawWidth: { type: 'number' },
                cheekboneProminence: { type: 'number' },
                noseBridgeHeight: { type: 'number' },
                noseWidth: { type: 'number' },
                lipFullness: { type: 'number' },
                browArch: { type: 'number' },
                eyeSpacing: { type: 'number' },
                chinLength: { type: 'number' },
                headScale: { type: 'number' },
              },
              required: [
                'faceWidth',
                'jawWidth',
                'cheekboneProminence',
                'noseBridgeHeight',
                'noseWidth',
                'lipFullness',
                'browArch',
                'eyeSpacing',
                'chinLength',
                'headScale',
              ],
            },
          },
          required: [
            'hasFace',
            'displayName',
            'summary',
            'skinToneHex',
            'skinSubsurfaceHex',
            'hairColorHex',
            'irisColorHex',
            'outfitColorHex',
            'hairStyle',
            'voiceName',
            'landmarks',
            'identity',
          ],
        },
      },
    });

    const parsed = JSON.parse(interaction.output_text?.trim() || '{}');
    if (parsed.hasFace === false) {
      res.status(422).json({
        error: parsed.summary || '未检测到清晰的人像面部，请换一张正面光线均匀的图片重试。',
      });
      return;
    }

    const rawId = parsed.identity || {};
    const rawLm = parsed.landmarks || {};
    const hairStyle = ALLOWED_HAIR_STYLES.has(parsed.hairStyle)
      ? (parsed.hairStyle as 'bob' | 'chignon' | 'short_sculpted')
      : 'bob';
    const voiceName = ALLOWED_VOICES.has(parsed.voiceName)
      ? (parsed.voiceName as string)
      : 'Zephyr';

    res.json({
      displayName:
        typeof parsed.displayName === 'string' && parsed.displayName.trim()
          ? parsed.displayName.trim().slice(0, 28)
          : '定制形象',
      summary:
        typeof parsed.summary === 'string' ? parsed.summary.trim() : '已根据上传照片完成人像特征提取与定位。',
      skinToneHex: sanitizeHex(parsed.skinToneHex, '#e2b99d'),
      skinSubsurfaceHex: sanitizeHex(parsed.skinSubsurfaceHex, '#c8725a'),
      hairColorHex: sanitizeHex(parsed.hairColorHex, '#201b18'),
      irisColorHex: sanitizeHex(parsed.irisColorHex, '#3b2c20'),
      outfitColorHex: sanitizeHex(parsed.outfitColorHex, '#222b38'),
      hairStyle,
      voiceName,
      landmarks: {
        leftEye: {
          x: clampNum(rawLm.leftEyeX, 0.15, 0.75, 0.44),
          y: clampNum(rawLm.leftEyeY, 0.1, 0.7, 0.31),
        },
        rightEye: {
          x: clampNum(rawLm.rightEyeX, 0.25, 0.85, 0.56),
          y: clampNum(rawLm.rightEyeY, 0.1, 0.7, 0.31),
        },
        eyeW: clampNum(rawLm.eyeW, 0.02, 0.16, 0.055),
        eyeH: clampNum(rawLm.eyeH, 0.01, 0.08, 0.024),
        mouthCenter: {
          x: clampNum(rawLm.mouthX, 0.2, 0.8, 0.5),
          y: clampNum(rawLm.mouthY, 0.18, 0.8, 0.42),
        },
        mouthW: clampNum(rawLm.mouthW, 0.04, 0.28, 0.12),
        chinBottomY: clampNum(rawLm.chinBottomY, 0.26, 0.94, 0.52),
      },
      identity: {
        faceWidth: clampNum(rawId.faceWidth, -1, 1, 0),
        jawWidth: clampNum(rawId.jawWidth, -1, 1, 0),
        cheekboneProminence: clampNum(rawId.cheekboneProminence, -1, 1, 0.15),
        noseBridgeHeight: clampNum(rawId.noseBridgeHeight, -1, 1, 0.1),
        noseWidth: clampNum(rawId.noseWidth, -1, 1, 0),
        lipFullness: clampNum(rawId.lipFullness, -1, 1, 0.1),
        browArch: clampNum(rawId.browArch, -1, 1, 0.1),
        eyeSpacing: clampNum(rawId.eyeSpacing, -1, 1, 0),
        chinLength: clampNum(rawId.chinLength, -1, 1, 0),
        headScale: clampNum(rawId.headScale, -0.35, 0.35, 0),
      },
    });
  } catch (err) {
    const { status, message } = formatGeminiError(err);
    console.error('[api/tutor/from-image]', message);
    res.status(status).json({ error: message });
  }
});

const server = http.createServer(app);
const wss = new WebSocketServer({ server, path: '/live' });

wss.on('connection', (clientWs: WebSocket) => {
  let session: Awaited<ReturnType<typeof liveAi.live.connect>> | null = null;
  let closed = false;

  const safeSend = (payload: Record<string, unknown>) => {
    if (!closed && clientWs.readyState === WebSocket.OPEN) {
      clientWs.send(JSON.stringify(payload));
    }
  };

  const closeSession = () => {
    if (session) {
      try {
        session.close();
      } catch {
        // ignore close errors
      }
      session = null;
    }
  };

  clientWs.on('message', async (raw) => {
    let msg: Record<string, unknown>;
    try {
      msg = JSON.parse(raw.toString());
    } catch {
      return;
    }

    if (msg.type === 'start') {
      closeSession();
      try {
        const voiceName = typeof msg.voiceName === 'string' ? msg.voiceName : 'Zephyr';
        const systemInstruction = buildLanguageInstruction({
          persona: typeof msg.persona === 'string' ? msg.persona : undefined,
          scenarioContext:
            typeof msg.scenarioContext === 'string' ? msg.scenarioContext : undefined,
          languageMode:
            typeof msg.languageMode === 'string' ? msg.languageMode : 'bilingual',
        });

        session = await liveAi.live.connect({
          model: 'gemini-4-live',
          config: {
            responseModalities: [Modality.AUDIO],
            speechConfig: {
              voiceConfig: {
                prebuiltVoiceConfig: { voiceName },
              },
            },
            inputAudioTranscription: {},
            outputAudioTranscription: {},
            systemInstruction,
            tools: [
              {
                functionDeclarations: [
                  {
                    name: 'set_facial_expression',
                    description:
                      'Drive the 3D digital human facial expression to match your spoken tone and emotion.',
                    parameters: {
                      type: Type.OBJECT,
                      properties: {
                        emotion: {
                          type: Type.STRING,
                          description:
                            'One of: neutral, warm_smile, encouraging, curious, thoughtful, delighted, articulating',
                        },
                        intensity: {
                          type: Type.NUMBER,
                          description: 'Expression intensity from 0.2 to 1.0',
                        },
                        nod: {
                          type: Type.BOOLEAN,
                          description: 'Whether to perform a subtle encouraging head nod',
                        },
                      },
                      required: ['emotion'],
                    },
                  },
                ],
              },
            ],
          },
          callbacks: {
            onopen: () => {
              safeSend({ type: 'ready' });
            },
            onmessage: (message: LiveServerMessage) => {
              const content = message.serverContent;
              if (content?.inputTranscription?.text) {
                safeSend({
                  type: 'input_transcript',
                  text: content.inputTranscription.text,
                });
              }
              if (content?.outputTranscription?.text) {
                safeSend({
                  type: 'output_transcript',
                  text: content.outputTranscription.text,
                });
              }
              for (const part of content?.modelTurn?.parts ?? []) {
                if (part.inlineData?.data) {
                  safeSend({
                    type: 'audio',
                    data: part.inlineData.data,
                  });
                }
              }
              for (const call of message.toolCall?.functionCalls ?? []) {
                if (call.name === 'set_facial_expression') {
                  const args = (call.args || {}) as {
                    emotion?: string;
                    intensity?: number;
                    nod?: boolean;
                  };
                  safeSend({
                    type: 'expression',
                    emotion: args.emotion || 'warm_smile',
                    intensity:
                      typeof args.intensity === 'number'
                        ? Math.max(0.2, Math.min(1, args.intensity))
                        : 0.85,
                    nod: Boolean(args.nod),
                  });
                  session?.sendToolResponse({
                    functionResponses: [
                      {
                        id: call.id,
                        name: call.name,
                        response: { result: 'applied' },
                      },
                    ],
                  });
                }
              }
              if (content?.interrupted) {
                safeSend({ type: 'interrupted' });
              }
              if (content?.turnComplete) {
                safeSend({ type: 'turn_complete' });
              }
            },
            onerror: (err: unknown) => {
              const formatted = formatGeminiError(err);
              safeSend({ type: 'error', message: formatted.message });
            },
            onclose: () => {
              safeSend({ type: 'closed' });
            },
          },
        });
      } catch (err) {
        const formatted = formatGeminiError(err);
        console.error('[/live connect error]', formatted.message);
        safeSend({ type: 'error', message: formatted.message });
      }
      return;
    }

    if (msg.type === 'audio' && typeof msg.data === 'string' && session) {
      try {
        session.sendRealtimeInput({
          audio: { data: msg.data, mimeType: 'audio/pcm;rate=16000' },
        });
      } catch {
        // ignore transient frame errors during teardown
      }
      return;
    }

    if (msg.type === 'text' && typeof msg.text === 'string' && session) {
      try {
        session.sendRealtimeInput({ text: msg.text });
      } catch (err) {
        const formatted = formatGeminiError(err);
        safeSend({ type: 'error', message: formatted.message });
      }
      return;
    }

    if (msg.type === 'update_context' && session) {
      try {
        const systemInstruction = buildLanguageInstruction({
          persona: typeof msg.persona === 'string' ? msg.persona : undefined,
          scenarioContext:
            typeof msg.scenarioContext === 'string' ? msg.scenarioContext : undefined,
          languageMode:
            typeof msg.languageMode === 'string' ? msg.languageMode : 'bilingual',
        });
        session.sendContextUpdate({ systemInstruction });
      } catch {
        // fallback silently if unsupported on session state
      }
      return;
    }

    if (msg.type === 'stop') {
      closeSession();
      safeSend({ type: 'closed' });
    }
  });

  clientWs.on('close', () => {
    closed = true;
    closeSession();
  });

  clientWs.on('error', () => {
    closed = true;
    closeSession();
  });
});

async function startServer() {
  const port = Number(process.env.PORT || 3000);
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

  server.listen(port, '0.0.0.0', () => {
    console.log(`[GNM Studio] Server listening on http://localhost:${port}`);
  });
}

startServer().catch((err) => {
  console.error('[GNM Studio] Failed to start server:', err);
  process.exit(1);
});
