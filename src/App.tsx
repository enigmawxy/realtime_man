import React, { useCallback, useEffect, useRef, useState } from 'react';
import type {
  ActiveTab,
  ArticulationCue,
  AvatarMode,
  CameraPreset,
  DialogueMessage,
  EmotionState,
  GnmIdentityParams,
  LanguageMode,
  LiveConnectionStatus,
  OpenXRWeights,
  PortraitLandmarks,
  RenderMode,
  ScenarioPreset,
  SceneBackdropId,
  TeethConfig,
  TutorChatResponse,
  TutorProfile,
} from './types';
import { DEFAULT_TEETH_CONFIG } from './types';
import { createNeutralWeights } from './gnm/openxrBlendshapes';
import {
  SCENARIO_DEFAULT_BACKDROP,
  SCENARIO_PRESETS,
  SCENE_BACKDROPS,
  TUTOR_PROFILES,
} from './gnm/presets';
import { VoiceAudioEngine } from './audio/voiceEngine';
import { detectPortraitLandmarks } from './face/landmarks';
import { GnmViewport } from './components/GnmViewport';
import { RealisticPortraitStage } from './components/RealisticPortraitStage';
import { StudioDock } from './components/StudioDock';

/** 浏览器 Web Speech API 的最小类型描述（TS DOM lib 未内置该接口） */
type SpeechRecognitionLike = {
  lang: string;
  continuous: boolean;
  interimResults: boolean;
  maxAlternatives: number;
  onresult: ((e: any) => void) | null;
  onerror: ((e: any) => void) | null;
  onend: (() => void) | null;
  start: () => void;
  stop: () => void;
};

export default function App() {
  const [activeTab, setActiveTab] = useState<ActiveTab>('dialogue');
  const [dockExpanded, setDockExpanded] = useState(true);
  const [tutor, setTutor] = useState<TutorProfile>(TUTOR_PROFILES[0]);
  const [scenario, setScenario] = useState<ScenarioPreset>(SCENARIO_PRESETS[0]);
  const [languageMode, setLanguageMode] = useState<LanguageMode>('bilingual');

  const [identity, setIdentity] = useState<GnmIdentityParams>(TUTOR_PROFILES[0].identity);
  const [emotion, setEmotion] = useState<EmotionState>('warm_smile');
  const [renderMode, setRenderMode] = useState<RenderMode>('pbr');
  const [avatarMode, setAvatarMode] = useState<AvatarMode>('portrait');
  const [backdropId, setBackdropId] = useState<SceneBackdropId>('study');
  const [cameraPreset, setCameraPreset] = useState<CameraPreset>('portrait');
  const [manualWeights, setManualWeights] = useState<Partial<OpenXRWeights>>({});
  const [manualOverrideActive, setManualOverrideActive] = useState(false);
  const [headNodTrigger, setHeadNodTrigger] = useState(0);
  const [liveSampleWeights, setLiveSampleWeights] = useState<OpenXRWeights>(
    createNeutralWeights
  );

  // Live voice & chat state
  const [liveStatus, setLiveStatus] = useState<LiveConnectionStatus>('idle');
  const [micLevel, setMicLevel] = useState(0);
  const [isChatLoading, setIsChatLoading] = useState(false);
  const [isSpeaking, setIsSpeaking] = useState(false);
  const [fallbackSpeaking, setFallbackSpeaking] = useState(false);
  const fallbackTimerRef = useRef<number | null>(null);
  const [errorBanner, setErrorBanner] = useState<string | null>(null);
  const [inputText, setInputText] = useState('');
  const [suggestedReplies, setSuggestedReplies] = useState<string[]>([]);
  const [messages, setMessages] = useState<DialogueMessage[]>([
    {
      id: 'welcome',
      role: 'tutor',
      text: TUTOR_PROFILES[0].greeting.bilingual,
      translation: "Hi! I'm Clara Lin. Would you like to practice English, Mandarin, or both today?",
      phoneticTip: '轻声微笑开口练习自然对话，点击右下角“查看口腔/舌位解剖”可观察发音舌位。',
      emotion: 'warm_smile',
      timestamp: Date.now(),
    },
  ]);

  const [customGlbUrl, setCustomGlbUrl] = useState<string | null>(null);
  const [customGlbInfo, setCustomGlbInfo] = useState<{
    meshCount: number;
    morphCount: number;
    name: string;
  } | null>(null);
  const [customTutors, setCustomTutors] = useState<TutorProfile[]>([]);
  const [isPhotoFitting, setIsPhotoFitting] = useState(false);
  const [isDraggingImage, setIsDraggingImage] = useState(false);
  // 嘴型定位微调：是否显示定位标记 + 是否有未保存的改动
  const [showLandmarkGuides, setShowLandmarkGuides] = useState(false);
  const [landmarksDirty, setLandmarksDirty] = useState(false);
  const [isSavingLandmarks, setIsSavingLandmarks] = useState(false);
  // 牙齿配置：每个数字人独立一套，实时预览 + 保存
  const [teethConfig, setTeethConfig] = useState<TeethConfig>(DEFAULT_TEETH_CONFIG);
  const [teethDirty, setTeethDirty] = useState(false);
  const [isSavingTeeth, setIsSavingTeeth] = useState(false);
  const teethConfigsRef = useRef<Record<string, TeethConfig>>({});
  const tutorIdRef = useRef<string>(TUTOR_PROFILES[0].id);
  tutorIdRef.current = tutor.id;

  const audioEngineRef = useRef<VoiceAudioEngine | null>(null);
  const wsRef = useRef<WebSocket | null>(null);
  const recognitionRef = useRef<SpeechRecognitionLike | null>(null);
  const recognitionActiveRef = useRef(false);
  const recognitionPausedRef = useRef(false);
  const liveTutorDraftRef = useRef('');
  const liveUserDraftRef = useRef('');
  const customGlbNameRef = useRef('');

  // Initialize shared Web Audio engine once
  useEffect(() => {
    const engine = new VoiceAudioEngine();
    audioEngineRef.current = engine;

    // Sample speaking flag & mic level gently at ~15 Hz for crisp UI feedback
    const timer = window.setInterval(() => {
      setIsSpeaking(engine.isSpeaking());
      setMicLevel(engine.getMicLevel());
    }, 65);

    return () => {
      window.clearInterval(timer);
      if (fallbackTimerRef.current) {
        window.clearTimeout(fallbackTimerRef.current);
        fallbackTimerRef.current = null;
      }
      if (wsRef.current) {
        try {
          wsRef.current.close();
        } catch {
          // ignore
        }
        wsRef.current = null;
      }
      engine.dispose();
      audioEngineRef.current = null;
    };
  }, []);

  // Keyboard shortcut 'H' to toggle HUD dock for clean viewport viewing
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null;
      const isInput =
        target?.tagName === 'INPUT' ||
        target?.tagName === 'TEXTAREA' ||
        target?.isContentEditable;
      if (!isInput && (e.key === 'h' || e.key === 'H')) {
        setDockExpanded((prev) => !prev);
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, []);

  /** 服务端 TTS 失败时的兜底：直接用浏览器内置语音朗读，保证一定能出声 */
  const browserSpeak = useCallback(
    (text: string) => {
      if (typeof window === 'undefined' || !('speechSynthesis' in window)) {
        setErrorBanner('语音合成失败，且当前浏览器不支持本地语音朗读。');
        return;
      }
      try {
        window.speechSynthesis.cancel();
        if (fallbackTimerRef.current) {
          window.clearTimeout(fallbackTimerRef.current);
          fallbackTimerRef.current = null;
        }
        // 关键：口型动画只在语音真正开始播放后开启。
        // 之前一调用就置 true，在 speechSynthesis 静默失败（无语音包/被策略拦截）时
        // 会出现“只动嘴没声音”。onstart 是浏览器确认开始出声的可靠信号。
        setFallbackSpeaking(false);
        const utter = new SpeechSynthesisUtterance(text.slice(0, 500));
        const lang = languageMode === 'zh' ? 'zh-CN' : 'en-US';
        utter.lang = lang;
        utter.rate = 1;
        utter.pitch = 1;
        // Chrome 首次 getVoices() 可能为空，需等待 voiceschanged；这里尽力匹配，
        // 匹配不到也用系统默认语音（仍可出声）。
        const voices = window.speechSynthesis.getVoices();
        const match = voices.find((v) =>
          v.lang.replace('_', '-').toLowerCase().startsWith(lang.slice(0, 2))
        );
        if (match) utter.voice = match;
        const stopFallback = () => {
          setFallbackSpeaking(false);
          fallbackTimerRef.current = null;
        };
        utter.onstart = () => setFallbackSpeaking(true);
        utter.onend = stopFallback;
        utter.onerror = stopFallback;
        // 安全兜底：若迟迟没有 onstart，短超时后强制停止口型，避免无声干动嘴。
        fallbackTimerRef.current = window.setTimeout(
          stopFallback,
          Math.min(12000, Math.max(1800, text.length * 130))
        );
        window.speechSynthesis.speak(utter);
      } catch {
        setFallbackSpeaking(false);
        setErrorBanner('语音合成失败，无法使用本地语音朗读。');
      }
    },
    [languageMode]
  );

  const stopRecognition = useCallback(() => {
    recognitionActiveRef.current = false;
    recognitionPausedRef.current = false;
    if (recognitionRef.current) {
      try {
        recognitionRef.current.onend = null;
        recognitionRef.current.stop();
      } catch {
        // ignore
      }
      recognitionRef.current = null;
    }
  }, []);

  const startRecognition = useCallback(
    (ws: WebSocket, mode: LanguageMode) => {
      const w = window as unknown as {
        SpeechRecognition?: new () => SpeechRecognitionLike;
        webkitSpeechRecognition?: new () => SpeechRecognitionLike;
      };
      const SR = w.SpeechRecognition || w.webkitSpeechRecognition;
      if (!SR) {
        setErrorBanner('当前浏览器不支持语音识别（建议 Chrome/Edge），请直接使用下方文字输入对话。');
        return;
      }
      stopRecognition();
      try {
        const rec = new SR();
        rec.lang = mode === 'zh' ? 'zh-CN' : mode === 'en' ? 'en-US' : 'en-US';
        rec.continuous = true;
        rec.interimResults = true;
        rec.maxAlternatives = 1;
        rec.onresult = (e: any) => {
          for (let i = e.resultIndex; i < e.results.length; i++) {
            const result = e.results[i];
            const text = String(result?.[0]?.transcript || '').trim();
            if (result.isFinal && text && rec.lang) {
              if (ws.readyState === WebSocket.OPEN) {
                // 新的 /live 通道：浏览器端 STT → 文本 → DeepSeek → Edge TTS
                ws.send(JSON.stringify({ type: 'text', text }));
              }
            }
          }
        };
        rec.onerror = (e: any) => {
          if (e?.error === 'not-allowed' || e?.error === 'service-not-allowed') {
            setErrorBanner('麦克风未授权，已切换为文字输入模式。');
            stopRecognition();
          }
        };
        rec.onend = () => {
          // Chrome 静默后会自动停止；只要会话仍在线且未在播放导师语音就重启识别
          if (
            recognitionActiveRef.current &&
            !recognitionPausedRef.current &&
            ws.readyState === WebSocket.OPEN
          ) {
            try {
              rec.start();
            } catch {
              // start 竞态忽略
            }
          }
        };
        recognitionRef.current = rec;
        recognitionActiveRef.current = true;
        rec.start();
      } catch {
        setErrorBanner('无法启动语音识别，请使用文字输入对话。');
      }
    },
    [stopRecognition]
  );

  const stopLiveSession = useCallback(() => {
    stopRecognition();
    audioEngineRef.current?.stopMicCapture();
    audioEngineRef.current?.stopPlayback();
    if (wsRef.current) {
      try {
        if (wsRef.current.readyState === WebSocket.OPEN) {
          wsRef.current.send(JSON.stringify({ type: 'stop' }));
        }
        wsRef.current.close();
      } catch {
        // ignore
      }
      wsRef.current = null;
    }
    liveTutorDraftRef.current = '';
    liveUserDraftRef.current = '';
    setLiveStatus('idle');
    setEmotion('warm_smile');
  }, [stopRecognition]);

  const startLiveSession = useCallback(async () => {
    setErrorBanner(null);
    setLiveStatus('connecting');
    setManualOverrideActive(false);

    const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
    const ws = new WebSocket(`${protocol}//${window.location.host}/live`);
    wsRef.current = ws;

    ws.onopen = () => {
      ws.send(
        JSON.stringify({
          type: 'start',
          voiceName: tutor.voiceName,
          persona: tutor.systemPersona,
          scenarioContext: scenario.systemContext,
          languageMode,
        })
      );
    };

    ws.onmessage = async (event) => {
      let msg: Record<string, unknown>;
      try {
        msg = JSON.parse(event.data);
      } catch {
        return;
      }

      if (msg.type === 'ready') {
        try {
          // 麦克风仅用于音量波形显示；语音识别在浏览器端完成（Web Speech API）。
          await audioEngineRef.current?.startMicCapture(() => {
            // 新的 /live 通道使用浏览器 STT，原始 PCM 不再上行。
          });
          setLiveStatus('connected');
          setEmotion('listening');
          startRecognition(ws, languageMode);
        } catch {
          setErrorBanner('无法访问麦克风，请允许浏览器麦克风权限后重试，或直接使用文字输入对话。');
          stopLiveSession();
          setLiveStatus('error');
        }
        return;
      }

      if (msg.type === 'audio' && typeof msg.data === 'string') {
        // 导师开始说话：暂停识别，避免回声被误当成用户输入
        if (!recognitionPausedRef.current && recognitionActiveRef.current) {
          recognitionPausedRef.current = true;
          try {
            recognitionRef.current?.stop();
          } catch {
            // ignore
          }
        }
        audioEngineRef.current?.queuePcm24k(msg.data);
        return;
      }

      if (msg.type === 'tts_failed' && typeof msg.text === 'string') {
        // 服务端 TTS 失败：用浏览器语音朗读本轮回复，不中断会话
        browserSpeak(msg.text);
        return;
      }

      if (msg.type === 'input_transcript' && typeof msg.text === 'string') {
        liveUserDraftRef.current += msg.text;
        const draft = liveUserDraftRef.current.trim();
        if (draft) {
          setMessages((prev) => {
            const idx = prev.findIndex((m) => m.id === 'live-user-draft');
            const entry: DialogueMessage = {
              id: 'live-user-draft',
              role: 'user',
              text: draft,
              timestamp: Date.now(),
            };
            if (idx >= 0) {
              const copy = [...prev];
              copy[idx] = entry;
              return copy;
            }
            return [...prev, entry];
          });
        }
        return;
      }

      if (msg.type === 'output_transcript' && typeof msg.text === 'string') {
        liveTutorDraftRef.current += msg.text;
        const draft = liveTutorDraftRef.current.trim();
        if (draft) {
          setMessages((prev) => {
            const idx = prev.findIndex((m) => m.id === 'live-tutor-draft');
            const entry: DialogueMessage = {
              id: 'live-tutor-draft',
              role: 'tutor',
              text: draft,
              emotion,
              timestamp: Date.now(),
            };
            if (idx >= 0) {
              const copy = [...prev];
              copy[idx] = entry;
              return copy;
            }
            return [...prev, entry];
          });
        }
        return;
      }

      if (msg.type === 'expression' && typeof msg.emotion === 'string') {
        setEmotion(msg.emotion as EmotionState);
        if (msg.nod) {
          setHeadNodTrigger((n) => n + 1);
        }
        return;
      }

      if (msg.type === 'interrupted') {
        audioEngineRef.current?.stopPlayback();
        setEmotion('listening');
        return;
      }

      if (msg.type === 'turn_complete') {
        // 数字人说完后再恢复识别，避免回声被误识别
        recognitionPausedRef.current = false;
        if (recognitionActiveRef.current) {
          try {
            recognitionRef.current?.start();
          } catch {
            // ignore
          }
        }
        const finalUser = liveUserDraftRef.current.trim();
        const finalTutor = liveTutorDraftRef.current.trim();
        setMessages((prev) =>
          prev.map((m) => {
            if (m.id === 'live-user-draft' && finalUser) {
              return { ...m, id: `user-${Date.now()}` };
            }
            if (m.id === 'live-tutor-draft' && finalTutor) {
              return { ...m, id: `tutor-${Date.now() + 1}` };
            }
            return m;
          })
        );
        liveUserDraftRef.current = '';
        liveTutorDraftRef.current = '';
        return;
      }

      if (msg.type === 'error' && typeof msg.message === 'string') {
        setErrorBanner(msg.message);
        stopLiveSession();
        setLiveStatus('error');
        return;
      }

      if (msg.type === 'closed') {
        if (wsRef.current === ws) {
          audioEngineRef.current?.stopMicCapture();
          setLiveStatus('idle');
        }
      }
    };

    ws.onerror = () => {
      setErrorBanner('实时语音通道连接失败，请确认网络或使用文字对话模式。');
      stopLiveSession();
      setLiveStatus('error');
    };

    ws.onclose = () => {
      if (wsRef.current === ws) {
        audioEngineRef.current?.stopMicCapture();
        setLiveStatus((prev) => (prev === 'error' ? 'error' : 'idle'));
      }
    };
  }, [tutor, scenario, languageMode, emotion, stopLiveSession, startRecognition, browserSpeak]);

  const handleToggleLive = () => {
    if (liveStatus === 'connected' || liveStatus === 'connecting') {
      stopLiveSession();
    } else {
      void startLiveSession();
    }
  };

  const playTutorAudio = useCallback(
    async (text: string) => {
      try {
        setErrorBanner(null);
        setManualOverrideActive(false);
        const payload = {
          text,
          voice: tutor.voiceName,
          language: languageMode === 'zh' ? 'cmn-CN' : tutor.ttsLanguage,
        };

        // 服务端已做 3 次重试；这里再加一次“整体重试”，因为 Edge TTS 的抖动常是
        // 瞬时的，换一个全新请求往往立刻成功，能显著减少退回浏览器语音的概率。
        let audioBase64 = '';
        for (let attempt = 0; attempt < 2; attempt++) {
          const resp = await fetch('/api/tutor/tts', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(payload),
          });
          const data = await resp.json();
          if (resp.ok && data.audioBase64) {
            audioBase64 = data.audioBase64;
            break;
          }
        }

        if (!audioBase64) {
          // 两次请求都失败 → 回退浏览器语音，不打断对话
          browserSpeak(text);
          return;
        }
        await audioEngineRef.current?.playWavBase64(audioBase64);
      } catch {
        browserSpeak(text);
      }
    },
    [tutor.voiceName, tutor.ttsLanguage, languageMode, browserSpeak]
  );

  const handleSendMessage = useCallback(
    async (text: string) => {
      const cleaned = text.trim();
      if (!cleaned) return;
      setInputText('');
      setErrorBanner(null);
      setManualOverrideActive(false);

      const userMsg: DialogueMessage = {
        id: `user-${Date.now()}`,
        role: 'user',
        text: cleaned,
        timestamp: Date.now(),
      };
      setMessages((prev) => [...prev, userMsg]);

      // If live Gemini 4 Live session is active, inject turn directly so voice replies naturally!
      if (
        liveStatus === 'connected' &&
        wsRef.current &&
        wsRef.current.readyState === WebSocket.OPEN
      ) {
        wsRef.current.send(JSON.stringify({ type: 'text', text: cleaned }));
        setEmotion('thoughtful');
        return;
      }

      setIsChatLoading(true);
      setEmotion('thoughtful');
      try {
        const resp = await fetch('/api/tutor/chat', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            message: cleaned,
            history: messages.slice(-6).map((m) => ({ role: m.role, text: m.text })),
            persona: tutor.systemPersona,
            scenarioContext: scenario.systemContext,
            languageMode,
          }),
        });
        const data = (await resp.json()) as TutorChatResponse & { error?: string };
        if (!resp.ok) {
          setErrorBanner(data.error || '对话服务返回异常。');
          setEmotion('neutral');
          return;
        }

        const nextEmotion = (data.emotion || 'warm_smile') as EmotionState;
        setEmotion(nextEmotion);
        setHeadNodTrigger((n) => n + 1);
        setSuggestedReplies(data.suggestedReplies || []);

        const tutorMsg: DialogueMessage = {
          id: `tutor-${Date.now() + 1}`,
          role: 'tutor',
          text: data.reply,
          translation: data.translation,
          phoneticTip: data.phoneticTip,
          feedback: data.feedback,
          emotion: nextEmotion,
          vocabHighlights: data.vocabHighlights,
          timestamp: Date.now(),
        };
        setMessages((prev) => [...prev, tutorMsg]);

        // Automatically speak reply through Gemini TTS + real-time 3D lip sync!
        if (data.reply) {
          void playTutorAudio(data.reply);
        }
      } catch {
        setErrorBanner('请求失败，请确认服务连接正常。');
        setEmotion('neutral');
      } finally {
        setIsChatLoading(false);
      }
    },
    [liveStatus, messages, tutor, scenario, languageMode, playTutorAudio]
  );

  const handleSelectTutor = (next: TutorProfile) => {
    setTutor(next);
    setIdentity(next.identity);
    setLanguageMode(next.defaultLanguageMode);
    setEmotion('warm_smile');
    setLandmarksDirty(false);
    setShowLandmarkGuides(false);
    // 切换数字人时应用其专属牙齿配置（若有）
    setTeethConfig(teethConfigsRef.current[next.id] ?? next.teethConfig ?? DEFAULT_TEETH_CONFIG);
    setTeethDirty(false);
    setHeadNodTrigger((n) => n + 1);
    setMessages([
      {
        id: `welcome-${next.id}-${Date.now()}`,
        role: 'tutor',
        text: next.greeting[next.defaultLanguageMode] || next.greeting.bilingual,
        emotion: 'warm_smile',
        timestamp: Date.now(),
      },
    ]);
    if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) {
      wsRef.current.send(
        JSON.stringify({
          type: 'update_context',
          persona: next.systemPersona,
          scenarioContext: scenario.systemContext,
          languageMode: next.defaultLanguageMode,
        })
      );
    }
  };

  // 加载服务端已保存的自定义人像（跨刷新/重启复用）
  useEffect(() => {
    let cancelled = false;
    fetch('/api/tutors')
      .then((r) => (r.ok ? r.json() : Promise.resolve({ tutors: [] })))
      .then((data: { tutors?: TutorProfile[] }) => {
        if (!cancelled && Array.isArray(data.tutors)) {
          setCustomTutors(data.tutors);
          // 最近保存的自定义人像直接作为当前数字人，开箱即用
          if (data.tutors.length > 0) {
            handleSelectTutor(data.tutors[0]);
          }
        }
      })
      .catch(() => {
        // 忽略：离线时仍可正常使用内置形象
      });
    return () => {
      cancelled = true;
    };
  }, []);

  // 加载服务端保存的每个数字人牙齿配置，并应用到当前形象
  useEffect(() => {
    let cancelled = false;
    fetch('/api/teeth-configs')
      .then((r) => (r.ok ? r.json() : Promise.resolve({ configs: {} })))
      .then((data: { configs?: Record<string, TeethConfig> }) => {
        if (cancelled) return;
        const map = data.configs && typeof data.configs === 'object' ? data.configs : {};
        teethConfigsRef.current = map;
        const forCurrent = map[tutorIdRef.current];
        if (forCurrent) {
          setTeethConfig(forCurrent);
          setTeethDirty(false);
        }
      })
      .catch(() => {
        // 离线时忽略，使用默认配置
      });
    return () => {
      cancelled = true;
    };
  }, []);

  const handleSelectScenario = (next: ScenarioPreset) => {
    setScenario(next);
    setLanguageMode(next.languageMode);
    setSuggestedReplies(next.starterPrompts);
    setEmotion('encouraging');
    setHeadNodTrigger((n) => n + 1);
    const matchedBackdrop = SCENARIO_DEFAULT_BACKDROP[next.id];
    if (matchedBackdrop) {
      setBackdropId(matchedBackdrop);
    }
    if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) {
      wsRef.current.send(
        JSON.stringify({
          type: 'update_context',
          persona: tutor.systemPersona,
          scenarioContext: next.systemContext,
          languageMode: next.languageMode,
        })
      );
    }
    setActiveTab('dialogue');
  };

  const handleSelectLanguageMode = (mode: LanguageMode) => {
    setLanguageMode(mode);
    if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) {
      wsRef.current.send(
        JSON.stringify({
          type: 'update_context',
          persona: tutor.systemPersona,
          scenarioContext: scenario.systemContext,
          languageMode: mode,
        })
      );
    }
  };

  const handleChangeManualWeight = (key: keyof OpenXRWeights, value: number) => {
    setManualOverrideActive(true);
    setManualWeights((prev) => ({
      ...prev,
      [key]: value,
    }));
  };

  const handleApplyArticulationCue = (cue: ArticulationCue) => {
    setAvatarMode('gnm3d');
    setManualOverrideActive(true);
    setManualWeights({ ...cue.weights });
    setEmotion('articulating');
    setCameraPreset('mouth');
    setRenderMode('anatomy');
  };

  const handleResetManualWeights = () => {
    setManualOverrideActive(false);
    setManualWeights({});
    setEmotion('warm_smile');
  };

  // 实时微调当前形象的面部定位点（写入 tutor.landmarks，shader 下一帧即生效）
  const handleChangeLandmarks = (next: PortraitLandmarks) => {
    setTutor((prev) => ({ ...prev, landmarks: next }));
    setLandmarksDirty(true);
  };

  // 从原始人像图片重新跑一次 MediaPipe 检测，恢复自动定位
  const handleRedetectLandmarks = async () => {
    const url = tutor.portraitUrl || tutor.previewImageUrl;
    if (!url) {
      setErrorBanner('当前形象没有可用的人像图片，无法重新识别。');
      return;
    }
    setIsPhotoFitting(true);
    try {
      const img = await new Promise<HTMLImageElement>((resolve, reject) => {
        const el = new Image();
        el.onload = () => resolve(el);
        el.onerror = () => reject(new Error('无法加载当前人像图片'));
        el.src = url;
      });
      const detected = await detectPortraitLandmarks(img);
      handleChangeLandmarks(detected);
      setShowLandmarkGuides(true);
    } catch (err) {
      setErrorBanner(
        err instanceof Error ? err.message : '重新识别失败，请上传正面清晰照片。'
      );
    } finally {
      setIsPhotoFitting(false);
    }
  };

  // 把微调后的定位点持久化到服务端（仅自定义人像）
  const handleSaveLandmarks = async () => {
    if (!tutor.isCustomPhoto) {
      setErrorBanner('仅自定义照片人像可保存微调；内置导师的定位点请勿修改。');
      return;
    }
    setIsSavingLandmarks(true);
    try {
      const resp = await fetch(`/api/tutors/${tutor.id}/landmarks`, {
        method: 'PATCH',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ landmarks: tutor.landmarks }),
      });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.error || '保存失败');
      setCustomTutors((prev) =>
        prev.map((t) => (t.id === tutor.id ? { ...t, landmarks: tutor.landmarks } : t))
      );
      setLandmarksDirty(false);
    } catch (err) {
      setErrorBanner(err instanceof Error ? err.message : '保存定位点失败。');
    } finally {
      setIsSavingLandmarks(false);
    }
  };

  // 实时修改牙齿配置（shader 下一帧即生效）
  const handleChangeTeeth = (next: TeethConfig) => {
    setTeethConfig(next);
    setTeethDirty(true);
  };

  const handleResetTeeth = () => {
    setTeethConfig(DEFAULT_TEETH_CONFIG);
    setTeethDirty(true);
  };

  // 保存当前数字人的牙齿配置到服务端（内置导师与自定义人像通用）
  const handleSaveTeeth = async () => {
    setIsSavingTeeth(true);
    try {
      const resp = await fetch(`/api/teeth-configs/${encodeURIComponent(tutor.id)}`, {
        method: 'PATCH',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ config: teethConfig }),
      });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.error || '保存失败');
      teethConfigsRef.current = { ...teethConfigsRef.current, [tutor.id]: teethConfig };
      setTeethDirty(false);
    } catch (err) {
      setErrorBanner(err instanceof Error ? err.message : '保存牙齿配置失败。');
    } finally {
      setIsSavingTeeth(false);
    }
  };

  const handleRandomizeIdentity = () => {
    const r = () => Number(((Math.random() - 0.5) * 1.4).toFixed(2));
    setIdentity({
      faceWidth: r() * 0.7,
      jawWidth: r() * 0.8,
      cheekboneProminence: r() * 0.75,
      noseBridgeHeight: r() * 0.7,
      noseWidth: r() * 0.6,
      lipFullness: r() * 0.7,
      browArch: r() * 0.7,
      eyeSpacing: r() * 0.45,
      chinLength: r() * 0.6,
      headScale: Number(((Math.random() - 0.5) * 0.35).toFixed(2)),
    });
  };

  const handleUploadGlb = (file: File) => {
    if (customGlbUrl) {
      URL.revokeObjectURL(customGlbUrl);
    }
    customGlbNameRef.current = file.name;
    const url = URL.createObjectURL(file);
    setCustomGlbUrl(url);
    setErrorBanner(null);
  };

  const handleClearGlb = () => {
    if (customGlbUrl) {
      URL.revokeObjectURL(customGlbUrl);
    }
    setCustomGlbUrl(null);
    setCustomGlbInfo(null);
  };

  const compressImageToJpeg = async (
    file: File
  ): Promise<{ base64: string; previewUrl: string; image: HTMLCanvasElement }> => {
    const objectUrl = URL.createObjectURL(file);
    try {
      const img = await new Promise<HTMLImageElement>((resolve, reject) => {
        const el = new Image();
        el.onload = () => resolve(el);
        el.onerror = () => reject(new Error('无法读取该图片文件'));
        el.src = objectUrl;
      });

      // 与内置导师肖像保持完全一致的像素尺寸（896x1200），并按比例居中裁剪，避免拉伸变形。
      const targetW = 896;
      const targetH = 1200;
      const sourceAspect = img.naturalWidth / Math.max(1, img.naturalHeight);
      const targetAspect = targetW / targetH;
      let sx = 0;
      let sy = 0;
      let sw = img.naturalWidth;
      let sh = img.naturalHeight;
      if (sourceAspect > targetAspect) {
        sw = img.naturalHeight * targetAspect;
        sx = (img.naturalWidth - sw) / 2;
      } else {
        sh = img.naturalWidth / targetAspect;
        sy = (img.naturalHeight - sh) / 2;
      }

      const canvas = document.createElement('canvas');
      canvas.width = targetW;
      canvas.height = targetH;
      const ctx = canvas.getContext('2d');
      if (!ctx) throw new Error('浏览器不支持图像处理');
      ctx.drawImage(img, sx, sy, sw, sh, 0, 0, targetW, targetH);
      const dataUrl = canvas.toDataURL('image/jpeg', 0.85);
      return {
        base64: dataUrl.split(',')[1] || '',
        previewUrl: dataUrl,
        image: canvas,
      };
    } finally {
      URL.revokeObjectURL(objectUrl);
    }
  };

  const handleUploadPhoto = useCallback(
    async (file: File) => {
      if (!file.type.startsWith('image/')) {
        setErrorBanner('请上传 JPG、PNG 或 WebP 格式的人像图片。');
        return;
      }
      setErrorBanner(null);
      setIsPhotoFitting(true);
      setEmotion('thoughtful');

      try {
        const { base64, previewUrl, image } = await compressImageToJpeg(file);

        // 用真实人脸关键点替代服务端基于图片哈希的随机推测，确保口型/眨眼落在正确位置。
        let detectedLandmarks;
        try {
          detectedLandmarks = await detectPortraitLandmarks(image);
        } catch (detectErr) {
          setErrorBanner(
            detectErr instanceof Error
              ? detectErr.message
              : '人脸定位失败，请上传正面、无遮挡的清晰照片。'
          );
          setEmotion('neutral');
          return;
        }

        const resp = await fetch('/api/tutor/from-image', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ imageBase64: base64, mimeType: 'image/jpeg' }),
        });
        const data = await resp.json();
        if (!resp.ok) {
          setErrorBanner(data.error || '未能从图片中提取有效面部特征。');
          setEmotion('neutral');
          return;
        }

        // If a custom GLB was active, revert to the procedural GNM rig so the fitted photo identity is shown
        if (customGlbUrl) {
          URL.revokeObjectURL(customGlbUrl);
          setCustomGlbUrl(null);
          setCustomGlbInfo(null);
        }

        const fittedTutor: TutorProfile = {
          id: `custom-photo-${Date.now()}`,
          name: data.displayName || '定制形象',
          role: '照片拟合 3D 导师',
          languageLabel: languageMode === 'en' ? '英语口语' : languageMode === 'zh' ? '普通话' : '英汉双语',
          defaultLanguageMode: languageMode,
          voiceName: data.voiceName || 'Zephyr',
          ttsLanguage: languageMode === 'zh' ? 'cmn-CN' : 'en-US',
          accentColor: '#60a5fa',
          skinToneHex: data.skinToneHex,
          skinSubsurfaceHex: data.skinSubsurfaceHex,
          hairColorHex: data.hairColorHex,
          irisColorHex: data.irisColorHex,
          outfitColorHex: data.outfitColorHex,
          hairStyle: data.hairStyle,
          identity: data.identity,
          previewImageUrl: previewUrl,
          portraitUrl: previewUrl,
          landmarks: detectedLandmarks,
          isCustomPhoto: true,
          greeting: {
            bilingual: `你好！我是根据你的照片生成的真实人像数字人「${data.displayName || '定制形象'}」。${data.summary || ''} 现在就可以和我练习英语或汉语对话！`,
            en: `Hi! I'm ${data.displayName || 'your custom tutor'}, ready to practice conversation with you.`,
            zh: `你好！我是「${data.displayName || '定制形象'}」。${data.summary || ''} 现在想聊点什么？`,
          },
          systemPersona: `You are ${data.displayName || 'a custom language tutor'}, a warm, articulate bilingual English and Mandarin tutor embodied as a real-time digital human customized from the user's photo. Keep spoken replies concise (1-3 sentences) and natural.`,
        };

        // 落盘保存，刷新/重启后仍可复用；失败时仍保留在当前会话中
        let savedTutor: TutorProfile = fittedTutor;
        try {
          const saveResp = await fetch('/api/tutors', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ tutor: fittedTutor, imageBase64: base64 }),
          });
          const saveData = await saveResp.json();
          if (saveResp.ok && saveData.tutor) {
            savedTutor = saveData.tutor as TutorProfile;
          } else {
            console.warn('自定义人像保存失败，仅在当前会话有效：', saveData.error);
          }
        } catch {
          console.warn('自定义人像保存失败，仅在当前会话有效。');
        }

        setCustomTutors((prev) => [savedTutor, ...prev.filter((t) => t.id !== savedTutor.id)].slice(0, 12));
        setTutor(savedTutor);
        setIdentity(fittedTutor.identity);
        setManualOverrideActive(false);
        setAvatarMode('portrait');
        setRenderMode('pbr');
        setCameraPreset('portrait');
        setEmotion('delighted');
        setHeadNodTrigger((n) => n + 1);
        setActiveTab('dialogue');

        setMessages([
          {
            id: `welcome-${fittedTutor.id}`,
            role: 'tutor',
            text: fittedTutor.greeting[languageMode] || fittedTutor.greeting.bilingual,
            phoneticTip: data.summary || '已同步更新面部比例、肤色、发色、瞳色与推荐音色；你可在“身份参数”中继续微调。',
            emotion: 'delighted',
            timestamp: Date.now(),
          },
        ]);

        if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) {
          wsRef.current.send(
            JSON.stringify({
              type: 'update_context',
              persona: fittedTutor.systemPersona,
              scenarioContext: scenario.systemContext,
              languageMode,
            })
          );
        }
      } catch {
        setErrorBanner('上传或解析图片时出错，请换一张清晰的人像照片重试。');
        setEmotion('neutral');
      } finally {
        setIsPhotoFitting(false);
      }
    },
    [customGlbUrl, languageMode, scenario.systemContext]
  );

  const handleRemoveCustomTutor = (id: string) => {
    setCustomTutors((prev) => prev.filter((item) => item.id !== id));
    fetch(`/api/tutors/${encodeURIComponent(id)}`, { method: 'DELETE' }).catch(() => {
      // 忽略：删除失败只影响下次加载
    });
    if (tutor.id === id) {
      handleSelectTutor(TUTOR_PROFILES[0]);
    }
  };

  const handleDragOver = (e: React.DragEvent) => {
    if (e.dataTransfer.types.includes('Files')) {
      e.preventDefault();
      setIsDraggingImage(true);
    }
  };

  const handleDragLeave = (e: React.DragEvent) => {
    if (e.currentTarget === e.target) {
      setIsDraggingImage(false);
    }
  };

  const handleDrop = (e: React.DragEvent) => {
    e.preventDefault();
    setIsDraggingImage(false);
    const file = e.dataTransfer.files?.[0];
    if (!file) return;
    if (file.name.toLowerCase().endsWith('.glb') || file.name.toLowerCase().endsWith('.gltf')) {
      handleUploadGlb(file);
    } else if (file.type.startsWith('image/')) {
      void handleUploadPhoto(file);
    } else {
      setErrorBanner('仅支持拖入人像图片（JPG/PNG/WebP）或 GNM 导出的 .glb 模型。');
    }
  };

  const latestTutorMsg = [...messages].reverse().find((m) => m.role === 'tutor');
  // 近距离上传人像的嘴部位置偏低，字幕放底部会挡住口型，改到顶部。
  const captionAtTop = Boolean(tutor.isCustomPhoto && (tutor.landmarks?.mouthCenter.y ?? 0) > 0.6);
  const activeBackdrop =
    SCENE_BACKDROPS.find((b) => b.id === backdropId) ?? SCENE_BACKDROPS[1];

  return (
    <div
      className="relative h-screen w-screen overflow-hidden bg-[#0b0e14] text-[#edf0f5]"
      onDragOver={handleDragOver}
      onDragLeave={handleDragLeave}
      onDrop={handleDrop}
    >
      {isDraggingImage && (
        <div
          className="pointer-events-none fixed inset-0 z-50 flex items-center justify-center border-2 border-dashed border-[#60a5fa]/70"
          style={{ backgroundColor: 'rgba(11, 14, 20, 0.72)' }}
        >
          <p className="text-base font-medium text-white">松开以上传人像照片或 .glb 模型更换数字人</p>
        </div>
      )}
      {/* Full-viewport Digital Human Stage: Photorealistic Portrait (default) or GNM 3D Anatomy */}
      <div className="absolute inset-0 z-0">
        {avatarMode === 'portrait' ? (
          <RealisticPortraitStage
            tutor={tutor}
            emotion={emotion}
            headNodTrigger={headNodTrigger}
            audioEngineRef={audioEngineRef}
            fallbackSpeaking={fallbackSpeaking}
            showLandmarkGuides={showLandmarkGuides}
            teethConfig={teethConfig}
            onLiveWeightsSample={setLiveSampleWeights}
          />
        ) : (
          <GnmViewport
            tutor={tutor}
            identity={identity}
            emotion={emotion}
            renderMode={renderMode}
            backdrop={activeBackdrop}
            cameraPreset={cameraPreset}
            manualWeights={manualWeights}
            manualOverrideActive={manualOverrideActive}
            manualGaze={{ yaw: 0, pitch: 0 }}
            headNodTrigger={headNodTrigger}
            audioEngineRef={audioEngineRef}
            customGlbUrl={customGlbUrl}
            onLiveWeightsSample={setLiveSampleWeights}
            onCustomGlbLoaded={(info) =>
              setCustomGlbInfo({ ...info, name: customGlbNameRef.current })
            }
            onCustomGlbError={(msg) => setErrorBanner(msg)}
          />
        )}
      </div>

      {/* Top Bar Contract: 3 clean zones separated by gap-8 */}
      <header className="pointer-events-none fixed inset-x-0 top-0 z-30 flex items-center justify-between gap-8 px-6 py-4">
        {/* Zone 1: Single wordmark */}
        <button
          type="button"
          onClick={() => {
            setActiveTab('dialogue');
            setDockExpanded(true);
            setCameraPreset('portrait');
          }}
          className="pointer-events-auto text-lg font-semibold tracking-tight text-white whitespace-nowrap shrink-0"
        >
          GNM Studio
        </button>

        {/* Zone 2: 4 single-line text nav tabs */}
        <nav className="pointer-events-auto flex items-center gap-6 text-sm font-medium">
          {([
            { id: 'dialogue', label: '实时对话' },
            { id: 'courses', label: '课程场景' },
            { id: 'gnm', label: '表情参数' },
            { id: 'architecture', label: '模型说明' },
          ] as const).map((tab) => {
            const active = activeTab === tab.id;
            return (
              <button
                key={tab.id}
                type="button"
                onClick={() => {
                  setActiveTab(tab.id);
                  setDockExpanded(true);
                }}
                className={`relative py-1 transition-colors whitespace-nowrap shrink-0 ${
                  active ? 'text-white' : 'text-[#94a3b8] hover:text-[#e2e8f0]'
                }`}
              >
                {tab.label}
                {active && (
                  <span className="absolute inset-x-0 -bottom-0.5 h-[1.5px] bg-[#60a5fa]" />
                )}
              </button>
            );
          })}
        </nav>

        {/* Zone 3: 1 primary action */}
        <button
          type="button"
          onClick={handleToggleLive}
          className={`pointer-events-auto rounded-lg px-4 py-2 text-xs font-medium transition-colors whitespace-nowrap shrink-0 ${
            liveStatus === 'connected'
              ? 'bg-[#dc2626] text-white hover:bg-[#b91c1c]'
              : 'bg-white text-[#0b0e14] hover:bg-[#e2e8f0]'
          }`}
        >
          {liveStatus === 'connected'
            ? '结束对话'
            : liveStatus === 'connecting'
              ? '连接中...'
              : '开始对话'}
        </button>
      </header>

      {/* Error banner (only visible on real failure) */}
      {errorBanner && (
        <div
          className="fixed left-1/2 top-16 z-40 flex max-w-[92vw] -translate-x-1/2 items-center gap-3 rounded-xl border border-[#ef4444]/40 px-4 py-2 text-xs text-[#fecaca]"
          style={{ backgroundColor: 'rgba(32, 14, 18, 0.94)' }}
        >
          <span>{errorBanner}</span>
          <button
            type="button"
            onClick={() => setErrorBanner(null)}
            className="text-white/70 hover:text-white"
          >
            关闭
          </button>
        </div>
      )}

      {/* Subtle Live Bilingual Caption Overlay (never blocks face center) */}
      {latestTutorMsg && activeTab === 'dialogue' && (
        <div
          className={`pointer-events-none fixed left-0 right-0 z-10 flex justify-center px-4 transition-transform duration-200 md:right-[572px] ${
            captionAtTop ? 'top-20' : 'bottom-6'
          }`}
        >
          <div
            className="pointer-events-auto max-w-2xl rounded-xl border border-white/10 px-4 py-2.5 text-center shadow-xl"
            style={{ backgroundColor: 'rgba(11, 14, 20, 0.8)' }}
          >
            <p className="text-[15px] leading-snug text-[#f1f5f9]">{latestTutorMsg.text}</p>
            {latestTutorMsg.translation && (
              <p className="mt-1 text-xs text-[#94a3b8]">{latestTutorMsg.translation}</p>
            )}
            {latestTutorMsg.phoneticTip && (
              <p className="mt-1 text-[11px] text-[#93c5fd]">{latestTutorMsg.phoneticTip}</p>
            )}
          </div>
        </div>
      )}

      {/* Unified Collapsible Bottom Dock */}
      <StudioDock
        activeTab={activeTab}
        dockExpanded={dockExpanded}
        onToggleDock={() => setDockExpanded((prev) => !prev)}
        tutor={tutor}
        onSelectTutor={handleSelectTutor}
        scenario={scenario}
        onSelectScenario={handleSelectScenario}
        languageMode={languageMode}
        onSelectLanguageMode={handleSelectLanguageMode}
        liveStatus={liveStatus}
        onToggleLive={handleToggleLive}
        micLevel={micLevel}
        isChatLoading={isChatLoading}
        isSpeaking={isSpeaking}
        inputText={inputText}
        onInputTextChange={setInputText}
        onSendMessage={(text) => void handleSendMessage(text)}
        suggestedReplies={suggestedReplies}
        messages={messages}
        onPlayTutorAudio={(text) => void playTutorAudio(text)}
        renderMode={renderMode}
        onChangeRenderMode={setRenderMode}
        cameraPreset={cameraPreset}
        onChangeCameraPreset={setCameraPreset}
        identity={identity}
        onChangeIdentity={setIdentity}
        onRandomizeIdentity={handleRandomizeIdentity}
        manualWeights={manualWeights}
        manualOverrideActive={manualOverrideActive}
        onChangeManualWeight={handleChangeManualWeight}
        onApplyArticulationCue={handleApplyArticulationCue}
        onResetManualWeights={handleResetManualWeights}
        emotion={emotion}
        onChangeEmotion={setEmotion}
        liveSampleWeights={liveSampleWeights}
        customGlbInfo={customGlbInfo}
        onUploadGlb={handleUploadGlb}
        onClearGlb={handleClearGlb}
        customTutors={customTutors}
        isPhotoFitting={isPhotoFitting}
        onUploadPhoto={(file) => void handleUploadPhoto(file)}
        onRemoveCustomTutor={handleRemoveCustomTutor}
        backdropId={backdropId}
        onChangeBackdrop={setBackdropId}
        avatarMode={avatarMode}
        onChangeAvatarMode={setAvatarMode}
        onChangeLandmarks={handleChangeLandmarks}
        onRedetectLandmarks={() => void handleRedetectLandmarks()}
        onSaveLandmarks={() => void handleSaveLandmarks()}
        isSavingLandmarks={isSavingLandmarks}
        landmarksDirty={landmarksDirty}
        showLandmarkGuides={showLandmarkGuides}
        onToggleLandmarkGuides={() => setShowLandmarkGuides((prev) => !prev)}
        teethConfig={teethConfig}
        onChangeTeeth={handleChangeTeeth}
        onResetTeeth={handleResetTeeth}
        onSaveTeeth={() => void handleSaveTeeth()}
        isSavingTeeth={isSavingTeeth}
        teethDirty={teethDirty}
      />
    </div>
  );
}
