import React, { useRef, useState } from 'react';
import {
  ChevronDown,
  ChevronUp,
  Copy,
  Check,
  Crosshair,
  ExternalLink,
  History,
  ImagePlus,
  Loader2,
  Mic,
  MicOff,
  RotateCcw,
  Send,
  Shuffle,
  Smile,
  Upload,
  Volume2,
  X,
} from 'lucide-react';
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
  TutorProfile,
} from '../types';
import { DEFAULT_TEETH_CONFIG } from '../types';
import {
  EMOTION_LABELS_ZH,
  OPENXR_CHANNEL_LABELS,
} from '../gnm/openxrBlendshapes';
import {
  ARTICULATION_CUES,
  SCENARIO_PRESETS,
  SCENE_BACKDROPS,
  TUTOR_PROFILES,
} from '../gnm/presets';

interface StudioDockProps {
  activeTab: ActiveTab;
  dockExpanded: boolean;
  onToggleDock: () => void;
  tutor: TutorProfile;
  onSelectTutor: (tutor: TutorProfile) => void;
  scenario: ScenarioPreset;
  onSelectScenario: (scenario: ScenarioPreset) => void;
  languageMode: LanguageMode;
  onSelectLanguageMode: (mode: LanguageMode) => void;
  liveStatus: LiveConnectionStatus;
  onToggleLive: () => void;
  micLevel: number;
  isChatLoading: boolean;
  isSpeaking: boolean;
  inputText: string;
  onInputTextChange: (val: string) => void;
  onSendMessage: (text: string) => void;
  suggestedReplies: string[];
  messages: DialogueMessage[];
  onPlayTutorAudio: (text: string) => void;
  renderMode: RenderMode;
  onChangeRenderMode: (mode: RenderMode) => void;
  cameraPreset: CameraPreset;
  onChangeCameraPreset: (preset: CameraPreset) => void;
  identity: GnmIdentityParams;
  onChangeIdentity: (next: GnmIdentityParams) => void;
  onRandomizeIdentity: () => void;
  manualWeights: Partial<OpenXRWeights>;
  manualOverrideActive: boolean;
  onChangeManualWeight: (key: keyof OpenXRWeights, value: number) => void;
  onApplyArticulationCue: (cue: ArticulationCue) => void;
  onResetManualWeights: () => void;
  emotion: EmotionState;
  onChangeEmotion: (emotion: EmotionState) => void;
  liveSampleWeights: OpenXRWeights;
  customGlbInfo: { meshCount: number; morphCount: number; name: string } | null;
  onUploadGlb: (file: File) => void;
  onClearGlb: () => void;
  customTutors: TutorProfile[];
  isPhotoFitting: boolean;
  onUploadPhoto: (file: File) => void;
  onRemoveCustomTutor: (id: string) => void;
  backdropId: SceneBackdropId;
  onChangeBackdrop: (id: SceneBackdropId) => void;
  avatarMode: AvatarMode;
  onChangeAvatarMode: (mode: AvatarMode) => void;
  onChangeLandmarks: (next: PortraitLandmarks) => void;
  onRedetectLandmarks: () => void;
  onSaveLandmarks: () => void;
  isSavingLandmarks: boolean;
  landmarksDirty: boolean;
  showLandmarkGuides: boolean;
  onToggleLandmarkGuides: () => void;
  teethConfig: TeethConfig;
  onChangeTeeth: (next: TeethConfig) => void;
  onResetTeeth: () => void;
  onSaveTeeth: () => void;
  isSavingTeeth: boolean;
  teethDirty: boolean;
}

const IDENTITY_SLIDERS: Array<{ key: keyof GnmIdentityParams; label: string; min: number; max: number }> = [
  { key: 'faceWidth', label: '面部宽度', min: -1, max: 1 },
  { key: 'jawWidth', label: '下颌宽度', min: -1, max: 1 },
  { key: 'cheekboneProminence', label: '颧骨轮廓', min: -1, max: 1 },
  { key: 'noseBridgeHeight', label: '鼻梁高度', min: -1, max: 1 },
  { key: 'noseWidth', label: '鼻翼宽度', min: -1, max: 1 },
  { key: 'lipFullness', label: '唇部饱满度', min: -1, max: 1 },
  { key: 'browArch', label: '眉峰弧度', min: -1, max: 1 },
  { key: 'eyeSpacing', label: '眼距', min: -1, max: 1 },
  { key: 'chinLength', label: '下巴长度', min: -1, max: 1 },
  { key: 'headScale', label: '头颅比例', min: -0.5, max: 0.5 },
];

const QUICK_EMOTIONS: EmotionState[] = [
  'neutral',
  'warm_smile',
  'encouraging',
  'curious',
  'thoughtful',
  'delighted',
];

const FALLBACK_LANDMARKS: PortraitLandmarks = {
  leftEye: { x: 0.442, y: 0.313 },
  rightEye: { x: 0.573, y: 0.31 },
  eyeW: 0.056,
  eyeH: 0.017,
  mouthCenter: { x: 0.509, y: 0.417 },
  mouthW: 0.128,
  chinBottomY: 0.491,
};

type LandmarkSliderProps = {
  label: string;
  value: number;
  min: number;
  max: number;
  step: number;
  onChange: (v: number) => void;
};

const LandmarkSlider: React.FC<LandmarkSliderProps> = ({
  label,
  value,
  min,
  max,
  step,
  onChange,
}) => (
  <label className="flex flex-col gap-1">
    <div className="flex items-center justify-between text-[11px]">
      <span className="text-[#cbd5e1]">{label}</span>
      <span className="font-mono tabular-nums text-[#93c5fd]">{value.toFixed(3)}</span>
    </div>
    <input
      type="range"
      min={min}
      max={max}
      step={step}
      value={value}
      onChange={(e) => onChange(Number(e.target.value))}
      className="studio-range"
    />
  </label>
);

const TEETH_PRESETS: { label: string; config: TeethConfig }[] = [
  { label: '自然白', config: { brightness: 1.0, warmth: 0.25, height: 1.0, gap: 0.25, verticalGap: 0.5, count: 12 } },
  { label: '暖白', config: { brightness: 0.95, warmth: 0.5, height: 1.0, gap: 0.25, verticalGap: 0.5, count: 12 } },
  { label: '柔和肤感', config: DEFAULT_TEETH_CONFIG },
  { label: '整齐紧密', config: { brightness: 0.9, warmth: 0.35, height: 0.9, gap: 0.08, verticalGap: 0.35, count: 14 } },
];

const TeethSlider: React.FC<LandmarkSliderProps & { display?: (v: number) => string }> = ({
  label,
  value,
  min,
  max,
  step,
  onChange,
  display,
}) => (
  <label className="flex flex-col gap-1">
    <div className="flex items-center justify-between text-[11px]">
      <span className="text-[#cbd5e1]">{label}</span>
      <span className="font-mono tabular-nums text-[#93c5fd]">
        {display ? display(value) : value.toFixed(2)}
      </span>
    </div>
    <input
      type="range"
      min={min}
      max={max}
      step={step}
      value={value}
      onChange={(e) => onChange(Number(e.target.value))}
      className="studio-range"
    />
  </label>
);

export const StudioDock: React.FC<StudioDockProps> = ({
  activeTab,
  dockExpanded,
  onToggleDock,
  tutor,
  onSelectTutor,
  scenario,
  onSelectScenario,
  languageMode,
  onSelectLanguageMode,
  liveStatus,
  onToggleLive,
  micLevel,
  isChatLoading,
  isSpeaking,
  inputText,
  onInputTextChange,
  onSendMessage,
  suggestedReplies,
  messages,
  onPlayTutorAudio,
  renderMode,
  onChangeRenderMode,
  cameraPreset,
  onChangeCameraPreset,
  identity,
  onChangeIdentity,
  onRandomizeIdentity,
  manualWeights,
  manualOverrideActive,
  onChangeManualWeight,
  onApplyArticulationCue,
  onResetManualWeights,
  emotion,
  onChangeEmotion,
  liveSampleWeights,
  customGlbInfo,
  onUploadGlb,
  onClearGlb,
  customTutors,
  isPhotoFitting,
  onUploadPhoto,
  onRemoveCustomTutor,
  backdropId,
  onChangeBackdrop,
  avatarMode,
  onChangeAvatarMode,
  onChangeLandmarks,
  onRedetectLandmarks,
  onSaveLandmarks,
  isSavingLandmarks,
  landmarksDirty,
  showLandmarkGuides,
  onToggleLandmarkGuides,
  teethConfig,
  onChangeTeeth,
  onResetTeeth,
  onSaveTeeth,
  isSavingTeeth,
  teethDirty,
}) => {
  const [gnmSubTab, setGnmSubTab] = useState<'expression' | 'identity' | 'phonetics'>('phonetics');
  const [showHistory, setShowHistory] = useState(false);
  const [showLandmarkTuner, setShowLandmarkTuner] = useState(false);
  const [showTeethTuner, setShowTeethTuner] = useState(false);
  const [copiedJson, setCopiedJson] = useState(false);
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const photoInputRef = useRef<HTMLInputElement | null>(null);

  const handleCopyJson = async () => {
    const payload = {
      schema: 'google-gnm-openxr-v1',
      identity,
      emotion,
      openxrBlendshapes: Object.fromEntries(
        Object.entries(liveSampleWeights).map(([k, v]) => [k, Number(v.toFixed(4))])
      ),
    };
    try {
      await navigator.clipboard.writeText(JSON.stringify(payload, null, 2));
      setCopiedJson(true);
      window.setTimeout(() => setCopiedJson(false), 1800);
    } catch {
      // clipboard fallback ignored safely
    }
  };

  const handleFormSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    if (!inputText.trim() || isChatLoading) return;
    onSendMessage(inputText.trim());
  };

  const activePrompts = suggestedReplies.length > 0 ? suggestedReplies : scenario.starterPrompts;

  const activeLandmarks = tutor.landmarks ?? FALLBACK_LANDMARKS;
  const updatePoint = (key: 'mouthCenter' | 'leftEye' | 'rightEye', axis: 'x' | 'y', value: number) =>
    onChangeLandmarks({
      ...activeLandmarks,
      [key]: { ...activeLandmarks[key], [axis]: value },
    });

  return (
    <div className="pointer-events-none fixed bottom-0 right-0 top-20 z-20 flex w-[560px] max-w-[92vw] flex-col items-stretch justify-end px-3 pb-4">
      <input
        ref={photoInputRef}
        type="file"
        accept="image/png,image/jpeg,image/webp"
        className="hidden"
        onChange={(e) => {
          const file = e.target.files?.[0];
          if (file) onUploadPhoto(file);
          e.target.value = '';
        }}
      />
      {/* Optional compact history popover strictly above dock when toggled */}
      {showHistory && dockExpanded && activeTab === 'dialogue' && (
        <div
          className="pointer-events-auto mb-2 w-full rounded-xl border border-white/10 p-4 shadow-2xl"
          style={{ backgroundColor: 'rgba(13, 17, 24, 0.94)' }}
        >
          <div className="mb-3 flex items-center justify-between border-b border-white/10 pb-2">
            <span className="text-sm font-medium text-[#edf0f5]">对话记录与词汇提示</span>
            <button
              type="button"
              onClick={() => setShowHistory(false)}
              className="rounded-md p-1 text-[#94a3b8] transition-colors hover:bg-white/10 hover:text-white"
              aria-label="关闭对话记录"
            >
              <X className="h-4 w-4" />
            </button>
          </div>
          <div className="studio-scroll max-h-56 space-y-3 overflow-y-auto pr-1">
            {messages.length === 0 ? (
              <p className="py-4 text-center text-sm text-[#94a3b8]">还没有对话记录，开始说话或输入一句问候吧。</p>
            ) : (
              messages.map((m) => (
                <div
                  key={m.id}
                  className={`flex flex-col gap-1 border-b border-white/5 pb-3 last:border-b-0 ${
                    m.role === 'user' ? 'items-end' : 'items-start'
                  }`}
                >
                  <div className="flex items-center gap-2 text-xs text-[#94a3b8]">
                    <span>{m.role === 'user' ? '你' : tutor.name}</span>
                    {m.role === 'tutor' && m.emotion && (
                      <>
                        <span aria-hidden="true">·</span>
                        <span>{EMOTION_LABELS_ZH[m.emotion]}</span>
                      </>
                    )}
                    {m.role === 'tutor' && (
                      <button
                        type="button"
                        onClick={() => onPlayTutorAudio(m.text)}
                        className="ml-1 inline-flex items-center gap-1 text-[#60a5fa] hover:text-[#93c5fd]"
                        title="重播发音"
                      >
                        <Volume2 className="h-3.5 w-3.5" />
                        <span>朗读</span>
                      </button>
                    )}
                  </div>
                  <p
                    className={`max-w-[85%] rounded-lg px-3 py-2 text-sm leading-relaxed ${
                      m.role === 'user'
                        ? 'bg-[#2563eb]/25 text-[#edf0f5]'
                        : 'bg-white/[0.06] text-[#edf0f5]'
                    }`}
                  >
                    {m.text}
                  </p>
                  {m.translation && (
                    <p className="max-w-[85%] text-xs text-[#94a3b8]">{m.translation}</p>
                  )}
                  {m.phoneticTip && (
                    <p className="max-w-[85%] text-xs text-[#93c5fd]">口型与发音：{m.phoneticTip}</p>
                  )}
                  {m.feedback && (
                    <p className="max-w-[85%] text-xs text-[#cbd5e1]">表达建议：{m.feedback}</p>
                  )}
                  {m.vocabHighlights && m.vocabHighlights.length > 0 && (
                    <div className="flex flex-wrap gap-x-3 gap-y-1 text-xs text-[#94a3b8]">
                      {m.vocabHighlights.map((v, idx) => (
                        <span key={idx}>
                          <span className="font-medium text-[#e2e8f0]">{v.term}</span>{' '}
                          <span className="font-mono text-[11px]">{v.reading}</span> · {v.meaning}
                        </span>
                      ))}
                    </div>
                  )}
                </div>
              ))
            )}
          </div>
        </div>
      )}

      {/* Mouth landmark fine-tuner popover */}
      {showLandmarkTuner && dockExpanded && activeTab === 'dialogue' && (
        <div
          className="pointer-events-auto mb-2 w-full rounded-xl border border-[#fbbf24]/25 p-4 shadow-2xl"
          style={{ backgroundColor: 'rgba(13, 17, 24, 0.96)' }}
        >
          <div className="mb-3 flex items-center justify-between border-b border-white/10 pb-2">
            <div className="flex items-center gap-2">
              <Crosshair className="h-4 w-4 text-[#fbbf24]" />
              <span className="text-sm font-medium text-[#edf0f5]">嘴型定位微调</span>
              {landmarksDirty && (
                <span className="rounded bg-[#fbbf24]/15 px-1.5 py-0.5 text-[10px] text-[#fbbf24]">
                  未保存
                </span>
              )}
            </div>
            <button
              type="button"
              onClick={() => setShowLandmarkTuner(false)}
              className="rounded-md p-1 text-[#94a3b8] transition-colors hover:bg-white/10 hover:text-white"
              aria-label="关闭嘴型微调"
            >
              <X className="h-4 w-4" />
            </button>
          </div>

          <p className="mb-3 text-[11px] leading-relaxed text-[#94a3b8]">
            打开「显示定位标记」后，人像上的红圈=嘴中心、蓝色横线=嘴宽、紫线=下巴、绿点=眼睛。拖动滑块让标记贴合真实五官，嘴型即可对准。
          </p>

          <div className="mb-3 grid grid-cols-2 gap-x-5 gap-y-2.5">
            <LandmarkSlider label="嘴中心 · 左右" value={activeLandmarks.mouthCenter.x} min={0.2} max={0.8} step={0.002} onChange={(v) => updatePoint('mouthCenter', 'x', v)} />
            <LandmarkSlider label="嘴中心 · 上下" value={activeLandmarks.mouthCenter.y} min={0.25} max={0.85} step={0.002} onChange={(v) => updatePoint('mouthCenter', 'y', v)} />
            <LandmarkSlider label="嘴宽" value={activeLandmarks.mouthW} min={0.04} max={0.3} step={0.002} onChange={(v) => onChangeLandmarks({ ...activeLandmarks, mouthW: v })} />
            <LandmarkSlider label="下巴位置" value={activeLandmarks.chinBottomY} min={0.3} max={0.98} step={0.002} onChange={(v) => onChangeLandmarks({ ...activeLandmarks, chinBottomY: v })} />
            <LandmarkSlider label="左眼 · 上下" value={activeLandmarks.leftEye.y} min={0.1} max={0.6} step={0.002} onChange={(v) => updatePoint('leftEye', 'y', v)} />
            <LandmarkSlider label="右眼 · 上下" value={activeLandmarks.rightEye.y} min={0.1} max={0.6} step={0.002} onChange={(v) => updatePoint('rightEye', 'y', v)} />
          </div>

          <div className="flex flex-wrap items-center gap-2 border-t border-white/10 pt-3">
            <button
              type="button"
              onClick={onToggleLandmarkGuides}
              className={`inline-flex items-center gap-1.5 rounded-lg border px-3 py-1.5 text-xs font-medium transition-colors ${
                showLandmarkGuides
                  ? 'border-[#60a5fa]/60 bg-[#60a5fa]/15 text-[#93c5fd]'
                  : 'border-white/10 bg-white/[0.04] text-[#cbd5e1] hover:bg-white/[0.1]'
              }`}
            >
              {showLandmarkGuides ? '隐藏定位标记' : '显示定位标记'}
            </button>
            <button
              type="button"
              onClick={onRedetectLandmarks}
              disabled={isPhotoFitting}
              className="inline-flex items-center gap-1.5 rounded-lg border border-white/10 bg-white/[0.04] px-3 py-1.5 text-xs text-[#cbd5e1] transition-colors hover:bg-white/[0.1] disabled:opacity-50"
            >
              {isPhotoFitting ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <RotateCcw className="h-3.5 w-3.5" />}
              重新识别
            </button>
            <button
              type="button"
              onClick={onSaveLandmarks}
              disabled={isSavingLandmarks || !tutor.isCustomPhoto}
              className="ml-auto inline-flex items-center gap-1.5 rounded-lg border border-[#60a5fa]/50 bg-[#2563eb] px-3 py-1.5 text-xs font-medium text-white transition-colors hover:bg-[#1d4ed8] disabled:opacity-50"
              title={tutor.isCustomPhoto ? '保存后刷新仍生效' : '内置导师不可保存微调'}
            >
              {isSavingLandmarks ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Check className="h-3.5 w-3.5" />}
              保存微调
            </button>
          </div>
          {!tutor.isCustomPhoto && (
            <p className="mt-2 text-[11px] text-[#fbbf24]">当前为内置导师，微调仅本次会话有效；上传照片生成自定义形象后可永久保存。</p>
          )}
        </div>
      )}

      {/* Teeth appearance tuner popover — per-tutor, live preview, saved to server */}
      {showTeethTuner && dockExpanded && activeTab === 'dialogue' && (
        <div
          className="pointer-events-auto mb-2 w-full rounded-xl border border-[#34d399]/25 p-4 shadow-2xl"
          style={{ backgroundColor: 'rgba(13, 17, 24, 0.96)' }}
        >
          <div className="mb-3 flex items-center justify-between border-b border-white/10 pb-2">
            <div className="flex items-center gap-2">
              <Smile className="h-4 w-4 text-[#34d399]" />
              <span className="text-sm font-medium text-[#edf0f5]">牙齿外观调整</span>
              {teethDirty && (
                <span className="rounded bg-[#fbbf24]/15 px-1.5 py-0.5 text-[10px] text-[#fbbf24]">未保存</span>
              )}
            </div>
            <button
              type="button"
              onClick={() => setShowTeethTuner(false)}
              className="rounded-md p-1 text-[#94a3b8] transition-colors hover:bg-white/10 hover:text-white"
              aria-label="关闭牙齿调整"
            >
              <X className="h-4 w-4" />
            </button>
          </div>

          <p className="mb-3 text-[11px] leading-relaxed text-[#94a3b8]">
            拖动滑块即时预览（需张嘴时观察）。此配置属于当前数字人「{tutor.name}」，保存后刷新仍生效，不同数字人互不影响。
          </p>

          <div className="mb-3 grid grid-cols-2 gap-x-5 gap-y-2.5">
            <TeethSlider label="亮度" value={teethConfig.brightness} min={0.5} max={1.3} step={0.01} onChange={(v) => onChangeTeeth({ ...teethConfig, brightness: v })} display={(v) => `${Math.round(v * 100)}%`} />
            <TeethSlider label="暖度（近肤色）" value={teethConfig.warmth} min={0} max={1} step={0.01} onChange={(v) => onChangeTeeth({ ...teethConfig, warmth: v })} display={(v) => `${Math.round(v * 100)}%`} />
            <TeethSlider label="牙冠高度" value={teethConfig.height} min={0.5} max={1.5} step={0.01} onChange={(v) => onChangeTeeth({ ...teethConfig, height: v })} display={(v) => `${Math.round(v * 100)}%`} />
            <TeethSlider label="牙缝宽度" value={teethConfig.gap} min={0} max={1} step={0.01} onChange={(v) => onChangeTeeth({ ...teethConfig, gap: v })} display={(v) => `${Math.round(v * 100)}%`} />
            <TeethSlider label="上下空隙" value={teethConfig.verticalGap} min={0} max={1} step={0.01} onChange={(v) => onChangeTeeth({ ...teethConfig, verticalGap: v })} display={(v) => `${Math.round(v * 100)}%`} />
            <TeethSlider label="牙齿数量" value={teethConfig.count} min={8} max={16} step={1} onChange={(v) => onChangeTeeth({ ...teethConfig, count: v })} display={(v) => `${v} 颗`} />
          </div>

          <div className="mb-3 border-t border-white/10 pt-3">
            <div className="mb-2 text-[11px] text-[#94a3b8]">快速预设</div>
            <div className="flex flex-wrap gap-1.5">
              {TEETH_PRESETS.map((preset) => (
                <button
                  key={preset.label}
                  type="button"
                  onClick={() => onChangeTeeth({ ...preset.config })}
                  className="rounded-md border border-white/10 bg-white/[0.04] px-2.5 py-1 text-[11px] text-[#cbd5e1] transition-colors hover:border-[#34d399]/50 hover:text-white"
                >
                  {preset.label}
                </button>
              ))}
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2 border-t border-white/10 pt-3">
            <button
              type="button"
              onClick={onResetTeeth}
              className="inline-flex items-center gap-1.5 rounded-lg border border-white/10 bg-white/[0.04] px-3 py-1.5 text-xs text-[#cbd5e1] transition-colors hover:bg-white/[0.1]"
            >
              <RotateCcw className="h-3.5 w-3.5" />
              恢复默认
            </button>
            <button
              type="button"
              onClick={onSaveTeeth}
              disabled={isSavingTeeth}
              className="ml-auto inline-flex items-center gap-1.5 rounded-lg border border-[#34d399]/50 bg-[#059669] px-3 py-1.5 text-xs font-medium text-white transition-colors hover:bg-[#047857] disabled:opacity-50"
            >
              {isSavingTeeth ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Check className="h-3.5 w-3.5" />}
              保存此数字人牙齿
            </button>
          </div>
        </div>
      )}

      {/* Collapse / Expand toggle tab perched directly above dock */}
      <button
        type="button"
        onClick={onToggleDock}
        className="pointer-events-auto mb-1.5 inline-flex items-center gap-1.5 self-end rounded-full border border-white/10 px-3.5 py-1 text-xs text-[#cbd5e1] transition-colors hover:border-white/25 hover:text-white whitespace-nowrap shrink-0"
        style={{ backgroundColor: 'rgba(13, 17, 24, 0.86)' }}
        title="快捷键 H"
      >
        {dockExpanded ? (
          <>
            <ChevronDown className="h-3.5 w-3.5" />
            <span>收起面板</span>
          </>
        ) : (
          <>
            <ChevronUp className="h-3.5 w-3.5" />
            <span>展开面板</span>
          </>
        )}
      </button>

      {/* Main unified collapsible bottom dock */}
      {dockExpanded && (
        <div
          className="pointer-events-auto w-full rounded-2xl border border-white/10 p-4 shadow-2xl"
          style={{ backgroundColor: 'rgba(15, 19, 27, 0.92)' }}
        >
          {/* TAB 1: Real-Time Dialogue & Voice Input */}
          {activeTab === 'dialogue' && (
            <div className="space-y-3">
              {/* Quick suggested starter prompts */}
              <div className="studio-scroll flex items-center gap-2 overflow-x-auto pb-0.5">
                {activePrompts.map((prompt, idx) => (
                  <button
                    key={`${idx}-${prompt}`}
                    type="button"
                    onClick={() => onSendMessage(prompt)}
                    disabled={isChatLoading}
                    className="rounded-lg border border-white/10 bg-white/[0.04] px-3 py-1.5 text-xs text-[#cbd5e1] transition-colors hover:border-white/25 hover:bg-white/[0.09] hover:text-white disabled:opacity-50 whitespace-nowrap shrink-0"
                  >
                    {prompt}
                  </button>
                ))}
              </div>

              {/* Primary input bar + live voice mic + history button */}
              <div className="flex items-center gap-2.5">
                <button
                  type="button"
                  onClick={onToggleLive}
                  className={`inline-flex h-11 shrink-0 items-center gap-2 rounded-xl px-4 text-sm font-medium transition-colors whitespace-nowrap ${
                    liveStatus === 'connected'
                      ? 'bg-[#dc2626] text-white hover:bg-[#b91c1c]'
                      : liveStatus === 'connecting'
                        ? 'bg-[#2563eb]/70 text-white'
                        : 'bg-[#2563eb] text-white hover:bg-[#1d4ed8]'
                  }`}
                >
                  {liveStatus === 'connected' ? (
                    <MicOff className="h-4 w-4" />
                  ) : (
                    <Mic className="h-4 w-4" />
                  )}
                  <span>
                    {liveStatus === 'connected'
                      ? '停止通话'
                      : liveStatus === 'connecting'
                        ? '连接中...'
                        : '实时语音'}
                  </span>
                  {liveStatus === 'connected' && (
                    <span className="ml-0.5 flex h-3.5 items-end gap-[2px]" aria-hidden="true">
                      {[0.35, 0.7, 1, 0.6].map((mul, i) => (
                        <span
                          key={i}
                          className="w-[2.5px] rounded-sm bg-white transition-transform duration-75"
                          style={{
                            height: '12px',
                            transform: `scaleY(${Math.max(0.22, Math.min(1, micLevel * mul + 0.15))})`,
                            transformOrigin: 'bottom',
                          }}
                        />
                      ))}
                    </span>
                  )}
                </button>

                <form onSubmit={handleFormSubmit} className="flex min-w-0 flex-1 items-center gap-2">
                  <input
                    type="text"
                    value={inputText}
                    onChange={(e) => onInputTextChange(e.target.value)}
                    placeholder={
                      languageMode === 'en'
                        ? '输入英语或中文与导师对话...'
                        : languageMode === 'zh'
                          ? '输入中文练习对话与声调...'
                          : '输入英语或汉语，开启实时对话与发音指导...'
                    }
                    className="h-11 min-w-0 flex-1 rounded-xl border border-white/10 bg-black/35 px-3.5 text-sm text-[#edf0f5] placeholder-[#64748b] outline-none transition-colors focus:border-[#60a5fa]"
                  />
                  <button
                    type="submit"
                    disabled={isChatLoading || !inputText.trim()}
                    className="inline-flex h-11 w-11 shrink-0 items-center justify-center rounded-xl border border-white/10 bg-white/[0.08] text-[#edf0f5] transition-colors hover:bg-white/[0.14] disabled:opacity-40"
                    aria-label="发送消息"
                  >
                    <Send className="h-4 w-4" />
                  </button>
                </form>

                <button
                  type="button"
                  onClick={() => setShowHistory((prev) => !prev)}
                  className={`inline-flex h-11 shrink-0 items-center gap-1.5 rounded-xl border px-3 text-xs font-medium transition-colors whitespace-nowrap ${
                    showHistory
                      ? 'border-[#60a5fa]/60 bg-[#60a5fa]/15 text-[#93c5fd]'
                      : 'border-white/10 bg-white/[0.04] text-[#cbd5e1] hover:bg-white/[0.1] hover:text-white'
                  }`}
                >
                  <History className="h-4 w-4" />
                  <span>记录</span>
                </button>
              </div>

              {/* Quiet metadata line */}
              <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-[#94a3b8]">
                <div className="flex items-center gap-2">
                  <span>{tutor.name}</span>
                  <span aria-hidden="true">·</span>
                  <span>{scenario.title}</span>
                  <span aria-hidden="true">·</span>
                  <span>{EMOTION_LABELS_ZH[emotion]}</span>
                  {isSpeaking && (
                    <>
                      <span aria-hidden="true">·</span>
                      <span className="text-[#93c5fd]">语音口型同步中</span>
                    </>
                  )}
                </div>
                  <div className="flex items-center gap-2">
                    <button
                      type="button"
                      onClick={() =>
                        onChangeAvatarMode(avatarMode === 'portrait' ? 'gnm3d' : 'portrait')
                      }
                      className="text-xs text-[#94a3b8] underline-offset-4 transition-colors hover:text-white hover:underline whitespace-nowrap"
                    >
                      {avatarMode === 'portrait' ? '切换 GNM 3D 解剖' : '返回写实人像'}
                    </button>
                    {avatarMode === 'gnm3d' && (
                      <>
                        <span aria-hidden="true">·</span>
                        <button
                          type="button"
                          onClick={() => {
                            const order = SCENE_BACKDROPS.map((b) => b.id);
                            const next = order[(order.indexOf(backdropId) + 1) % order.length];
                            onChangeBackdrop(next);
                          }}
                          className="text-xs text-[#94a3b8] underline-offset-4 transition-colors hover:text-white hover:underline whitespace-nowrap"
                        >
                          背景：{SCENE_BACKDROPS.find((b) => b.id === backdropId)?.label}
                        </button>
                      </>
                    )}
                    <span aria-hidden="true">·</span>
                    <button
                      type="button"
                      disabled={isPhotoFitting}
                      onClick={() => photoInputRef.current?.click()}
                      className="inline-flex items-center gap-1 text-xs text-[#93c5fd] underline-offset-4 transition-colors hover:text-white hover:underline disabled:opacity-50 whitespace-nowrap"
                    >
                      {isPhotoFitting ? (
                        <Loader2 className="h-3.5 w-3.5 animate-spin" />
                      ) : (
                        <ImagePlus className="h-3.5 w-3.5" />
                      )}
                      <span>{isPhotoFitting ? '正在识别人像...' : '上传照片换人像'}</span>
                    </button>
                    <span aria-hidden="true">·</span>
                    <button
                      type="button"
                      onClick={() => setShowLandmarkTuner((prev) => !prev)}
                      className={`inline-flex items-center gap-1 text-xs underline-offset-4 transition-colors hover:text-white hover:underline whitespace-nowrap ${
                        showLandmarkTuner ? 'text-[#fbbf24]' : 'text-[#94a3b8]'
                      }`}
                      title="手动校正嘴部定位点"
                    >
                      <Crosshair className="h-3.5 w-3.5" />
                      <span>嘴型微调</span>
                      {landmarksDirty && <span className="ml-0.5 text-[#fbbf24]">●</span>}
                    </button>
                    <span aria-hidden="true">·</span>
                    <button
                      type="button"
                      onClick={() => setShowTeethTuner((prev) => !prev)}
                      className={`inline-flex items-center gap-1 rounded-md border px-1.5 py-0.5 text-xs font-medium transition-colors whitespace-nowrap ${
                        showTeethTuner
                          ? 'border-[#34d399]/70 bg-[#34d399]/20 text-[#34d399]'
                          : 'border-[#38bdf8]/50 bg-[#38bdf8]/10 text-[#7dd3fc] hover:bg-[#38bdf8]/20 hover:text-white'
                      }`}
                      title="调整牙齿颜色、高度、牙缝，按数字人保存"
                    >
                      <Smile className="h-3.5 w-3.5" />
                      <span>牙齿调整</span>
                      {teethDirty && <span className="ml-0.5 text-[#fbbf24]">●</span>}
                    </button>
                    <span aria-hidden="true">·</span>
                    <button
                      type="button"
                      onClick={() => {
                        onChangeAvatarMode('gnm3d');
                        onChangeRenderMode(renderMode === 'anatomy' ? 'pbr' : 'anatomy');
                      }}
                      className="text-xs text-[#94a3b8] underline-offset-4 transition-colors hover:text-white hover:underline whitespace-nowrap"
                    >
                      {avatarMode === 'gnm3d' && renderMode === 'anatomy'
                        ? '关闭透视'
                        : '口腔/舌位解剖'}
                    </button>
                  </div>
              </div>
            </div>
          )}

          {/* TAB 2: Tutors, Language Mode & Learning Scenarios */}
          {activeTab === 'courses' && (
            <div className="space-y-4">
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div className="flex items-center gap-1 rounded-lg bg-black/35 p-1">
                  {([
                    { id: 'bilingual', label: '英汉双语' },
                    { id: 'en', label: '英语沉浸' },
                    { id: 'zh', label: '标准普通话' },
                  ] as const).map((item) => (
                    <button
                      key={item.id}
                      type="button"
                      onClick={() => onSelectLanguageMode(item.id)}
                      className={`rounded-md px-3 py-1.5 text-xs font-medium transition-colors whitespace-nowrap shrink-0 ${
                        languageMode === item.id
                          ? 'bg-white/[0.14] text-white'
                          : 'text-[#94a3b8] hover:text-white'
                      }`}
                    >
                      {item.label}
                    </button>
                  ))}
                </div>
                <button
                  type="button"
                  disabled={isPhotoFitting}
                  onClick={() => photoInputRef.current?.click()}
                  className="inline-flex items-center gap-1.5 rounded-lg border border-[#60a5fa]/40 bg-[#60a5fa]/12 px-3 py-1.5 text-xs font-medium text-[#bfdbfe] transition-colors hover:border-[#60a5fa]/70 hover:bg-[#60a5fa]/20 disabled:opacity-50 whitespace-nowrap shrink-0"
                >
                  {isPhotoFitting ? (
                    <Loader2 className="h-3.5 w-3.5 animate-spin" />
                  ) : (
                    <ImagePlus className="h-3.5 w-3.5" />
                  )}
                  <span>{isPhotoFitting ? '正在解析照片特征...' : '上传照片生成 3D 形象'}</span>
                </button>
              </div>

              {/* Tutor Profiles (preset + uploaded photo avatars) */}
              <div className="studio-scroll grid max-h-64 grid-cols-1 gap-2.5 overflow-y-auto pr-1">
                {[...customTutors, ...TUTOR_PROFILES].map((item) => {
                  const selected = item.id === tutor.id;
                  return (
                    <div
                      key={item.id}
                      onClick={() => onSelectTutor(item)}
                      role="button"
                      tabIndex={0}
                      onKeyDown={(e) => {
                        if (e.key === 'Enter' || e.key === ' ') {
                          e.preventDefault();
                          onSelectTutor(item);
                        }
                      }}
                      className={`group relative flex cursor-pointer items-start gap-2.5 rounded-xl border p-3 text-left transition-colors ${
                        selected
                          ? 'border-[#60a5fa]/70 bg-[#60a5fa]/12'
                          : 'border-white/10 bg-white/[0.03] hover:border-white/25 hover:bg-white/[0.06]'
                      }`}
                    >
                      {(item.portraitUrl || item.previewImageUrl) && (
                        <img
                          src={item.portraitUrl || item.previewImageUrl}
                          alt={item.name}
                          referrerPolicy="no-referrer"
                          className="h-12 w-10 shrink-0 rounded-lg border border-white/15 object-cover object-top"
                        />
                      )}
                      <div className="min-w-0 flex-1">
                        <span className="block truncate text-sm font-semibold text-[#edf0f5]">
                          {item.name}
                        </span>
                        <span className="mt-0.5 block truncate text-xs text-[#cbd5e1]">
                          {item.role}
                        </span>
                        <span className="mt-1 block truncate text-[11px] text-[#94a3b8]">
                          {item.languageLabel} · 音色 {item.voiceName}
                        </span>
                      </div>
                      {item.isCustomPhoto && (
                        <button
                          type="button"
                          onClick={(e) => {
                            e.stopPropagation();
                            onRemoveCustomTutor(item.id);
                          }}
                          className="rounded p-1 text-[#94a3b8] hover:bg-white/10 hover:text-white"
                          title="移除此形象"
                          aria-label="移除此形象"
                        >
                          <X className="h-3.5 w-3.5" />
                        </button>
                      )}
                    </div>
                  );
                })}
              </div>

              {/* Learning Scenarios */}
              <div className="studio-scroll flex gap-2.5 overflow-x-auto pb-1">
                {SCENARIO_PRESETS.map((sc) => {
                  const selected = sc.id === scenario.id;
                  return (
                    <button
                      key={sc.id}
                      type="button"
                      onClick={() => onSelectScenario(sc)}
                      className={`flex min-w-[205px] shrink-0 flex-col items-start rounded-xl border p-3 text-left transition-colors ${
                        selected
                          ? 'border-[#60a5fa]/70 bg-[#60a5fa]/12'
                          : 'border-white/10 bg-white/[0.03] hover:border-white/25 hover:bg-white/[0.06]'
                      }`}
                    >
                      <span className="text-sm font-medium text-[#edf0f5]">{sc.title}</span>
                      <span className="mt-0.5 text-[11px] text-[#94a3b8]">
                        {sc.subtitle} · {sc.difficulty}
                      </span>
                    </button>
                  );
                })}
              </div>

              {/* Avatar Engine Mode & Optional 3D Environment Backdrops */}
              <div className="flex flex-wrap items-center justify-between gap-2 border-t border-white/10 pt-2.5">
                <div className="flex items-center gap-1 rounded-lg bg-black/35 p-1">
                  <button
                    type="button"
                    onClick={() => onChangeAvatarMode('portrait')}
                    className={`rounded-md px-2.5 py-1 text-xs font-medium transition-colors whitespace-nowrap shrink-0 ${
                      avatarMode === 'portrait'
                        ? 'bg-white/[0.16] text-white'
                        : 'text-[#94a3b8] hover:text-white'
                    }`}
                  >
                    写实人像
                  </button>
                  <button
                    type="button"
                    onClick={() => onChangeAvatarMode('gnm3d')}
                    className={`rounded-md px-2.5 py-1 text-xs font-medium transition-colors whitespace-nowrap shrink-0 ${
                      avatarMode === 'gnm3d'
                        ? 'bg-white/[0.16] text-white'
                        : 'text-[#94a3b8] hover:text-white'
                    }`}
                  >
                    GNM 3D 参数化模型
                  </button>
                </div>

                <div className="flex flex-wrap items-center gap-1 rounded-lg bg-black/35 p-1">
                  {SCENE_BACKDROPS.map((bg) => (
                    <button
                      key={bg.id}
                      type="button"
                      onClick={() => {
                        onChangeAvatarMode('gnm3d');
                        onChangeBackdrop(bg.id);
                      }}
                      className={`rounded-md px-2.5 py-1 text-xs transition-colors whitespace-nowrap shrink-0 ${
                        avatarMode === 'gnm3d' && backdropId === bg.id
                          ? 'bg-white/[0.16] text-white'
                          : 'text-[#94a3b8] hover:text-white'
                      }`}
                    >
                      {bg.label}
                    </button>
                  ))}
                </div>
              </div>
            </div>
          )}

          {/* TAB 3: GNM Parametric Rig & OpenXR Blendshapes */}
          {activeTab === 'gnm' && (
            <div className="space-y-3">
              {/* Top utility row: render mode + camera presets + sub-tabs */}
              <div className="flex flex-wrap items-center justify-between gap-2 border-b border-white/10 pb-2.5">
                <div className="flex items-center gap-1 rounded-lg bg-black/35 p-1">
                  {([
                    { id: 'phonetics', label: '音素口型' },
                    { id: 'expression', label: 'OpenXR 表情' },
                    { id: 'identity', label: '身份参数 β' },
                  ] as const).map((sub) => (
                    <button
                      key={sub.id}
                      type="button"
                      onClick={() => setGnmSubTab(sub.id)}
                      className={`rounded-md px-2.5 py-1 text-xs font-medium transition-colors whitespace-nowrap shrink-0 ${
                        gnmSubTab === sub.id
                          ? 'bg-white/[0.14] text-white'
                          : 'text-[#94a3b8] hover:text-white'
                      }`}
                    >
                      {sub.label}
                    </button>
                  ))}
                </div>

                <div className="flex flex-wrap items-center gap-2">
                  <div className="flex items-center gap-1 rounded-lg bg-black/35 p-1">
                    {([
                      { id: 'pbr', label: '写实' },
                      { id: 'anatomy', label: '解剖透视' },
                      { id: 'wireframe', label: '网格' },
                    ] as const).map((rm) => (
                      <button
                        key={rm.id}
                        type="button"
                        onClick={() => onChangeRenderMode(rm.id)}
                        className={`rounded-md px-2.5 py-1 text-xs transition-colors whitespace-nowrap shrink-0 ${
                          renderMode === rm.id
                            ? 'bg-white/[0.16] text-white'
                            : 'text-[#94a3b8] hover:text-white'
                        }`}
                      >
                        {rm.label}
                      </button>
                    ))}
                  </div>

                  <div className="flex items-center gap-1 rounded-lg bg-black/35 p-1">
                    {([
                      { id: 'portrait', label: '人像' },
                      { id: 'mouth', label: '口型' },
                      { id: 'profile', label: '侧颜' },
                      { id: 'overview', label: '全景' },
                    ] as const).map((cp) => (
                      <button
                        key={cp.id}
                        type="button"
                        onClick={() => onChangeCameraPreset(cp.id)}
                        className={`rounded-md px-2 py-1 text-xs transition-colors whitespace-nowrap shrink-0 ${
                          cameraPreset === cp.id
                            ? 'bg-white/[0.16] text-white'
                            : 'text-[#94a3b8] hover:text-white'
                        }`}
                      >
                        {cp.label}
                      </button>
                    ))}
                  </div>
                </div>
              </div>

              {gnmSubTab === 'phonetics' && (
                <div className="space-y-3">
                  <div className="flex flex-wrap items-center gap-2">
                    {QUICK_EMOTIONS.map((em) => (
                      <button
                        key={em}
                        type="button"
                        onClick={() => {
                          onResetManualWeights();
                          onChangeEmotion(em);
                        }}
                        className={`rounded-lg border px-2.5 py-1 text-xs transition-colors whitespace-nowrap shrink-0 ${
                          emotion === em && !manualOverrideActive
                            ? 'border-[#60a5fa]/70 bg-[#60a5fa]/15 text-[#bfdbfe]'
                            : 'border-white/10 bg-white/[0.03] text-[#cbd5e1] hover:bg-white/[0.08]'
                        }`}
                      >
                        {EMOTION_LABELS_ZH[em]}
                      </button>
                    ))}
                    {manualOverrideActive && (
                      <button
                        type="button"
                        onClick={onResetManualWeights}
                        className="ml-auto inline-flex items-center gap-1 text-xs text-[#93c5fd] hover:text-white"
                      >
                        <RotateCcw className="h-3.5 w-3.5" />
                        <span>恢复自动驱动</span>
                      </button>
                    )}
                  </div>

                  <div className="grid grid-cols-1 gap-2 sm:grid-cols-5">
                    {ARTICULATION_CUES.map((cue) => (
                      <button
                        key={cue.label}
                        type="button"
                        onClick={() => onApplyArticulationCue(cue)}
                        className="flex flex-col items-start rounded-xl border border-white/10 bg-white/[0.03] p-2.5 text-left transition-colors hover:border-[#60a5fa]/50 hover:bg-white/[0.07]"
                      >
                        <span className="font-mono text-xs font-medium text-[#edf0f5]">
                          {cue.label}
                        </span>
                        <span className="mt-0.5 text-[11px] text-[#93c5fd]">{cue.sound}</span>
                        <span className="mt-1 line-clamp-2 text-[11px] leading-snug text-[#94a3b8]">
                          {cue.tip}
                        </span>
                      </button>
                    ))}
                  </div>
                </div>
              )}

              {gnmSubTab === 'expression' && (
                <div className="space-y-2.5">
                  <div className="flex items-center justify-between text-xs text-[#94a3b8]">
                    <span>手动调节 Khronos OpenXR 通道（含下颌、双唇、眉眼及舌位 5 通道）</span>
                    <button
                      type="button"
                      onClick={onResetManualWeights}
                      className="inline-flex items-center gap-1 text-[#93c5fd] hover:text-white"
                    >
                      <RotateCcw className="h-3.5 w-3.5" />
                      <span>重置为自动</span>
                    </button>
                  </div>
                  <div className="studio-scroll grid max-h-40 grid-cols-2 gap-x-5 gap-y-2.5 overflow-y-auto pr-1 sm:grid-cols-4">
                    {(Object.entries(OPENXR_CHANNEL_LABELS) as Array<
                      [keyof OpenXRWeights, { zh: string; group: string }]
                    >).map(([key, info]) => {
                      const val = manualOverrideActive
                        ? (manualWeights[key] ?? liveSampleWeights[key] ?? 0)
                        : (liveSampleWeights[key] ?? 0);
                      return (
                        <label key={key} className="flex flex-col gap-1">
                          <div className="flex items-center justify-between text-[11px]">
                            <span className="truncate text-[#cbd5e1]">{info.zh.split(' ')[0]}</span>
                            <span className="font-mono tabular-nums text-[#94a3b8]">
                              {val.toFixed(2)}
                            </span>
                          </div>
                          <input
                            type="range"
                            min={0}
                            max={1}
                            step={0.02}
                            value={val}
                            onChange={(e) => onChangeManualWeight(key, Number(e.target.value))}
                            className="studio-range"
                          />
                        </label>
                      );
                    })}
                  </div>
                </div>
              )}

              {gnmSubTab === 'identity' && (
                <div className="space-y-2.5">
                  <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-[#94a3b8]">
                    <span>调整 GNM 解耦身份向量 (β) 或上传照片自动拟合</span>
                    <div className="flex items-center gap-3">
                      <button
                        type="button"
                        disabled={isPhotoFitting}
                        onClick={() => photoInputRef.current?.click()}
                        className="inline-flex items-center gap-1 text-[#93c5fd] hover:text-white disabled:opacity-50"
                      >
                        {isPhotoFitting ? (
                          <Loader2 className="h-3.5 w-3.5 animate-spin" />
                        ) : (
                          <ImagePlus className="h-3.5 w-3.5" />
                        )}
                        <span>{isPhotoFitting ? '解析中...' : '上传照片拟合'}</span>
                      </button>
                      <button
                        type="button"
                        onClick={onRandomizeIdentity}
                        className="inline-flex items-center gap-1 text-[#cbd5e1] hover:text-white"
                      >
                        <Shuffle className="h-3.5 w-3.5" />
                        <span>随机采样</span>
                      </button>
                      <button
                        type="button"
                        onClick={() => fileInputRef.current?.click()}
                        className="inline-flex items-center gap-1 text-[#cbd5e1] hover:text-white"
                      >
                        <Upload className="h-3.5 w-3.5" />
                        <span>导入 .glb</span>
                      </button>
                      <input
                        ref={fileInputRef}
                        type="file"
                        accept=".glb,.gltf"
                        className="hidden"
                        onChange={(e) => {
                          const file = e.target.files?.[0];
                          if (file) onUploadGlb(file);
                          e.target.value = '';
                        }}
                      />
                    </div>
                  </div>
                  {customGlbInfo && (
                    <div className="flex items-center justify-between rounded-lg border border-[#60a5fa]/30 bg-[#60a5fa]/10 px-3 py-1.5 text-xs text-[#bfdbfe]">
                      <span>
                        已加载自定义模型：{customGlbInfo.name} · {customGlbInfo.meshCount} 网格 ·{' '}
                        {customGlbInfo.morphCount} 变形目标
                      </span>
                      <button
                        type="button"
                        onClick={onClearGlb}
                        className="text-white/80 hover:text-white"
                      >
                        还原内置模型
                      </button>
                    </div>
                  )}
                  <div className="studio-scroll grid max-h-36 grid-cols-2 gap-x-5 gap-y-2.5 overflow-y-auto pr-1 sm:grid-cols-5">
                    {IDENTITY_SLIDERS.map((s) => (
                      <label key={s.key} className="flex flex-col gap-1">
                        <div className="flex items-center justify-between text-[11px]">
                          <span className="text-[#cbd5e1]">{s.label}</span>
                          <span className="font-mono tabular-nums text-[#94a3b8]">
                            {identity[s.key].toFixed(2)}
                          </span>
                        </div>
                        <input
                          type="range"
                          min={s.min}
                          max={s.max}
                          step={0.02}
                          value={identity[s.key]}
                          onChange={(e) =>
                            onChangeIdentity({
                              ...identity,
                              [s.key]: Number(e.target.value),
                            })
                          }
                          className="studio-range"
                        />
                      </label>
                    ))}
                  </div>
                </div>
              )}
            </div>
          )}

          {/* TAB 4: Honest Google GNM Architecture & Export */}
          {activeTab === 'architecture' && (
            <div className="space-y-3 text-sm">
              <div className="grid grid-cols-1 gap-4 sm:grid-cols-3">
                <div className="space-y-1">
                  <p className="font-medium text-[#edf0f5]">Google GNM 参数化管线</p>
                  <p className="text-xs leading-relaxed text-[#94a3b8]">
                    本应用按 <span className="font-mono text-[#cbd5e1]">google/gnm</span> 数学公式
                    <span className="font-mono text-[#cbd5e1]"> V(β, φ, θ) = LBS(T + B_id·β + B_exp·φ)</span>{' '}
                    构建，内置浏览器原生 3D 颅面皮肤、眼球角膜、上下齿弓与可动舌体。
                  </p>
                </div>
                <div className="space-y-1">
                  <p className="font-medium text-[#edf0f5]">语音驱动 OpenXR 表情</p>
                  <p className="text-xs leading-relaxed text-[#94a3b8]">
                    实时语音对话由 Gemini Live API 提供低延迟双向音频，客户端通过 Web Audio 频谱共振峰提取，
                    实时驱动下颌、双唇、眉毛及舌位通道与情感表情融合。
                  </p>
                </div>
                <div className="space-y-1">
                  <p className="font-medium text-[#edf0f5]">与真实 GNM 权重互通</p>
                  <p className="text-xs leading-relaxed text-[#94a3b8]">
                    如需加载官方 Python/JAX 版 GNM 生成的网格，可在“表情参数 → 身份参数”中导入带同名
                    OpenXR 变形目标的 <span className="font-mono text-[#cbd5e1]">.glb</span> 文件直接驱动。
                  </p>
                </div>
              </div>

              <div className="flex flex-wrap items-center justify-between gap-2 border-t border-white/10 pt-2.5 text-xs">
                <a
                  href="https://github.com/google/gnm"
                  target="_blank"
                  rel="noopener noreferrer"
                  className="inline-flex items-center gap-1.5 text-[#93c5fd] hover:text-white"
                >
                  <span>访问 Google GNM 开源仓库 (Apache 2.0)</span>
                  <ExternalLink className="h-3.5 w-3.5" />
                </a>
                <button
                  type="button"
                  onClick={handleCopyJson}
                  className="inline-flex items-center gap-1.5 rounded-lg border border-white/10 bg-white/[0.05] px-3 py-1.5 text-[#edf0f5] transition-colors hover:bg-white/[0.12]"
                >
                  {copiedJson ? (
                    <>
                      <Check className="h-3.5 w-3.5 text-[#60a5fa]" />
                      <span>已复制当前帧 JSON</span>
                    </>
                  ) : (
                    <>
                      <Copy className="h-3.5 w-3.5" />
                      <span>导出当前 OpenXR 帧 JSON</span>
                    </>
                  )}
                </button>
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
};
