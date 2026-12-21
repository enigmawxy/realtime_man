export type LanguageMode = 'en' | 'zh' | 'bilingual';

export type EmotionState =
  | 'neutral'
  | 'warm_smile'
  | 'encouraging'
  | 'curious'
  | 'thoughtful'
  | 'delighted'
  | 'listening'
  | 'articulating';

export type RenderMode = 'pbr' | 'anatomy' | 'wireframe';

export type CameraPreset = 'portrait' | 'mouth' | 'profile' | 'overview';

export type ActiveTab = 'dialogue' | 'courses' | 'gnm' | 'architecture';

export type AvatarMode = 'portrait' | 'gnm3d';

export interface PortraitLandmarks {
  leftEye: { x: number; y: number }; // normalized [0, 1] inside source image
  rightEye: { x: number; y: number };
  eyeW: number;
  eyeH: number;
  mouthCenter: { x: number; y: number };
  mouthW: number;
  chinBottomY: number;
}

/**
 * 每个数字人独立的牙齿外观配置。浏览器端据此用 Canvas 实时生成牙齿 atlas，
 * 由 WebGL shader 采样。服务端按 tutor id 存 data/teeth-configs.json。
 */
export interface TeethConfig {
  brightness: number;   // 亮度倍率 0.5 - 1.3
  warmth: number;       // 暖度 0 - 1，拉大 R 与 B 差距，越接近肤色
  height: number;       // 牙冠高度 0.5 - 1.5（相对默认）
  gap: number;          // 牙缝 0 - 1（越大牙缝越宽）
  verticalGap: number;  // 上下牙空隙 0 - 1
  count: number;        // 每排牙齿数量 8 - 16
}

export const DEFAULT_TEETH_CONFIG: TeethConfig = {
  brightness: 0.83,
  warmth: 0.55,
  height: 1.0,
  gap: 0.25,
  verticalGap: 0.5,
  count: 12,
};

export type SceneBackdropId = 'studio' | 'study' | 'cafe' | 'office';

export interface SceneBackdropPreset {
  id: SceneBackdropId;
  label: string;
  imageUrl: string;
  fallbackGradient: string;
  blurPx: number;
  overlayOpacity: number;
  scrimTopColor: string;
  lighting: {
    hemiSky: number;
    hemiGround: number;
    hemiIntensity: number;
    keyColor: number;
    keyIntensity: number;
    keyPos: [number, number, number];
    fillColor: number;
    fillIntensity: number;
    fillPos: [number, number, number];
    rimColor: number;
    rimIntensity: number;
    rimPos: [number, number, number];
    bounceColor: number;
    bounceIntensity: number;
    exposure: number;
  };
}

/**
 * Subset of the 68 Khronos OpenXR XR_ANDROID_face_tracking blendshapes
 * mapped by Google GNM's OpenXR Expression Mapper (63 facial + 5 tongue channels).
 */
export interface OpenXRWeights {
  // Jaw & mouth opening
  jawOpen: number;
  jawForward: number;
  jawLeft: number;
  jawRight: number;
  // Lips & lower face
  mouthClose: number;
  lipsFunnel: number;
  lipsPucker: number;
  mouthSmileLeft: number;
  mouthSmileRight: number;
  mouthFrownLeft: number;
  mouthFrownRight: number;
  mouthPressLeft: number;
  mouthPressRight: number;
  mouthStretchLeft: number;
  mouthStretchRight: number;
  mouthUpperUpLeft: number;
  mouthUpperUpRight: number;
  mouthLowerDownLeft: number;
  mouthLowerDownRight: number;
  mouthDimpleLeft: number;
  mouthDimpleRight: number;
  mouthLeft: number;
  mouthRight: number;
  mouthRollUpper: number;
  mouthRollLower: number;
  mouthShrugUpper: number;
  mouthShrugLower: number;
  // Cheeks & nose
  cheekPuffLeft: number;
  cheekPuffRight: number;
  cheekSquintLeft: number;
  cheekSquintRight: number;
  noseSneerLeft: number;
  noseSneerRight: number;
  // Brows
  browInnerUp: number;
  browDownLeft: number;
  browDownRight: number;
  browOuterUpLeft: number;
  browOuterUpRight: number;
  // Eyes & lids
  eyeBlinkLeft: number;
  eyeBlinkRight: number;
  eyeWideLeft: number;
  eyeWideRight: number;
  eyeSquintLeft: number;
  eyeSquintRight: number;
  // 5 Tongue channels (OpenXR / GNM internal anatomy)
  tongueOut: number;
  tongueUp: number;
  tongueDown: number;
  tongueLeft: number;
  tongueRight: number;
}

/**
 * GNM Identity vector (β) — semantic sliders representing low-rank PCA directions
 * controlling craniofacial proportions, skin undertone, jaw, nose, and cheek structure.
 */
export interface GnmIdentityParams {
  faceWidth: number; // -1 to 1
  jawWidth: number; // -1 to 1
  cheekboneProminence: number; // -1 to 1
  noseBridgeHeight: number; // -1 to 1
  noseWidth: number; // -1 to 1
  lipFullness: number; // -1 to 1
  browArch: number; // -1 to 1
  eyeSpacing: number; // -1 to 1
  chinLength: number; // -1 to 1
  headScale: number; // -0.5 to 0.5
}

/**
 * GNM Head pose & bilateral eye gaze vector (θ).
 */
export interface GnmPoseParams {
  headYaw: number; // radians
  headPitch: number;
  headRoll: number;
  gazeYaw: number;
  gazePitch: number;
}

export interface TutorProfile {
  id: string;
  name: string;
  role: string;
  languageLabel: string;
  defaultLanguageMode: LanguageMode;
  voiceName: string;
  ttsLanguage: string;
  accentColor: string;
  skinToneHex: string;
  skinSubsurfaceHex: string;
  hairColorHex: string;
  irisColorHex: string;
  outfitColorHex: string;
  hairStyle: 'bob' | 'short_sculpted' | 'chignon';
  identity: GnmIdentityParams;
  greeting: Record<LanguageMode, string>;
  systemPersona: string;
  previewImageUrl?: string;
  portraitUrl?: string;
  landmarks?: PortraitLandmarks;
  teethConfig?: TeethConfig;
  isCustomPhoto?: boolean;
}

export interface ScenarioPreset {
  id: string;
  title: string;
  subtitle: string;
  languageMode: LanguageMode;
  difficulty: string;
  goal: string;
  starterPrompts: string[];
  systemContext: string;
}

export interface VocabHighlight {
  term: string;
  reading: string;
  meaning: string;
}

export interface DialogueMessage {
  id: string;
  role: 'user' | 'tutor';
  text: string;
  translation?: string;
  phoneticTip?: string;
  feedback?: string;
  emotion?: EmotionState;
  vocabHighlights?: VocabHighlight[];
  timestamp: number;
}

export interface ArticulationCue {
  label: string;
  sound: string;
  tip: string;
  weights: Partial<OpenXRWeights>;
}

export interface TutorChatResponse {
  reply: string;
  translation: string;
  phoneticTip: string;
  emotion: EmotionState;
  feedback: string;
  vocabHighlights: VocabHighlight[];
  suggestedReplies: string[];
}

export type LiveConnectionStatus =
  | 'idle'
  | 'connecting'
  | 'connected'
  | 'error';
