import React, { useEffect, useRef, useState } from 'react';
import type {
  EmotionState,
  OpenXRWeights,
  PortraitLandmarks,
  TeethConfig,
  TutorProfile,
} from '../types';
import { DEFAULT_TEETH_CONFIG } from '../types';
import { generateTeethCanvas } from '../face/teethTexture';
import {
  EMOTION_PRESETS,
  OPENXR_CHANNEL_KEYS,
  createNeutralWeights,
} from '../gnm/openxrBlendshapes';
import type { VoiceAudioEngine } from '../audio/voiceEngine';

interface RealisticPortraitStageProps {
  tutor: TutorProfile;
  emotion: EmotionState;
  headNodTrigger: number;
  audioEngineRef: React.MutableRefObject<VoiceAudioEngine | null>;
  fallbackSpeaking?: boolean;
  showLandmarkGuides?: boolean;
  teethConfig?: TeethConfig;
  onLiveWeightsSample?: (weights: OpenXRWeights) => void;
}

const DEFAULT_LANDMARKS: PortraitLandmarks = {
  leftEye: { x: 0.442, y: 0.313 },
  rightEye: { x: 0.573, y: 0.31 },
  eyeW: 0.056,
  eyeH: 0.017,
  mouthCenter: { x: 0.509, y: 0.417 },
  mouthW: 0.128,
  chinBottomY: 0.491,
};

/**
 * 可视化定位点覆盖层：十字=嘴中心，横线=嘴宽，竖线=下巴 Y，圆点=双眼。
 * 容器宽高比与图片一致（object-cover 无裁切），归一化坐标可直接映射为百分比。
 */
const LandmarkGuides: React.FC<{ landmarks: PortraitLandmarks }> = ({ landmarks }) => {
  const pct = (v: number) => `${(v * 100).toFixed(2)}%`;
  const mark = 'pointer-events-none absolute';
  return (
    <div className="pointer-events-none absolute inset-0 z-[3]">
      {/* 嘴宽横线 + 两端端点 */}
      <div
        className={mark}
        style={{
          left: pct(landmarks.mouthCenter.x - landmarks.mouthW / 2),
          top: pct(landmarks.mouthCenter.y),
          width: pct(landmarks.mouthW),
          height: '2px',
          backgroundColor: 'rgba(96, 165, 250, 0.9)',
        }}
      />
      {[landmarks.mouthCenter.x - landmarks.mouthW / 2, landmarks.mouthCenter.x + landmarks.mouthW / 2].map(
        (x, i) => (
          <div
            key={`mw-${i}`}
            className={`${mark} rounded-full`}
            style={{
              left: pct(x),
              top: pct(landmarks.mouthCenter.y),
              width: '8px',
              height: '8px',
              transform: 'translate(-50%, -50%)',
              border: '1px solid rgba(255,255,255,0.9)',
              backgroundColor: 'rgba(96, 165, 250, 0.9)',
            }}
          />
        )
      )}
      {/* 嘴中心十字 */}
      <div
        className={mark}
        style={{
          left: pct(landmarks.mouthCenter.x),
          top: pct(landmarks.mouthCenter.y),
          width: '18px',
          height: '18px',
          transform: 'translate(-50%, -50%)',
          border: '2px solid rgba(248, 113, 113, 0.95)',
          borderRadius: '50%',
        }}
      />
      {/* 下巴 Y 参考线 */}
      <div
        className={mark}
        style={{
          left: 0,
          top: pct(landmarks.chinBottomY),
          width: '100%',
          height: '1px',
          backgroundImage:
            'repeating-linear-gradient(to right, rgba(167,139,250,0.7) 0 6px, transparent 6px 12px)',
        }}
      />
      {/* 双眼定位点 */}
      {[landmarks.leftEye, landmarks.rightEye].map((eye, i) => (
        <div
          key={`eye-${i}`}
          className={mark}
          style={{
            left: pct(eye.x),
            top: pct(eye.y),
            width: '10px',
            height: '10px',
            transform: 'translate(-50%, -50%)',
            border: '2px solid rgba(134, 239, 172, 0.9)',
            borderRadius: '50%',
          }}
        />
      ))}
    </div>
  );
};

const VERT_SHADER_SRC = `
attribute vec2 a_pos;
varying vec2 v_uv;
void main() {
  // Map clip-space (-1..1) so v_uv=(0,0) is top-left, matching normalized image landmarks
  v_uv = vec2(a_pos.x * 0.5 + 0.5, 0.5 - a_pos.y * 0.5);
  gl_Position = vec4(a_pos, 0.0, 1.0);
}
`;

/**
 * Full-face anatomical inverse-UV warp shader:
 * - Moves the ENTIRE lower lip (center, left & right sides, and outer corners),
 *   jaw, and subtle upper lip smoothly as one continuous curve (zero clipped slot).
 * - Animates mouth corner widening/rounding from speech formant spread.
 * - Renders soft, photo-matched oral cavity, upper teeth arch, and tongue hint
 *   precisely between the displaced upper and lower lip curves.
 * - Animates natural blinking by smoothly stretching real upper-eyelid skin pixels.
 */
const FRAG_SHADER_SRC = `
precision highp float;

varying vec2 v_uv;
uniform sampler2D u_img;
uniform sampler2D u_teeth;
uniform float u_teethReady;
uniform vec2 u_canvasSize;
uniform vec2 u_imgSize;

uniform vec2 u_mouth;
uniform float u_mouthW;
uniform float u_chinY;

uniform vec2 u_leftEye;
uniform vec2 u_rightEye;
uniform float u_eyeW;
uniform float u_eyeH;

uniform float u_jaw;
uniform float u_spread;
uniform float u_round;
uniform float u_high;
uniform float u_blink;
uniform float u_smile;

vec2 toImgUv(vec2 canvasUv) {
  float scale = max(u_canvasSize.x / u_imgSize.x, u_canvasSize.y / u_imgSize.y);
  vec2 drawSize = u_imgSize * scale;
  vec2 offset = vec2((u_canvasSize.x - drawSize.x) * 0.5, 0.0);
  vec2 px = canvasUv * u_canvasSize;
  return (px - offset) / drawSize;
}

float hash(vec2 p) {
  return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453123);
}

// WebGL1 / GLSL ES 1.00 requires edge0 < edge1 in smoothstep().
float revStep(float hi, float lo, float x) {
  return 1.0 - smoothstep(lo, hi, x);
}

void main() {
  vec2 uv = toImgUv(v_uv);
  vec2 clampedUv = clamp(uv, vec2(0.001), vec2(0.999));

  // Fast exit when fully resting so silent portrait is 100% untouched photo
  if (u_jaw < 0.004 && u_blink < 0.004 && abs(u_spread - u_round) < 0.008) {
    gl_FragColor = texture2D(u_img, clampedUv);
    return;
  }

  float aspect = u_imgSize.x / max(1.0, u_imgSize.y);
  float halfMw = max(0.025, u_mouthW * 0.5);

  // Isotropic mouth-local coordinates (1.0 unit == half mouth width in pixels)
  float dx = (uv.x - u_mouth.x) / halfMw;
  float dy = (uv.y - u_mouth.y) / (halfMw * aspect);
  float chinDist = max(0.85, (u_chinY - u_mouth.y) / (halfMw * aspect));

  // -------------------------------------------------------------------------
  // 1. Mouth corner horizontal motion (spread widens, rounded vowels narrow)
  // -------------------------------------------------------------------------
  float cornerPull = (u_spread * 0.115 - u_round * 0.105) + u_smile * 0.025;
  float pullMaskX = smoothstep(0.02, 0.88, abs(dx)) * revStep(2.15, 1.05, abs(dx));
  float pullMaskY = revStep(1.45, 0.0, abs(dy));
  float srcDx = dx - sign(dx) * cornerPull * pullMaskX * pullMaskY;

  // -------------------------------------------------------------------------
  // 2. Full-width anatomical lip opening (both sides & corners move together)
  // -------------------------------------------------------------------------
  float adx = abs(srcDx);
  // Wide arch stays generously open across the entire lower lip (-0.85..+0.85)
  float lipSpan = clamp(1.0 - adx / 1.1, 0.0, 1.0);
  float wideArch = lipSpan > 0.0005 ? pow(lipSpan, 0.56) : 0.0;
  float smoothArch = revStep(1.18, 0.0, adx);
  float arch = mix(smoothArch, wideArch, 0.74);

  // Continuous outer cheek/jaw envelope so sides of lower lip never freeze or tear
  float cheekEnvX = revStep(2.1, 0.45, adx);

  // Dynamic lip-parting amplitudes (in isotropic half-mouth-width units)
  float openAmp = u_jaw * (0.40 - u_round * 0.05);
  float halfGap = openAmp * arch;

  // Gentle downward pull on mouth corners & outer lower lip when jaw opens
  float cornerDrop = u_jaw * 0.10 * revStep(2.0, 0.55, adx);
  float upperLift = halfGap * 0.34;
  float lowerDrop = halfGap * 1.48 + cornerDrop * 0.35 * arch;

  float yUp = -upperLift;
  float yLow = lowerDrop;

  vec2 sampleUv = vec2(u_mouth.x + srcDx * halfMw, uv.y);
  bool insideGap = false;
  float gapT = 0.0;
  float gapMask = 0.0;

  // Only deform within the anatomical lower-face region (seamless 0 at edges)
  if (abs(dx) < 2.25 && dy > -1.35 && dy < chinDist + 1.35 && (u_jaw > 0.004 || abs(cornerPull) > 0.004)) {
    if (dy <= yUp) {
      // Upper lip & philtrum smoothly lift slightly, exact 0-seam lock at yUp
      float upperEdge = min(-0.001, yUp);
      float envUp = smoothstep(-1.12, upperEdge, dy);
      float shift = upperLift * envUp;
      float srcDy = dy + shift;
      sampleUv.y = u_mouth.y + srcDy * (halfMw * aspect);
    } else if (dy >= yLow) {
      // ENTIRE lower lip (center + left/right sides) & chin drop smoothly together,
      // tapering seamlessly to 0 on the neck below the chin (exact 0-seam lock at yLow)
      float distPast = max(0.0, dy - yLow);
      float neckLen = max(0.95, chinDist + 1.05);
      float envLow = revStep(neckLen, 0.0, distPast);
      envLow = envLow * envLow * (3.0 - 2.0 * envLow);
      float shift = lowerDrop * envLow;
      float srcDy = dy - shift;
      sampleUv.y = u_mouth.y + srcDy * (halfMw * aspect);
    } else if (yLow - yUp > 0.008) {
      insideGap = true;
      gapT = (dy - yUp) / max(0.001, yLow - yUp);
      gapMask = revStep(1.06, 0.72, adx);
      sampleUv.y = u_mouth.y;
    } else {
      // At the outer corner pinch, follow the gentle downward corner drift
      sampleUv.y = u_mouth.y - cornerDrop * 0.35 * (halfMw * aspect);
    }
  }

  vec3 col = texture2D(u_img, clamp(sampleUv, vec2(0.001), vec2(0.999))).rgb;

  // Render smooth, natural interior mouth cavity strictly between displaced upper & lower lips
  if (insideGap && gapMask > 0.01) {
    float gapH = yLow - yUp;
    // Reference real lip edge colors to harmonize skin/lighting across every tutor photo
    vec3 upperRef = texture2D(u_img, clamp(vec2(u_mouth.x + srcDx * halfMw, u_mouth.y - 0.04 * halfMw * aspect), 0.001, 0.999)).rgb;
    vec3 lowerRef = texture2D(u_img, clamp(vec2(u_mouth.x + srcDx * halfMw, u_mouth.y + 0.06 * halfMw * aspect), 0.001, 0.999)).rgb;
    vec3 lipEdge = mix(upperRef, lowerRef, smoothstep(0.18, 0.82, gapT));

    // Deep warm interior oral shadow darker at corners & roof of mouth
    float cornerShade = revStep(1.08, 0.25, adx);
    vec3 cavityDark = vec3(0.08, 0.025, 0.028);
    vec3 cavityMid = vec3(0.24, 0.075, 0.072);
    vec3 innerCol = mix(cavityDark, cavityMid, smoothstep(0.08, 0.78, gapT) * cornerShade);

    // Subtle soft rosy tongue contour resting behind lower teeth on deep vowels
    float tongueH = smoothstep(0.46, 0.88, gapT) * revStep(0.86, 0.12, adx);
    float tongueShow = clamp((u_jaw - 0.22) * 1.45, 0.0, 1.0) * tongueH;
    vec3 tongueCol = vec3(0.62, 0.27, 0.26) * (0.72 + 0.28 * revStep(0.95, 0.55, gapT));
    innerCol = mix(innerCol, tongueCol, tongueShow * 0.75);

    // Photographic teeth sampled from the atlas: upper arch (top half) + lower arch (bottom half).
    // Atlas alpha already carries crown shape, interproximal gaps and soft feathering.
    float teethSide = revStep(0.90, 0.52, adx);
    float teethEnergy = clamp(u_jaw * 1.55 + u_high * 0.35 - 0.06, 0.0, 1.0);
    float photoLum = dot(upperRef, vec3(0.299, 0.587, 0.114));
    float tint = clamp(0.82 + photoLum * 0.30, 0.84, 1.12);
    vec3 teethCol;
    float teethMask;

    if (u_teethReady > 0.5) {
      // The atlas encodes the full arch in one image: upper row at V~0.15-0.35,
      // an open gap at V~0.35-0.65, lower row at V~0.65-0.85. Sampling with
      // gapT directly preserves the real space between the two rows.
      float tu = clamp(srcDx * 0.5 + 0.5, 0.002, 0.998);
      float tv = clamp(gapT, 0.002, 0.998);
      vec4 teethTex = texture2D(u_teeth, vec2(tu, tv));
      teethCol = teethTex.rgb * tint;
      teethMask = teethTex.a * teethSide * teethEnergy;
    } else {
      // Fallback: procedural ivory arches (upper + lower with a real gap) when atlas is unavailable.
      float upperZone = smoothstep(0.08, 0.16, gapT) * revStep(0.42, 0.34, gapT);
      float lowerZone = smoothstep(0.62, 0.70, gapT) * revStep(0.94, 0.86, gapT);
      float teethZone = max(upperZone, lowerZone);
      float teethShow = teethZone * teethSide * clamp(u_jaw * 1.35 + u_high * 0.35 - 0.08, 0.0, 0.92);
      float toothArcShade = 0.84 + 0.16 * (1.0 - min(1.0, abs(srcDx)));
      float lipShadow = smoothstep(0.0, 0.24, gapT);
      teethCol = mix(vec3(0.76, 0.68, 0.62), vec3(0.92, 0.89, 0.84), lipShadow) * toothArcShade;
      teethCol *= clamp(0.82 + photoLum * 0.32, 0.78, 1.12);
      teethMask = teethShow * 0.78;
    }
    innerCol = mix(innerCol, teethCol, clamp(teethMask, 0.0, 0.96));

    // Natural shadow right under upper lip and right inside lower lip crest
    float innerRimShadow = smoothstep(0.0, 0.18, gapT) * revStep(1.0, 0.84, gapT);
    innerCol *= (0.48 + 0.52 * innerRimShadow);

    // Subtle organic grain so oral cavity feels photographic, never plastic
    innerCol += (hash(uv * u_imgSize) - 0.5) * 0.012;

    // Feather seamlessly onto displaced upper and lower lip pixels
    float featherSpan = clamp(0.045 / max(0.03, gapH), 0.04, 0.24);
    float vertFeather = smoothstep(0.0, featherSpan, gapT) * revStep(1.0, 1.0 - featherSpan, gapT);
    float blend = clamp(gapMask * vertFeather, 0.0, 1.0);
    col = mix(lipEdge, innerCol, blend);
  }

  // Soft realistic ambient crease darkening beneath lower lip & outer corners during open jaw
  if (!insideGap && abs(dx) < 1.28 && dy > yLow && dy < yLow + 0.55 && u_jaw > 0.05) {
    float crease = revStep(yLow + 0.42, yLow, dy) * revStep(1.22, 0.45, abs(dx));
    col *= 1.0 - crease * u_jaw * 0.085;
  }

  // -------------------------------------------------------------------------
  // 3. Natural blinking eyelid sweep using real upper-eyelid photo skin
  // -------------------------------------------------------------------------
  if (u_blink > 0.03) {
    float halfEw = max(0.015, u_eyeW * 0.5);
    float halfEh = max(0.008, u_eyeH * 0.5);

    for (int i = 0; i < 2; i++) {
      vec2 ec = i == 0 ? u_leftEye : u_rightEye;
      float ex = (uv.x - ec.x) / halfEw;
      float ey = (uv.y - ec.y) / (halfEh * aspect);
      if (abs(ex) < 1.45 && ey > -1.35 && ey < 1.35) {
        float ellipseX = max(0.0, 1.0 - ex * ex * 0.82);
        float lidSpan = sqrt(ellipseX);
        float topY = -lidSpan * 1.02;
        float botY = lidSpan * 0.92;
        float lidCloseY = mix(topY, botY, u_blink * 1.04);

        if (ey > topY && ey < lidCloseY && lidSpan > 0.02) {
          float t = (ey - topY) / max(0.05, lidCloseY - topY);
          float skinY = ec.y - (halfEh * aspect) * (lidSpan * 1.15 + (1.0 - t) * 0.65);
          vec3 lidSkin = texture2D(u_img, clamp(vec2(uv.x, skinY), vec2(0.001), vec2(0.999))).rgb;
          float shade = 0.88 + 0.14 * sin(t * 3.14159);
          lidSkin *= shade;
          float sideFade = revStep(1.22, 0.78, abs(ex));
          float topFade = smoothstep(topY, topY + 0.22, ey);
          col = mix(col, lidSkin, clamp(sideFade * topFade * smoothstep(0.02, 0.25, u_blink), 0.0, 1.0));
        }

        float lashDist = abs(ey - lidCloseY);
        float lashLine = revStep(0.24, 0.03, lashDist) * revStep(1.06, 0.65, abs(ex)) * u_blink;
        vec3 lashCol = col * 0.24;
        col = mix(col, lashCol, lashLine * 0.78);
      }
    }
  }

  gl_FragColor = vec4(col, 1.0);
}
`;

function compileShader(gl: WebGLRenderingContext, type: number, src: string): WebGLShader | null {
  const sh = gl.createShader(type);
  if (!sh) return null;
  gl.shaderSource(sh, src);
  gl.compileShader(sh);
  if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
    gl.deleteShader(sh);
    return null;
  }
  return sh;
}

interface GlState {
  gl: WebGLRenderingContext;
  program: WebGLProgram;
  texture: WebGLTexture;
  teethTexture: WebGLTexture;
  teethReady: boolean;
  uniforms: {
    img: WebGLUniformLocation | null;
    teeth: WebGLUniformLocation | null;
    teethReady: WebGLUniformLocation | null;
    canvasSize: WebGLUniformLocation | null;
    imgSize: WebGLUniformLocation | null;
    mouth: WebGLUniformLocation | null;
    mouthW: WebGLUniformLocation | null;
    chinY: WebGLUniformLocation | null;
    leftEye: WebGLUniformLocation | null;
    rightEye: WebGLUniformLocation | null;
    eyeW: WebGLUniformLocation | null;
    eyeH: WebGLUniformLocation | null;
    jaw: WebGLUniformLocation | null;
    spread: WebGLUniformLocation | null;
    round: WebGLUniformLocation | null;
    high: WebGLUniformLocation | null;
    blink: WebGLUniformLocation | null;
    smile: WebGLUniformLocation | null;
  };
  imgW: number;
  imgH: number;
  loadedSrc: string;
}

function initWebGL(canvas: HTMLCanvasElement): GlState | null {
  const gl = canvas.getContext('webgl', {
    alpha: false,
    antialias: true,
    premultipliedAlpha: false,
    preserveDrawingBuffer: false,
  });
  if (!gl) return null;

  const vs = compileShader(gl, gl.VERTEX_SHADER, VERT_SHADER_SRC);
  const fs = compileShader(gl, gl.FRAGMENT_SHADER, FRAG_SHADER_SRC);
  if (!vs || !fs) return null;

  const program = gl.createProgram();
  if (!program) return null;
  gl.attachShader(program, vs);
  gl.attachShader(program, fs);
  gl.linkProgram(program);
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
    gl.deleteProgram(program);
    return null;
  }

  gl.useProgram(program);

  const quad = new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]);
  const buf = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, buf);
  gl.bufferData(gl.ARRAY_BUFFER, quad, gl.STATIC_DRAW);

  const aPos = gl.getAttribLocation(program, 'a_pos');
  gl.enableVertexAttribArray(aPos);
  gl.vertexAttribPointer(aPos, 2, gl.FLOAT, false, 0, 0);

  const texture = gl.createTexture();
  if (!texture) return null;
  gl.bindTexture(gl.TEXTURE_2D, texture);
  gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, 0);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);

  // Teeth atlas texture (loaded asynchronously below). Start with a 1x1 placeholder.
  const teethTexture = gl.createTexture();
  if (!teethTexture) return null;
  gl.bindTexture(gl.TEXTURE_2D, teethTexture);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  gl.texImage2D(
    gl.TEXTURE_2D,
    0,
    gl.RGBA,
    1,
    1,
    0,
    gl.RGBA,
    gl.UNSIGNED_BYTE,
    new Uint8Array([0, 0, 0, 0])
  );

  return {
    gl,
    program,
    texture,
    teethTexture,
    teethReady: false,
    uniforms: {
      img: gl.getUniformLocation(program, 'u_img'),
      teeth: gl.getUniformLocation(program, 'u_teeth'),
      teethReady: gl.getUniformLocation(program, 'u_teethReady'),
      canvasSize: gl.getUniformLocation(program, 'u_canvasSize'),
      imgSize: gl.getUniformLocation(program, 'u_imgSize'),
      mouth: gl.getUniformLocation(program, 'u_mouth'),
      mouthW: gl.getUniformLocation(program, 'u_mouthW'),
      chinY: gl.getUniformLocation(program, 'u_chinY'),
      leftEye: gl.getUniformLocation(program, 'u_leftEye'),
      rightEye: gl.getUniformLocation(program, 'u_rightEye'),
      eyeW: gl.getUniformLocation(program, 'u_eyeW'),
      eyeH: gl.getUniformLocation(program, 'u_eyeH'),
      jaw: gl.getUniformLocation(program, 'u_jaw'),
      spread: gl.getUniformLocation(program, 'u_spread'),
      round: gl.getUniformLocation(program, 'u_round'),
      high: gl.getUniformLocation(program, 'u_high'),
      blink: gl.getUniformLocation(program, 'u_blink'),
      smile: gl.getUniformLocation(program, 'u_smile'),
    },
    imgW: 1,
    imgH: 1,
    loadedSrc: '',
  };
}

export const RealisticPortraitStage: React.FC<RealisticPortraitStageProps> = ({
  tutor,
  emotion,
  headNodTrigger,
  audioEngineRef,
  fallbackSpeaking = false,
  showLandmarkGuides = false,
  teethConfig,
  onLiveWeightsSample,
}) => {
  const stageRef = useRef<HTMLDivElement | null>(null);
  const rigTransformRef = useRef<HTMLDivElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const imgRef = useRef<HTMLImageElement | null>(null);
  const glStateRef = useRef<GlState | null>(null);

  const [imgAspect, setImgAspect] = useState(896 / 1200);
  const [imgFailed, setImgFailed] = useState(false);
  const [webglReady, setWebglReady] = useState(false);

  const emotionRef = useRef(emotion);
  const landmarksRef = useRef<PortraitLandmarks>(tutor.landmarks ?? DEFAULT_LANDMARKS);
  const onSampleRef = useRef(onLiveWeightsSample);
  const activeUrlRef = useRef('');
  const nodImpulseRef = useRef(0);

  const activeUrl = tutor.portraitUrl || tutor.previewImageUrl || '';
  emotionRef.current = emotion;
  landmarksRef.current = tutor.landmarks ?? DEFAULT_LANDMARKS;
  onSampleRef.current = onLiveWeightsSample;
  activeUrlRef.current = activeUrl;
  const fallbackSpeakingRef = useRef(fallbackSpeaking);
  fallbackSpeakingRef.current = fallbackSpeaking;

  const uploadPortraitTexture = (img: HTMLImageElement, srcUrl: string) => {
    if (!img.naturalWidth || !img.naturalHeight) return;
    setImgAspect(img.naturalWidth / img.naturalHeight);

    const state = glStateRef.current;
    if (!state) return;
    const { gl, texture } = state;
    try {
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, texture);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, img);
      state.imgW = img.naturalWidth;
      state.imgH = img.naturalHeight;
      state.loadedSrc = srcUrl;
      setWebglReady(true);
    } catch {
      setWebglReady(false);
    }
  };

  useEffect(() => {
    setImgFailed(false);
    const state = glStateRef.current;
    if (state && state.loadedSrc !== activeUrl) {
      state.loadedSrc = '';
      setWebglReady(false);
    }
    const img = imgRef.current;
    if (img && img.complete && img.naturalWidth > 0 && activeUrl) {
      uploadPortraitTexture(img, activeUrl);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [activeUrl]);

  useEffect(() => {
    if (headNodTrigger > 0) {
      nodImpulseRef.current = 1.0;
    }
  }, [headNodTrigger]);

  const handleImageLoad = () => {
    const img = imgRef.current;
    if (!img || !activeUrl) return;
    uploadPortraitTexture(img, activeUrl);
  };

  // Generate the teeth atlas in-browser from this tutor's config and upload into TEXTURE1.
  // Regenerates live whenever any slider changes, so tuning is truly WYSIWYG.
  const uploadTeeth = (cfg: TeethConfig) => {
    const state = glStateRef.current;
    if (!state) return;
    try {
      const canvas = generateTeethCanvas(cfg);
      const { gl, teethTexture } = state;
      gl.activeTexture(gl.TEXTURE1);
      gl.bindTexture(gl.TEXTURE_2D, teethTexture);
      // Same top-down convention as the portrait texture (FLIP_Y = 0).
      gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, 0);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, canvas);
      state.teethReady = true;
    } catch {
      state.teethReady = false;
    } finally {
      glStateRef.current?.gl.activeTexture(glStateRef.current.gl.TEXTURE0);
    }
  };
  const teethConfigRef = useRef<TeethConfig | undefined>(teethConfig);
  teethConfigRef.current = teethConfig;

  useEffect(() => {
    if (!glStateRef.current) return;
    uploadTeeth(teethConfigRef.current ?? DEFAULT_TEETH_CONFIG);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [
    teethConfig?.brightness,
    teethConfig?.warmth,
    teethConfig?.height,
    teethConfig?.gap,
    teethConfig?.verticalGap,
    teethConfig?.count,
  ]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (canvas && !glStateRef.current) {
      glStateRef.current = initWebGL(canvas);
      const img = imgRef.current;
      if (glStateRef.current && img && img.complete && img.naturalWidth > 0 && activeUrlRef.current) {
        uploadPortraitTexture(img, activeUrlRef.current);
      }
      // First generation after WebGL is ready (the config effect may have run before init).
      if (glStateRef.current) {
        uploadTeeth(teethConfigRef.current ?? DEFAULT_TEETH_CONFIG);
      }
    }

    let pointerX = 0;
    let pointerY = 0;
    const onPointerMove = (e: PointerEvent) => {
      const w = window.innerWidth || 1;
      const h = window.innerHeight || 1;
      pointerX = Math.max(-1, Math.min(1, (e.clientX / w) * 2 - 1));
      pointerY = Math.max(-1, Math.min(1, (e.clientY / h) * 2 - 1));
    };
    window.addEventListener('pointermove', onPointerMove, { passive: true });

    let frameId = 0;
    let elapsed = 0;
    let lastNow = performance.now();
    let nextBlinkAt = 2.6;
    let blinkTimer = -1;
    let lastSampleSent = 0;

    let headX = 0;
    let headY = 0;
    let headTilt = 0;
    let jawOpen = 0;
    let spread = 0;
    let roundness = 0;
    let smileAmt = 0;
    let breathY = 0;
    let blink = 0;

    const currentWeights = createNeutralWeights();

    const damp = (cur: number, target: number, lambda: number, dt: number) =>
      cur + (target - cur) * (1 - Math.exp(-lambda * dt));

    const tick = () => {
      const now = performance.now();
      const dt = Math.min(0.05, Math.max(0.001, (now - lastNow) / 1000));
      lastNow = now;
      elapsed += dt;

      // Natural blinking timer (with occasional double blink)
      if (elapsed >= nextBlinkAt && blinkTimer < 0) {
        blinkTimer = 0;
        nextBlinkAt = elapsed + (Math.random() < 0.18 ? 0.42 : 2.8 + Math.random() * 3.2);
      }
      let targetBlink = 0;
      if (blinkTimer >= 0) {
        blinkTimer += dt;
        const dur = 0.16;
        if (blinkTimer < dur) {
          targetBlink = Math.sin((blinkTimer / dur) * Math.PI);
        } else {
          blinkTimer = -1;
        }
      }
      blink = damp(blink, targetBlink, 28, dt);

      // Audio lip-sync features
      const audio = audioEngineRef.current?.sampleLipSyncFeatures() ?? {
        rms: 0,
        lowBand: 0,
        midBand: 0,
        highBand: 0,
        speaking: false,
      };
      const speakingActive = audio.speaking && audio.rms > 0.022;
      const browserFallback = !speakingActive && fallbackSpeakingRef.current;
      const targetJaw = speakingActive
        ? Math.min(1, audio.rms * 1.1 + audio.lowBand * 0.6)
        : browserFallback
          ? 0.42 + Math.sin(elapsed * 11.5) * 0.24 + Math.sin(elapsed * 6.3) * 0.12
          : 0;
      const targetSpread = speakingActive
        ? Math.max(0, Math.min(1, (audio.midBand - audio.lowBand * 0.4) * 1.45))
        : browserFallback
          ? 0.16 + Math.sin(elapsed * 7.4) * 0.12
          : 0;
      const targetRound = speakingActive
        ? Math.max(0, Math.min(1, (audio.lowBand - audio.midBand * 0.55) * 1.35))
        : browserFallback
          ? 0.12 + Math.sin(elapsed * 5.1 + 1) * 0.1
          : 0;

      jawOpen = damp(jawOpen, targetJaw, 24, dt);
      spread = damp(spread, targetSpread, 18, dt);
      roundness = damp(roundness, targetRound, 18, dt);

      const emo = emotionRef.current;
      const preset = EMOTION_PRESETS[emo] ?? EMOTION_PRESETS.neutral;
      const targetSmile = (preset.mouthSmileLeft ?? 0) * 0.45;
      smileAmt = damp(smileAmt, targetSmile, 6, dt);

      // Subtle breathing + conversational head motion + encouraging nod
      if (nodImpulseRef.current > 0.01) {
        nodImpulseRef.current = damp(nodImpulseRef.current, 0, 3.0, dt);
      }
      const nodAngle = Math.sin(elapsed * 9.2) * 2.4 * nodImpulseRef.current;
      const speakBob = speakingActive ? Math.sin(elapsed * 3.2) * 1.15 : 0;
      const emoTilt = emo === 'curious' ? 1.8 : emo === 'encouraging' ? 0.9 : 0;

      const targetX =
        pointerX * 2.4 +
        (speakingActive ? Math.sin(elapsed * 1.3) * 0.9 : Math.sin(elapsed * 0.45) * 0.45);
      const targetY = -pointerY * 1.5 + speakBob + nodAngle;
      const targetTilt = emoTilt + Math.sin(elapsed * 0.6) * 0.35 + pointerX * 0.6;
      const targetBreath = Math.sin(elapsed * 1.35) * 3.5;

      headX = damp(headX, targetX, 3.8, dt);
      headY = damp(headY, targetY, 4.2, dt);
      headTilt = damp(headTilt, targetTilt, 3.6, dt);
      breathY = damp(breathY, targetBreath, 4.0, dt);

      if (rigTransformRef.current) {
        const scale = speakingActive ? 1.032 + jawOpen * 0.006 : 1.028;
        rigTransformRef.current.style.transform = `perspective(1400px) translate3d(${(-pointerX * 8).toFixed(1)}px, ${(breathY - pointerY * 4).toFixed(1)}px, 0) rotateY(${headX.toFixed(2)}deg) rotateX(${headY.toFixed(2)}deg) rotateZ(${headTilt.toFixed(2)}deg) scale(${scale.toFixed(4)})`;
      }

      // Render seamless full-width lip/corner/jaw warp + pixel-warped blink on GPU
      const state = glStateRef.current;
      const cvs = canvasRef.current;
      if (state && cvs && state.loadedSrc === activeUrlRef.current) {
        const dpr = Math.min(window.devicePixelRatio || 1, 2);
        const cw = Math.max(1, Math.round(cvs.clientWidth * dpr));
        const ch = Math.max(1, Math.round(cvs.clientHeight * dpr));
        if (cvs.width !== cw || cvs.height !== ch) {
          cvs.width = cw;
          cvs.height = ch;
        }
        const { gl, uniforms, texture } = state;
        const lm = landmarksRef.current;

        gl.viewport(0, 0, cw, ch);
        gl.useProgram(state.program);
        gl.activeTexture(gl.TEXTURE0);
        gl.bindTexture(gl.TEXTURE_2D, texture);
        gl.uniform1i(uniforms.img, 0);
        gl.activeTexture(gl.TEXTURE1);
        gl.bindTexture(gl.TEXTURE_2D, state.teethTexture);
        gl.uniform1i(uniforms.teeth, 1);
        gl.uniform1f(uniforms.teethReady, state.teethReady ? 1 : 0);

        gl.uniform2f(uniforms.canvasSize, cw, ch);
        gl.uniform2f(uniforms.imgSize, state.imgW, state.imgH);
        gl.uniform2f(uniforms.mouth, lm.mouthCenter.x, lm.mouthCenter.y);
        gl.uniform1f(uniforms.mouthW, lm.mouthW);
        gl.uniform1f(uniforms.chinY, lm.chinBottomY);
        gl.uniform2f(uniforms.leftEye, lm.leftEye.x, lm.leftEye.y);
        gl.uniform2f(uniforms.rightEye, lm.rightEye.x, lm.rightEye.y);
        gl.uniform1f(uniforms.eyeW, lm.eyeW);
        gl.uniform1f(uniforms.eyeH, lm.eyeH);
        gl.uniform1f(uniforms.jaw, jawOpen);
        gl.uniform1f(uniforms.spread, spread);
        gl.uniform1f(uniforms.round, roundness);
        gl.uniform1f(uniforms.high, audio.highBand);
        gl.uniform1f(uniforms.blink, blink);
        gl.uniform1f(uniforms.smile, smileAmt);

        gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
      }

      // Emit OpenXR readout snapshot (10 Hz) so inspector stays live
      if (onSampleRef.current && now - lastSampleSent > 100) {
        lastSampleSent = now;
        for (const k of OPENXR_CHANNEL_KEYS) {
          currentWeights[k] = preset[k] ?? 0;
        }
        currentWeights.jawOpen = Math.max(currentWeights.jawOpen, jawOpen);
        currentWeights.mouthStretchLeft = Math.max(currentWeights.mouthStretchLeft, spread * 0.55);
        currentWeights.mouthStretchRight = Math.max(currentWeights.mouthStretchRight, spread * 0.55);
        currentWeights.lipsPucker = Math.max(currentWeights.lipsPucker, roundness * 0.6);
        currentWeights.eyeBlinkLeft = Math.max(currentWeights.eyeBlinkLeft, blink);
        currentWeights.eyeBlinkRight = Math.max(currentWeights.eyeBlinkRight, blink);
        onSampleRef.current({ ...currentWeights });
      }

      frameId = requestAnimationFrame(tick);
    };

    tick();

    return () => {
      cancelAnimationFrame(frameId);
      window.removeEventListener('pointermove', onPointerMove);
      if (glStateRef.current) {
        const { gl, texture, program } = glStateRef.current;
        gl.deleteTexture(texture);
        gl.deleteProgram(program);
        glStateRef.current = null;
      }
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [audioEngineRef]);

  return (
    <div
      ref={stageRef}
      className="relative flex h-full w-full items-center justify-center overflow-hidden bg-[#101216]"
    >
      {/* Full-bleed softly blurred ambient extension derived from the exact portrait photo */}
      {!imgFailed && activeUrl && (
        <img
          src={activeUrl}
          alt=""
          aria-hidden="true"
          referrerPolicy="no-referrer"
          className="pointer-events-none absolute inset-0 h-full w-full scale-110 object-cover opacity-75"
          style={{ filter: 'blur(26px) brightness(0.72) saturate(1.06)' }}
        />
      )}

      {/* Subtle ambient warmth vignette for crisp legibility */}
      <div
        className="pointer-events-none absolute inset-0"
        style={{
          background:
            'radial-gradient(ellipse at 50% 38%, rgba(255,255,255,0.03) 0%, rgba(10,12,16,0.52) 100%)',
        }}
      />

      {/* Centered razor-sharp photorealistic talking portrait with horizontal feathered blend */}
      <div
        ref={rigTransformRef}
        className="relative z-[1] h-full max-w-full will-change-transform"
        style={{
          aspectRatio: `${imgAspect}`,
          WebkitMaskImage:
            'linear-gradient(to right, transparent 0%, black 11%, black 89%, transparent 100%)',
          maskImage:
            'linear-gradient(to right, transparent 0%, black 11%, black 89%, transparent 100%)',
        }}
      >
        {!imgFailed && activeUrl ? (
          <>
            <img
              ref={imgRef}
              src={activeUrl}
              alt={tutor.name}
              referrerPolicy="no-referrer"
              onLoad={handleImageLoad}
              onError={() => setImgFailed(true)}
              className="h-full w-full select-none object-cover object-top"
              draggable={false}
            />
            <canvas
              ref={canvasRef}
              className={`pointer-events-none absolute inset-0 h-full w-full transition-opacity duration-150 ${
                webglReady ? 'opacity-100' : 'opacity-0'
              }`}
            />
            {showLandmarkGuides && (
              <LandmarkGuides landmarks={tutor.landmarks ?? DEFAULT_LANDMARKS} />
            )}
          </>
        ) : (
          <div className="flex h-full w-full items-center justify-center bg-[#181d26] text-sm text-[#94a3b8]">
            人像加载失败，请重试或上传图片
          </div>
        )}
      </div>

      {/* Measured top & bottom scrims ensuring header & bilingual captions always stay legible */}
      <div
        className="pointer-events-none absolute inset-x-0 top-0 z-[2] h-28"
        style={{ background: 'linear-gradient(to bottom, rgba(10, 12, 16, 0.56), transparent)' }}
      />
      <div
        className="pointer-events-none absolute inset-x-0 bottom-0 z-[2] h-48"
        style={{ background: 'linear-gradient(to top, rgba(9, 11, 15, 0.78), transparent)' }}
      />
    </div>
  );
};
