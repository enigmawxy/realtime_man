import React, { useEffect, useRef, useState } from 'react';
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import type {
  CameraPreset,
  EmotionState,
  GnmIdentityParams,
  GnmPoseParams,
  OpenXRWeights,
  RenderMode,
  SceneBackdropPreset,
  TutorProfile,
} from '../types';
import {
  EMOTION_PRESETS,
  OPENXR_CHANNEL_KEYS,
  createNeutralWeights,
} from '../gnm/openxrBlendshapes';
import { GnmHeadRig } from '../gnm/GnmHeadModel';
import type { VoiceAudioEngine } from '../audio/voiceEngine';

interface GnmViewportProps {
  tutor: TutorProfile;
  identity: GnmIdentityParams;
  emotion: EmotionState;
  renderMode: RenderMode;
  backdrop: SceneBackdropPreset;
  cameraPreset: CameraPreset;
  manualWeights: Partial<OpenXRWeights>;
  manualOverrideActive: boolean;
  manualGaze: { yaw: number; pitch: number };
  headNodTrigger: number;
  audioEngineRef: React.MutableRefObject<VoiceAudioEngine | null>;
  customGlbUrl: string | null;
  onLiveWeightsSample?: (weights: OpenXRWeights) => void;
  onCustomGlbLoaded?: (info: { meshCount: number; morphCount: number }) => void;
  onCustomGlbError?: (message: string) => void;
}

const CAMERA_PRESETS: Record<
  CameraPreset,
  { pos: [number, number, number]; target: [number, number, number] }
> = {
  portrait: { pos: [0, 0.145, 0.62], target: [0, 0.115, 0] },
  mouth: { pos: [0.05, 0.088, 0.34], target: [0, 0.095, 0.06] },
  profile: { pos: [0.48, 0.14, 0.24], target: [0, 0.125, 0] },
  overview: { pos: [-0.36, 0.2, 0.72], target: [0, 0.085, 0] },
};

// Reusable module-scope math objects (zero GC inside animation loop)
const _targetPos = new THREE.Vector3();
const _targetLook = new THREE.Vector3();

function detectSoftwareGl(): boolean {
  try {
    const gl = document.createElement('canvas').getContext('webgl2');
    if (!gl) return true;
    const ext = gl.getExtension('WEBGL_debug_renderer_info');
    const param = ext ? ext.UNMASKED_RENDERER_WEBGL : gl.RENDERER;
    const gpu = String(gl.getParameter(param));
    gl.getExtension('WEBGL_lose_context')?.loseContext();
    return /SwiftShader|llvmpipe|softpipe|Software|Basic Render/i.test(gpu);
  } catch {
    return false;
  }
}

export const GnmViewport: React.FC<GnmViewportProps> = ({
  tutor,
  identity,
  emotion,
  renderMode,
  backdrop,
  cameraPreset,
  manualWeights,
  manualOverrideActive,
  manualGaze,
  headNodTrigger,
  audioEngineRef,
  customGlbUrl,
  onLiveWeightsSample,
  onCustomGlbLoaded,
  onCustomGlbError,
}) => {
  const mountRef = useRef<HTMLDivElement | null>(null);
  const bgLayerRef = useRef<HTMLImageElement | null>(null);
  const [contextLost, setContextLost] = useState(false);
  const [bgFailedUrl, setBgFailedUrl] = useState<string | null>(null);

  // Store dynamic props in refs so React UI updates never rebuild the WebGL scene
  const tutorRef = useRef(tutor);
  const identityRef = useRef(identity);
  const emotionRef = useRef(emotion);
  const renderModeRef = useRef(renderMode);
  const backdropRef = useRef(backdrop);
  const manualWeightsRef = useRef(manualWeights);
  const manualOverrideRef = useRef(manualOverrideActive);
  const manualGazeRef = useRef(manualGaze);
  const onSampleRef = useRef(onLiveWeightsSample);
  const onGlbLoadedRef = useRef(onCustomGlbLoaded);
  const onGlbErrorRef = useRef(onCustomGlbError);

  const rigRef = useRef<GnmHeadRig | null>(null);
  const lightsRef = useRef<{
    renderer: THREE.WebGLRenderer;
    hemi: THREE.HemisphereLight;
    key: THREE.DirectionalLight;
    fill: THREE.DirectionalLight;
    rim: THREE.DirectionalLight;
    bounce: THREE.DirectionalLight;
  } | null>(null);
  const customRootRef = useRef<THREE.Group | null>(null);
  const customMorphMeshesRef = useRef<THREE.Mesh[]>([]);
  const cameraTransitionActiveRef = useRef(false);
  const cameraTargetPresetRef = useRef<CameraPreset>(cameraPreset);
  const nodImpulseRef = useRef(0);
  const lastTutorIdRef = useRef(tutor.id);

  tutorRef.current = tutor;
  identityRef.current = identity;
  emotionRef.current = emotion;
  renderModeRef.current = renderMode;
  backdropRef.current = backdrop;
  manualWeightsRef.current = manualWeights;
  manualOverrideRef.current = manualOverrideActive;
  manualGazeRef.current = manualGaze;
  onSampleRef.current = onLiveWeightsSample;
  onGlbLoadedRef.current = onCustomGlbLoaded;
  onGlbErrorRef.current = onCustomGlbError;

  // Trigger camera glide when preset changes
  useEffect(() => {
    cameraTargetPresetRef.current = cameraPreset;
    cameraTransitionActiveRef.current = true;
  }, [cameraPreset]);

  // Trigger encouraging head nod impulse
  useEffect(() => {
    if (headNodTrigger > 0) {
      nodImpulseRef.current = 1.0;
    }
  }, [headNodTrigger]);

  // Update tutor appearance live without recreating renderer
  useEffect(() => {
    if (rigRef.current && tutor.id !== lastTutorIdRef.current) {
      lastTutorIdRef.current = tutor.id;
      rigRef.current.updateTutorAppearance(tutor);
    }
  }, [tutor]);

  // Update render mode live
  useEffect(() => {
    if (rigRef.current) {
      rigRef.current.setRenderMode(renderMode);
    }
  }, [renderMode]);

  // Synchronize 3D studio lighting direction & color temperature with active photographic backdrop
  useEffect(() => {
    const lights = lightsRef.current;
    if (!lights) return;
    const l = backdrop.lighting;
    lights.hemi.color.setHex(l.hemiSky);
    lights.hemi.groundColor.setHex(l.hemiGround);
    lights.hemi.intensity = l.hemiIntensity;
    lights.key.color.setHex(l.keyColor);
    lights.key.intensity = l.keyIntensity;
    lights.key.position.set(...l.keyPos);
    lights.fill.color.setHex(l.fillColor);
    lights.fill.intensity = l.fillIntensity;
    lights.fill.position.set(...l.fillPos);
    lights.rim.color.setHex(l.rimColor);
    lights.rim.intensity = l.rimIntensity;
    lights.rim.position.set(...l.rimPos);
    lights.bounce.color.setHex(l.bounceColor);
    lights.bounce.intensity = l.bounceIntensity;
    lights.renderer.toneMappingExposure = l.exposure;
  }, [backdrop]);

  // Load optional custom user-exported Google GNM .glb mesh
  useEffect(() => {
    const rig = rigRef.current;
    const customRoot = customRootRef.current;
    if (!rig || !customRoot) return;

    // Clear previous custom mesh
    while (customRoot.children.length > 0) {
      customRoot.remove(customRoot.children[0]);
    }
    customMorphMeshesRef.current = [];

    if (!customGlbUrl) {
      rig.root.visible = true;
      return;
    }

    const loader = new GLTFLoader();
    loader.load(
      customGlbUrl,
      (gltf) => {
        const model = gltf.scene;
        // Center & normalize scale to match GNM studio bust framing (~0.32m head)
        const box = new THREE.Box3().setFromObject(model);
        const size = box.getSize(new THREE.Vector3());
        const center = box.getCenter(new THREE.Vector3());
        const maxDim = Math.max(size.x, size.y, size.z, 0.001);
        const scale = 0.36 / maxDim;
        model.scale.setScalar(scale);
        model.position.set(
          -center.x * scale,
          -center.y * scale + 0.12,
          -center.z * scale
        );

        let morphCount = 0;
        let meshCount = 0;
        const morphMeshes: THREE.Mesh[] = [];
        model.traverse((obj) => {
          if (obj instanceof THREE.Mesh) {
            meshCount++;
            obj.castShadow = true;
            obj.receiveShadow = true;
            if (obj.morphTargetDictionary && obj.morphTargetInfluences) {
              morphMeshes.push(obj);
              morphCount = Math.max(
                morphCount,
                Object.keys(obj.morphTargetDictionary).length
              );
            }
          }
        });

        customMorphMeshesRef.current = morphMeshes;
        customRoot.add(model);
        rig.root.visible = false;
        onGlbLoadedRef.current?.({ meshCount, morphCount });
      },
      undefined,
      () => {
        rig.root.visible = true;
        onGlbErrorRef.current?.('无法解析该 GLB 模型文件，请确认文件格式正确。');
      }
    );
  }, [customGlbUrl]);

  useEffect(() => {
    const container = mountRef.current;
    if (!container) return;

    const isSoftwareGl = detectSoftwareGl();

    const scene = new THREE.Scene();

    const width = container.clientWidth || window.innerWidth;
    const height = container.clientHeight || window.innerHeight;

    const camera = new THREE.PerspectiveCamera(32, width / height, 0.05, 25);
    const initialPreset = CAMERA_PRESETS[cameraTargetPresetRef.current];
    camera.position.set(...initialPreset.pos);

    const renderer = new THREE.WebGLRenderer({
      antialias: !isSoftwareGl,
      alpha: true,
      powerPreference: 'high-performance',
    });
    renderer.setClearColor(0x000000, 0);
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = backdropRef.current.lighting.exposure;
    renderer.setPixelRatio(isSoftwareGl ? 1 : Math.min(window.devicePixelRatio, 2));
    renderer.setSize(width, height);
    renderer.shadowMap.enabled = !isSoftwareGl;
    renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    container.appendChild(renderer.domElement);

    const handleContextLost = (e: Event) => {
      e.preventDefault();
      setContextLost(true);
    };
    const handleContextRestored = () => {
      setContextLost(false);
    };
    renderer.domElement.addEventListener('webglcontextlost', handleContextLost);
    renderer.domElement.addEventListener('webglcontextrestored', handleContextRestored);

    // Mandatory studio environment map for crisp cornea, tooth enamel & hair catchlights
    const pmremGenerator = new THREE.PMREMGenerator(renderer);
    const envTex = pmremGenerator.fromScene(new RoomEnvironment(), 0.04).texture;
    scene.environment = envTex;
    pmremGenerator.dispose();

    // Dynamic lighting rig synced to real photographic backdrop
    const initLight = backdropRef.current.lighting;
    const hemiLight = new THREE.HemisphereLight(
      initLight.hemiSky,
      initLight.hemiGround,
      initLight.hemiIntensity
    );
    scene.add(hemiLight);

    const keyLight = new THREE.DirectionalLight(initLight.keyColor, initLight.keyIntensity);
    keyLight.position.set(...initLight.keyPos);
    keyLight.castShadow = !isSoftwareGl;
    keyLight.shadow.mapSize.set(1024, 1024);
    keyLight.shadow.camera.near = 0.4;
    keyLight.shadow.camera.far = 5;
    keyLight.shadow.camera.left = -0.45;
    keyLight.shadow.camera.right = 0.45;
    keyLight.shadow.camera.top = 0.45;
    keyLight.shadow.camera.bottom = -0.45;
    keyLight.shadow.bias = -0.0005;
    keyLight.shadow.normalBias = 0.015;
    scene.add(keyLight);

    const fillLight = new THREE.DirectionalLight(initLight.fillColor, initLight.fillIntensity);
    fillLight.position.set(...initLight.fillPos);
    scene.add(fillLight);

    const rimLight = new THREE.DirectionalLight(initLight.rimColor, initLight.rimIntensity);
    rimLight.position.set(...initLight.rimPos);
    scene.add(rimLight);

    const bounceLight = new THREE.DirectionalLight(
      initLight.bounceColor,
      initLight.bounceIntensity
    );
    bounceLight.position.set(0.2, -1.0, 0.9);
    scene.add(bounceLight);

    lightsRef.current = {
      renderer,
      hemi: hemiLight,
      key: keyLight,
      fill: fillLight,
      rim: rimLight,
      bounce: bounceLight,
    };

    // Subtle soft ambient occlusion beneath shoulders/bust so it grounds cleanly over backdrop
    const floorCanvas = document.createElement('canvas');
    floorCanvas.width = 256;
    floorCanvas.height = 256;
    const fctx = floorCanvas.getContext('2d')!;
    const fg = fctx.createRadialGradient(128, 128, 10, 128, 128, 120);
    fg.addColorStop(0, 'rgba(0, 0, 0, 0.28)');
    fg.addColorStop(0.55, 'rgba(0, 0, 0, 0.08)');
    fg.addColorStop(1, 'rgba(0, 0, 0, 0)');
    fctx.fillStyle = fg;
    fctx.fillRect(0, 0, 256, 256);
    const floorTex = new THREE.CanvasTexture(floorCanvas);
    const floorGeo = new THREE.PlaneGeometry(1.2, 1.2);
    const floorMat = new THREE.MeshBasicMaterial({
      map: floorTex,
      transparent: true,
      depthWrite: false,
    });
    const floorMesh = new THREE.Mesh(floorGeo, floorMat);
    floorMesh.rotation.x = -Math.PI * 0.5;
    floorMesh.position.y = -0.32;
    scene.add(floorMesh);

    // Instantiate GNM Parametric Head Rig
    const maxAniso = renderer.capabilities.getMaxAnisotropy();
    const rig = new GnmHeadRig(tutorRef.current, maxAniso);
    rig.setRenderMode(renderModeRef.current);
    rigRef.current = rig;
    scene.add(rig.root);

    // Container for optional custom imported GNM .glb
    const customRoot = new THREE.Group();
    customRootRef.current = customRoot;
    scene.add(customRoot);

    // Smooth OrbitControls
    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = !isSoftwareGl;
    controls.dampingFactor = 0.06;
    controls.enablePan = false;
    controls.minDistance = 0.28;
    controls.maxDistance = 1.25;
    controls.minPolarAngle = Math.PI * 0.28;
    controls.maxPolarAngle = Math.PI * 0.68;
    controls.minAzimuthAngle = -Math.PI * 0.55;
    controls.maxAzimuthAngle = Math.PI * 0.55;
    controls.target.set(...initialPreset.target);
    controls.update();

    const onControlStart = () => {
      cameraTransitionActiveRef.current = false;
    };
    controls.addEventListener('start', onControlStart);

    // Pre-warm shaders on GPU
    if (!isSoftwareGl) {
      renderer.compile(scene, camera);
    }

    // Track current damped OpenXR weights & organic micro-life state
    const currentWeights: OpenXRWeights = createNeutralWeights();
    const currentPose: GnmPoseParams = {
      headYaw: 0,
      headPitch: 0,
      headRoll: 0,
      gazeYaw: 0,
      gazePitch: 0,
    };

    let pointerYaw = 0;
    let pointerPitch = 0;
    const handlePointerMove = (e: PointerEvent) => {
      const rect = renderer.domElement.getBoundingClientRect();
      const nx = ((e.clientX - rect.left) / rect.width) * 2 - 1;
      const ny = ((e.clientY - rect.top) / rect.height) * 2 - 1;
      pointerYaw = THREE.MathUtils.clamp(nx * 0.24, -0.24, 0.24);
      pointerPitch = THREE.MathUtils.clamp(ny * 0.14, -0.14, 0.14);
      if (bgLayerRef.current) {
        bgLayerRef.current.style.transform = `translate3d(${(-nx * 10).toFixed(1)}px, ${(-ny * 6).toFixed(1)}px, 0) scale(1.07)`;
      }
    };
    window.addEventListener('pointermove', handlePointerMove, { passive: true });

    const handleResize = () => {
      if (!container) return;
      const w = container.clientWidth || window.innerWidth;
      const h = container.clientHeight || window.innerHeight;
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.setSize(w, h);
    };
    window.addEventListener('resize', handleResize);

    // Blink & saccade timers
    let nextBlinkAt = 2.4;
    let blinkTimer = -1;
    let nextSaccadeAt = 1.8;
    let saccadeYaw = 0;
    let saccadePitch = 0;
    let lastSampleSent = 0;
    let elapsed = 0;
    let lastNow = performance.now();
    let frameId = 0;
    let disposed = false;

    const afterDraw = (cb: () => void) => {
      const gl = renderer.getContext() as WebGL2RenderingContext;
      const sync = gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0);
      gl.flush();
      const poll = () => {
        if (disposed) {
          if (sync) gl.deleteSync(sync);
          return;
        }
        const state = sync && gl.getSyncParameter(sync, gl.SYNC_STATUS);
        if (state === gl.UNSIGNALED) {
          frameId = window.setTimeout(poll, 5);
        } else {
          if (sync) gl.deleteSync(sync);
          frameId = window.setTimeout(cb, 80);
        }
      };
      frameId = window.setTimeout(poll, 5);
    };

    const tick = () => {
      if (disposed) return;
      const now = performance.now();
      const dt = Math.min(0.05, Math.max(0.001, (now - lastNow) / 1000));
      lastNow = now;
      elapsed += dt;

      // 1. Smooth camera preset glide (cancels on user OrbitControls drag)
      if (cameraTransitionActiveRef.current) {
        const preset = CAMERA_PRESETS[cameraTargetPresetRef.current];
        _targetPos.set(...preset.pos);
        _targetLook.set(...preset.target);
        camera.position.x = THREE.MathUtils.damp(camera.position.x, _targetPos.x, 5.5, dt);
        camera.position.y = THREE.MathUtils.damp(camera.position.y, _targetPos.y, 5.5, dt);
        camera.position.z = THREE.MathUtils.damp(camera.position.z, _targetPos.z, 5.5, dt);
        controls.target.x = THREE.MathUtils.damp(controls.target.x, _targetLook.x, 5.5, dt);
        controls.target.y = THREE.MathUtils.damp(controls.target.y, _targetLook.y, 5.5, dt);
        controls.target.z = THREE.MathUtils.damp(controls.target.z, _targetLook.z, 5.5, dt);
        if (
          camera.position.distanceTo(_targetPos) < 0.004 &&
          controls.target.distanceTo(_targetLook) < 0.004
        ) {
          cameraTransitionActiveRef.current = false;
        }
      }
      controls.update();

      // 2. Organic asymmetric blinking
      if (elapsed >= nextBlinkAt && blinkTimer < 0) {
        blinkTimer = 0;
        nextBlinkAt = elapsed + 2.6 + Math.random() * 3.4;
      }
      let autoBlink = 0;
      if (blinkTimer >= 0) {
        blinkTimer += dt;
        const dur = 0.16;
        if (blinkTimer < dur) {
          autoBlink = Math.sin((blinkTimer / dur) * Math.PI);
        } else {
          blinkTimer = -1;
        }
      }

      // 3. Subtle micro-saccades
      if (elapsed >= nextSaccadeAt) {
        nextSaccadeAt = elapsed + 1.4 + Math.random() * 2.8;
        saccadeYaw = (Math.random() - 0.5) * 0.07;
        saccadePitch = (Math.random() - 0.5) * 0.04;
      }

      // 4. Sample live voice FFT formants from AudioEngine
      const audioFeatures = audioEngineRef.current?.sampleLipSyncFeatures() ?? {
        rms: 0,
        lowBand: 0,
        midBand: 0,
        highBand: 0,
        speaking: false,
      };

      // 5. Build target OpenXR weight frame
      const targetWeights = createNeutralWeights();
      const emotionPreset = EMOTION_PRESETS[emotionRef.current] ?? EMOTION_PRESETS.neutral;

      for (const k of OPENXR_CHANNEL_KEYS) {
        targetWeights[k] = emotionPreset[k] ?? 0;
      }

      // Layer automatic natural blink when not overridden manually
      if (!manualOverrideRef.current) {
        targetWeights.eyeBlinkLeft = Math.max(targetWeights.eyeBlinkLeft, autoBlink);
        targetWeights.eyeBlinkRight = Math.max(targetWeights.eyeBlinkRight, autoBlink);
      }

      // Layer real-time voice-driven lip sync (jaw, lips, smile modulation, tongue micro-articulation)
      if (audioFeatures.speaking && audioFeatures.rms > 0.02) {
        const energy = audioFeatures.rms;
        const low = audioFeatures.lowBand;
        const mid = audioFeatures.midBand;
        const high = audioFeatures.highBand;
        const rhythm = Math.sin(elapsed * 13.5) * 0.5 + 0.5;
        const syllable = Math.sin(elapsed * 8.2 + 0.7) * 0.5 + 0.5;

        const jaw = Math.min(0.85, energy * 0.72 + low * 0.42);
        targetWeights.jawOpen = Math.max(targetWeights.jawOpen, jaw);
        targetWeights.mouthLowerDownLeft = Math.max(targetWeights.mouthLowerDownLeft, jaw * 0.52);
        targetWeights.mouthLowerDownRight = Math.max(targetWeights.mouthLowerDownRight, jaw * 0.52);
        targetWeights.mouthUpperUpLeft = Math.max(targetWeights.mouthUpperUpLeft, high * 0.42);
        targetWeights.mouthUpperUpRight = Math.max(targetWeights.mouthUpperUpRight, high * 0.42);

        // Spread vs round lip balance from F2/F1 ratio
        const roundness = Math.max(0, Math.min(1, (low - mid * 0.75) * 1.45));
        const spread = Math.max(0, Math.min(1, (mid - low * 0.55) * 1.25));

        targetWeights.lipsPucker = Math.max(targetWeights.lipsPucker, roundness * 0.65 * (0.5 + syllable * 0.5));
        targetWeights.lipsFunnel = Math.max(targetWeights.lipsFunnel, roundness * 0.5 + energy * 0.2);
        targetWeights.mouthStretchLeft = Math.max(targetWeights.mouthStretchLeft, spread * 0.48);
        targetWeights.mouthStretchRight = Math.max(targetWeights.mouthStretchRight, spread * 0.48);

        // Subtle dynamic tongue curl / elevation on high-frequency consonants & rhythm
        targetWeights.tongueUp = Math.max(targetWeights.tongueUp, high * 0.65 * rhythm);
        targetWeights.tongueOut = Math.max(targetWeights.tongueOut, high > 0.45 ? (high - 0.35) * 0.45 : 0);

        // Expressive speaking brow lifts
        targetWeights.browInnerUp = Math.min(0.65, targetWeights.browInnerUp + energy * 0.16);
      }

      // Apply manual OpenXR slider / articulation cue overrides when active
      if (manualOverrideRef.current) {
        for (const [key, value] of Object.entries(manualWeightsRef.current)) {
          if (typeof value === 'number') {
            targetWeights[key as keyof OpenXRWeights] = value;
          }
        }
      }

      // Smoothly damp every channel (snappier on jaw/lips for tight audio sync)
      for (const k of OPENXR_CHANNEL_KEYS) {
        const speed =
          k === 'jawOpen' || k === 'lipsPucker' || k === 'lipsFunnel' || k === 'eyeBlinkLeft' || k === 'eyeBlinkRight'
            ? 24
            : 10;
        currentWeights[k] = THREE.MathUtils.damp(currentWeights[k], targetWeights[k], speed, dt);
      }

      // Smooth head pose & gaze (θ) + encouraging nod decay
      if (nodImpulseRef.current > 0.01) {
        nodImpulseRef.current = THREE.MathUtils.damp(nodImpulseRef.current, 0, 3.2, dt);
      }
      const nodAngle = Math.sin(elapsed * 9.5) * 0.09 * nodImpulseRef.current;
      const speakHeadBob = audioFeatures.speaking ? Math.sin(elapsed * 3.1) * 0.032 : 0;
      const targetHeadYaw = pointerYaw * 0.32 + (audioFeatures.speaking ? Math.sin(elapsed * 1.1) * 0.035 : Math.sin(elapsed * 0.42) * 0.025);
      const targetHeadPitch =
        pointerPitch * 0.28 +
        speakHeadBob +
        nodAngle +
        (emotionRef.current === 'curious' ? -0.04 : 0) +
        (emotionRef.current === 'thoughtful' ? -0.03 : 0);
      const targetHeadRoll =
        (emotionRef.current === 'curious' ? 0.065 : 0) +
        (emotionRef.current === 'encouraging' ? 0.03 : 0) +
        Math.sin(elapsed * 0.55) * 0.014;

      const gazeTargetYaw = manualOverrideRef.current
        ? manualGazeRef.current.yaw
        : pointerYaw * 0.85 + saccadeYaw;
      const gazeTargetPitch = manualOverrideRef.current
        ? manualGazeRef.current.pitch
        : -pointerPitch * 0.65 + saccadePitch;

      currentPose.headYaw = THREE.MathUtils.damp(currentPose.headYaw, targetHeadYaw, 3.8, dt);
      currentPose.headPitch = THREE.MathUtils.damp(currentPose.headPitch, targetHeadPitch, 4.2, dt);
      currentPose.headRoll = THREE.MathUtils.damp(currentPose.headRoll, targetHeadRoll, 3.5, dt);
      currentPose.gazeYaw = THREE.MathUtils.damp(currentPose.gazeYaw, gazeTargetYaw, 10, dt);
      currentPose.gazePitch = THREE.MathUtils.damp(currentPose.gazePitch, gazeTargetPitch, 10, dt);

      // Update built-in procedural GNM rig
      if (rig.root.visible) {
        rig.applyFrame(identityRef.current, currentWeights, currentPose, elapsed * 1.45);
      }

      // Drive any matching OpenXR / ARKit morph targets on user-imported .glb model
      if (!rig.root.visible && customMorphMeshesRef.current.length > 0) {
        for (const mesh of customMorphMeshesRef.current) {
          const dict = mesh.morphTargetDictionary;
          const infl = mesh.morphTargetInfluences;
          if (!dict || !infl) continue;
          for (const k of OPENXR_CHANNEL_KEYS) {
            const idx = dict[k];
            if (idx !== undefined) {
              infl[idx] = currentWeights[k];
            }
          }
        }
        customRoot.rotation.set(currentPose.headPitch, currentPose.headYaw, currentPose.headRoll);
      }

      // Periodically emit lightweight snapshot for live inspector HUD (10 Hz max)
      if (onSampleRef.current && now - lastSampleSent > 100) {
        lastSampleSent = now;
        onSampleRef.current({ ...currentWeights });
      }

      renderer.render(scene, camera);
      if (isSoftwareGl) {
        afterDraw(tick);
      } else {
        frameId = requestAnimationFrame(tick);
      }
    };

    tick();

    return () => {
      disposed = true;
      cancelAnimationFrame(frameId);
      clearTimeout(frameId);
      window.removeEventListener('pointermove', handlePointerMove);
      window.removeEventListener('resize', handleResize);
      controls.removeEventListener('start', onControlStart);
      controls.dispose();
      renderer.domElement.removeEventListener('webglcontextlost', handleContextLost);
      renderer.domElement.removeEventListener('webglcontextrestored', handleContextRestored);
      rig.dispose();
      floorGeo.dispose();
      floorMat.dispose();
      floorTex.dispose();
      envTex.dispose();
      renderer.dispose();
      if (renderer.domElement.parentNode === container) {
        container.removeChild(renderer.domElement);
      }
      rigRef.current = null;
      lightsRef.current = null;
      customRootRef.current = null;
    };
  }, [audioEngineRef]);

  const showFallbackBg = bgFailedUrl === backdrop.imageUrl;
  const dimForInspect = renderMode !== 'pbr';

  return (
    <div
      className="relative h-full w-full overflow-hidden bg-[#0e1014]"
      style={{ backgroundImage: backdrop.fallbackGradient }}
    >
      {/* Photorealistic interior/studio backdrop with natural shallow DOF and subtle mouse parallax */}
      {!showFallbackBg && (
        <img
          ref={bgLayerRef}
          src={backdrop.imageUrl}
          alt={backdrop.label}
          referrerPolicy="no-referrer"
          onError={() => setBgFailedUrl(backdrop.imageUrl)}
          className="pointer-events-none absolute inset-0 h-full w-full object-cover transition-[opacity,filter] duration-500 will-change-transform"
          style={{
            transform: 'translate3d(0, 0, 0) scale(1.07)',
            filter: `blur(${dimForInspect ? backdrop.blurPx + 4 : backdrop.blurPx}px) brightness(${dimForInspect ? 0.42 : 0.94})`,
          }}
        />
      )}

      {/* Subtle measured edge vignette & top/bottom legibility scrims */}
      <div
        className="pointer-events-none absolute inset-0"
        style={{
          background: `radial-gradient(ellipse at 50% 42%, transparent 32%, rgba(8, 10, 14, ${
            dimForInspect ? 0.72 : backdrop.overlayOpacity + 0.18
          }) 100%)`,
        }}
      />
      <div
        className="pointer-events-none absolute inset-x-0 top-0 h-28"
        style={{
          background: `linear-gradient(to bottom, ${backdrop.scrimTopColor}, transparent)`,
        }}
      />
      <div
        className="pointer-events-none absolute inset-x-0 bottom-0 h-44"
        style={{
          background: 'linear-gradient(to top, rgba(9, 11, 16, 0.72), transparent)',
        }}
      />

      {/* Transparent WebGL 3D Digital Human Stage */}
      <div
        ref={mountRef}
        className="relative z-[1] h-full w-full cursor-grab active:cursor-grabbing"
      />
      {contextLost && (
        <div className="absolute inset-0 z-10 flex items-center justify-center bg-[#0b0e14]/95 p-6 text-center">
          <div className="max-w-sm space-y-2">
            <p className="text-base font-medium text-[#edf0f5]">3D 渲染上下文已暂停</p>
            <p className="text-sm text-[#94a3b8]">浏览器临时释放了 WebGL 资源，正在尝试自动恢复渲染。</p>
          </div>
        </div>
      )}
    </div>
  );
};
