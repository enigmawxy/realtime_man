import { FaceLandmarker, FilesetResolver } from '@mediapipe/tasks-vision';
import type { NormalizedLandmark } from '@mediapipe/tasks-vision';
import type { PortraitLandmarks } from '../types';

const base = (import.meta.env.BASE_URL || '/').replace(/\/$/, '');
const wasmBase = `${base}/mediapipe-wasm`;
const modelPath = `${base}/models/face_landmarker.task`;

let landmarkerPromise: Promise<FaceLandmarker> | null = null;

function getLandmarker(): Promise<FaceLandmarker> {
  if (!landmarkerPromise) {
    landmarkerPromise = (async () => {
      const fileset = await FilesetResolver.forVisionTasks(wasmBase);
      return FaceLandmarker.createFromOptions(fileset, {
        baseOptions: { modelAssetPath: modelPath, delegate: 'CPU' },
        runningMode: 'IMAGE',
        numFaces: 1,
        minFaceDetectionConfidence: 0.5,
        minFacePresenceConfidence: 0.5,
        minTrackingConfidence: 0.5,
        outputFaceBlendshapes: false,
        outputFacialTransformationMatrixes: false,
      });
    })().catch((err) => {
      landmarkerPromise = null;
      throw err;
    });
  }
  return landmarkerPromise;
}

const clamp = (v: number, min: number, max: number) => Math.min(max, Math.max(min, v));

const mid = (a: NormalizedLandmark, b: NormalizedLandmark) => ({
  x: (a.x + b.x) / 2,
  y: (a.y + b.y) / 2,
});

/**
 * 从上传的人像照片中检测真实面部关键点，映射为 shader 需要的 PortraitLandmarks。
 * 坐标说明：x / mouthW / eyeW / eyeH 以图片宽度归一化；y / chinBottomY 以图片高度归一化。
 */
export async function detectPortraitLandmarks(
  image: HTMLImageElement | HTMLCanvasElement
): Promise<PortraitLandmarks> {
  const landmarker = await getLandmarker();
  const result = landmarker.detect(image);
  const face = result.faceLandmarks?.[0];
  if (!face || face.length < 468) {
    throw new Error('未检测到清晰人脸，请上传正面、无遮挡的人像照片。');
  }

  const w = image instanceof HTMLCanvasElement ? image.width : image.naturalWidth || image.width || 1;
  const h = image instanceof HTMLCanvasElement ? image.height : image.naturalHeight || image.height || 1;
  const dist = (a: NormalizedLandmark, b: NormalizedLandmark) =>
    Math.hypot((a.x - b.x) * w, (a.y - b.y) * h);

  // MediaPipe 的 left/right 是"被拍摄者"视角；这里按画面左右排序，与 shader 的 leftEye/rightEye 一致。
  const cornersA = { outer: face[33], inner: face[133], top: face[159], bottom: face[145] };
  const cornersB = { inner: face[362], outer: face[263], top: face[386], bottom: face[374] };
  const centerA = mid(cornersA.outer, cornersA.inner);
  const centerB = mid(cornersB.inner, cornersB.outer);
  const [imageLeft, imageRight] = centerA.x <= centerB.x ? [centerA, centerB] : [centerB, centerA];

  const eyeW = clamp(
    (dist(cornersA.outer, cornersA.inner) + dist(cornersB.inner, cornersB.outer)) / (2 * w),
    0.02,
    0.14
  );
  const eyeH = clamp(
    (dist(cornersA.top, cornersA.bottom) + dist(cornersB.top, cornersB.bottom)) / (2 * w),
    0.008,
    0.06
  );

  const mouthCenter = mid(face[13], face[14]);
  const mouthW = clamp(dist(face[61], face[291]) / w, 0.04, 0.3);
  const chinBottomY = clamp(face[152].y, 0.3, 0.98);

  const leftEye = { x: clamp(imageLeft.x, 0.02, 0.98), y: clamp(imageLeft.y, 0.05, 0.95) };
  const rightEye = { x: clamp(imageRight.x, 0.02, 0.98), y: clamp(imageRight.y, 0.05, 0.95) };
  const mouth = {
    x: clamp(mouthCenter.x, 0.02, 0.98),
    y: clamp(mouthCenter.y, 0.05, 0.95),
  };

  if (mouth.y < Math.max(leftEye.y, rightEye.y) + 0.04) {
    throw new Error('人脸关键点定位异常，请上传更清晰、正对镜头的照片。');
  }

  return { leftEye, rightEye, eyeW, eyeH, mouthCenter: mouth, mouthW, chinBottomY };
}
