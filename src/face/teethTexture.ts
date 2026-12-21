import type { TeethConfig } from '../types';

/**
 * 浏览器端牙齿贴图生成器。
 * 把 tools/gen_teeth_atlas.py 的逻辑移植到 Canvas 2D，按 TeethConfig 参数
 * 实时生成 1024x512 的牙齿 atlas（上排 + 中间空隙 + 下排，RGBA，alpha 携带牙冠形状）。
 * 输出 HTMLCanvasElement 可直接作为 WebGL texImage2D 的纹理源。
 */

const W = 1024;
const H = 512;
const MARGIN_X = 26;

const clamp = (x: number, lo = 0, hi = 1) => Math.max(lo, Math.min(hi, x));

/** 牙位形状参数：[宽度权重, 收窄 taper, 切缘尖度 cusp] */
function toothParams(d: number): [number, number, number] {
  if (d < 1) return [1.0, 0.1, 0.02];   // 中切牙
  if (d < 2) return [0.88, 0.14, 0.06]; // 侧切牙
  if (d < 3) return [0.78, 0.22, 0.18]; // 尖牙
  if (d < 4) return [0.85, 0.12, 0.1];  // 前磨牙
  return [0.95, 0.06, 0.04];            // 磨牙
}

/** 由 brightness/warmth 计算基色 RGB（对齐 Python 脚本的暖色模型）。 */
function baseColor(cfg: TeethConfig): [number, number, number] {
  // brightness 1.0 → 亮白 (241,236,225)；0.83 → (200,196,187)
  const lum = 241 * cfg.brightness;
  const r = lum;
  const g = lum - 5 * cfg.brightness - cfg.warmth * 26;
  const b = lum - 16 * cfg.brightness - cfg.warmth * 51;
  return [clamp(r, 0, 255), clamp(g, 0, 255), clamp(b, 0, 255)];
}

/**
 * 根据配置生成牙齿贴图。返回 canvas。
 * 垂直带：上排 [0.15,0.35]、下排 [0.65,0.85]，中间 [0.35,0.65] 为透明空隙，
 * 由 height / verticalGap 参数缩放。
 */
export function generateTeethCanvas(cfg: TeethConfig): HTMLCanvasElement {
  const canvas = document.createElement('canvas');
  canvas.width = W;
  canvas.height = H;
  const ctx = canvas.getContext('2d');
  if (!ctx) return canvas;
  const image = ctx.createImageData(W, H);
  const data = image.data; // RGBA, 逐行从上到下

  const count = Math.round(clamp(cfg.count, 8, 16));
  const fill = clamp(1.0 - cfg.gap * 0.11, 0.8, 1.0);
  const slot = Math.floor((W - 2 * MARGIN_X) / count);
  const archW = count * slot;
  const x0 = Math.floor((W - archW) / 2);
  const centre = (count - 1) / 2;

  // 垂直带：height 缩放牙冠高度（围绕各自中心），verticalGap 缩放上下间距
  const halfH = 0.1 * clamp(cfg.height, 0.5, 1.5);
  const sep = 0.25 + clamp(cfg.verticalGap, 0, 1) * 0.05; // 上/下中心距中心 0.25~0.30
  const upperCentre = 0.5 - sep;
  const lowerCentre = 0.5 + sep;
  const bands: { top: number; bot: number; flip: boolean }[] = [
    { top: upperCentre - halfH, bot: upperCentre + halfH, flip: false },
    { top: lowerCentre - halfH, bot: lowerCentre + halfH, flip: true },
  ];

  const [br, bg, bb] = baseColor(cfg);

  for (const band of bands) {
    const yTop = Math.max(0, Math.floor(band.top * H));
    const yBot = Math.min(H - 1, Math.ceil(band.bot * H));
    const bandH = band.bot - band.top;
    for (let py = yTop; py <= yBot; py++) {
      const rowV = (py + 0.5 - band.top * H) / (bandH * H); // 0..1 in band
      if (rowV < 0 || rowV > 1) continue;
      const v = band.flip ? 1 - rowV : rowV; // v: 0=牙龈端, 1=切缘
      for (let i = 0; i < count; i++) {
        const d = Math.abs(i - centre);
        const [widthW, taper, cusp] = toothParams(d);
        const seed = i * 7 + 3;
        const jitter = (((seed * 37) % 7) - 3) * 0.006;
        for (let sx = 0; sx < slot; sx++) {
          const u = (sx + 0.5) / slot;
          const half = 0.5 * widthW * fill * (1 - taper * v);
          const vlim = 1 - cusp * Math.pow(Math.abs(u - 0.5) * 2, 1.5);
          const du = Math.abs(u - 0.5);
          const edge = half - du;
          if (edge <= 0 || v > vlim) continue;
          let a = Math.min(1, edge / 0.02);
          a *= Math.min(1, (vlim - v) / 0.03);
          a *= Math.min(1, v / 0.02);
          if (a <= 0) continue;

          const gs = Math.pow(1 - v, 2) * 0.2;
          const inc = Math.pow(v, 3) * 0.1;
          const hi = Math.exp(-Math.pow((u - 0.42) / 0.18, 2)) * 0.1;
          const prox = Math.pow(Math.max(0, 1 - Math.min(u, 1 - u) / 0.12), 2) * 0.14;
          let r = br - 34 * gs + 10 * inc + 16 * hi - 34 * prox;
          let g = bg - 42 * gs + 11 * inc + 16 * hi - 34 * prox;
          let b = bb - 38 * gs + 14 * inc + 13 * hi - 30 * prox;
          r *= 1 + jitter; g *= 1 + jitter; b *= 1 + jitter;

          const px = x0 + i * slot + sx;
          const di = (py * W + px) * 4;
          data[di] = clamp(r, 0, 255);
          data[di + 1] = clamp(g, 0, 255);
          data[di + 2] = clamp(b, 0, 255);
          data[di + 3] = clamp(a, 0, 1) * 255;
        }
      }
    }
  }

  ctx.putImageData(image, 0, 0);
  return canvas;
}
