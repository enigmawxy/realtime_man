import * as THREE from 'three';

function seededNoise(x: number, y: number): number {
  const s = Math.sin(x * 127.1 + y * 311.7) * 43758.5453123;
  return s - Math.floor(s);
}

function smoothNoise(x: number, y: number): number {
  const ix = Math.floor(x);
  const iy = Math.floor(y);
  const fx = x - ix;
  const fy = y - iy;
  const u = fx * fx * (3 - 2 * fx);
  const v = fy * fy * (3 - 2 * fy);
  const a = seededNoise(ix, iy);
  const b = seededNoise(ix + 1, iy);
  const c = seededNoise(ix, iy + 1);
  const d = seededNoise(ix + 1, iy + 1);
  return a * (1 - u) * (1 - v) + b * u * (1 - v) + c * (1 - u) * v + d * u * v;
}

function fbm(x: number, y: number, octaves = 3): number {
  let val = 0;
  let amp = 0.5;
  let freq = 1;
  for (let i = 0; i < octaves; i++) {
    val += smoothNoise(x * freq, y * freq) * amp;
    freq *= 2.02;
    amp *= 0.5;
  }
  return val;
}

function hexToRgb(hex: string): [number, number, number] {
  const clean = hex.replace('#', '');
  const num = parseInt(clean, 16);
  return [(num >> 16) & 255, (num >> 8) & 255, num & 255];
}

function mixRgb(
  a: [number, number, number],
  b: [number, number, number],
  t: number
): [number, number, number] {
  const k = Math.max(0, Math.min(1, t));
  return [
    Math.round(a[0] + (b[0] - a[0]) * k),
    Math.round(a[1] + (b[1] - a[1]) * k),
    Math.round(a[2] + (b[2] - a[2]) * k),
  ];
}

/**
 * Generates high-detail procedural facial skin albedo, roughness, and bump textures.
 * UV space matches GnmHeadModel: u in [0, 1] maps azimuth (-PI to +PI, center face u = 0.5),
 * v in [0, 1] maps bottom neck (0) to crown top (1).
 */
export function createSkinTextures(
  baseHex: string,
  subsurfaceHex: string,
  maxAnisotropy: number
): {
  map: THREE.CanvasTexture;
  roughnessMap: THREE.CanvasTexture;
  bumpMap: THREE.CanvasTexture;
} {
  const w = 1024;
  const h = 1024;
  const baseRgb = hexToRgb(baseHex);
  const sssRgb = hexToRgb(subsurfaceHex);
  const lipRgb = mixRgb([186, 98, 92], sssRgb, 0.35);
  const lipDarkRgb = mixRgb([130, 56, 54], sssRgb, 0.25);
  const coolShadowRgb = mixRgb(baseRgb, [130, 128, 148], 0.22);
  const foreheadWarm = mixRgb(baseRgb, [242, 206, 178], 0.16);
  const nostrilDark: [number, number, number] = [38, 22, 20];
  const mouthDark: [number, number, number] = [44, 18, 20];

  const albedoCanvas = document.createElement('canvas');
  albedoCanvas.width = w;
  albedoCanvas.height = h;
  const actx = albedoCanvas.getContext('2d')!;
  const aImg = actx.createImageData(w, h);

  const roughCanvas = document.createElement('canvas');
  roughCanvas.width = w;
  roughCanvas.height = h;
  const rctx = roughCanvas.getContext('2d')!;
  const rImg = rctx.createImageData(w, h);

  const bumpCanvas = document.createElement('canvas');
  bumpCanvas.width = w;
  bumpCanvas.height = h;
  const bctx = bumpCanvas.getContext('2d')!;
  const bImg = bctx.createImageData(w, h);

  const gauss = (x: number, y: number, cx: number, cy: number, rx: number, ry: number) => {
    const dx = (x - cx) / rx;
    const dy = (y - cy) / ry;
    return Math.exp(-0.5 * (dx * dx + dy * dy));
  };

  for (let py = 0; py < h; py++) {
    // Canvas y=0 is top (crown, v=1)
    const v = 1 - py / (h - 1);
    for (let px = 0; px < w; px++) {
      const u = px / (w - 1);
      const sx = u - 0.5; // centered at 0 (nose bridge)
      const ax = Math.abs(sx);

      const n1 = fbm(u * 26, v * 26, 3);
      const pore = fbm(u * 135, v * 135, 2);

      // Subtle regional skin color variation (realistic forehead/cheek/chin melanin zones)
      let rgb: [number, number, number] = [baseRgb[0], baseRgb[1], baseRgb[2]];
      rgb = mixRgb(rgb, foreheadWarm, gauss(ax, v, 0, 0.72, 0.14, 0.08) * 0.55);

      // Rosy cheek blush & zygomatic warmth
      const cheek = gauss(ax, v, 0.095, 0.525, 0.055, 0.048);
      rgb = mixRgb(rgb, sssRgb, cheek * 0.34);

      // Nose bridge & tip subtle warmth / redness
      const noseTip = gauss(ax, v, 0, 0.495, 0.025, 0.022);
      rgb = mixRgb(rgb, sssRgb, noseTip * 0.32);

      // Ear warmth
      const ear = gauss(ax, v, 0.24, 0.54, 0.045, 0.075);
      rgb = mixRgb(rgb, sssRgb, ear * 0.26);

      // Chin subtle blush
      rgb = mixRgb(rgb, sssRgb, gauss(ax, v, 0, 0.325, 0.045, 0.032) * 0.18);

      // Soft orbital socket ambient occlusion & cool undertone under eyes
      const eyeSocket = gauss(ax, v, 0.064, 0.59, 0.04, 0.028);
      rgb = mixRgb(rgb, coolShadowRgb, eyeSocket * 0.42);
      const underEye = gauss(ax, v, 0.062, 0.555, 0.034, 0.015);
      rgb = mixRgb(rgb, coolShadowRgb, underEye * 0.3);

      // Subtle neck & under-jaw soft shadow
      const underJaw = gauss(ax, v, 0, 0.255, 0.15, 0.045);
      rgb = mixRgb(rgb, coolShadowRgb, underJaw * 0.28);

      // Nostril shading underneath nasal wings
      const nostril = gauss(ax, v, 0.018, 0.468, 0.009, 0.006);
      rgb = mixRgb(rgb, nostrilDark, nostril * 0.85);

      // Mouth & lips vermilion gradient
      const lipWidth = 0.058;
      const cupidDip = 0.007 * Math.cos(Math.min(1, ax / 0.022) * Math.PI * 0.5);
      const lipCenterV = 0.402;
      const upperLip =
        ax < lipWidth
          ? Math.exp(-Math.pow((v - (lipCenterV + 0.014 - cupidDip * 0.6)) / 0.013, 2)) *
            Math.pow(1 - Math.pow(ax / lipWidth, 2), 0.7)
          : 0;
      const lowerLip =
        ax < lipWidth * 0.96
          ? Math.exp(-Math.pow((v - (lipCenterV - 0.014)) / 0.015, 2)) *
            Math.pow(1 - Math.pow(ax / (lipWidth * 0.96), 2), 0.65)
          : 0;
      const lipMask = Math.max(upperLip, lowerLip);
      const lipCrease =
        ax < lipWidth * 1.04
          ? Math.exp(-Math.pow((v - lipCenterV) / 0.0042, 2)) *
            Math.pow(1 - Math.pow(ax / (lipWidth * 1.04), 2), 0.45)
          : 0;

      rgb = mixRgb(rgb, lipRgb, lipMask * 0.86);
      rgb = mixRgb(rgb, lipDarkRgb, lipCrease * 0.65);

      // Subtle inner oral darkness inside lip line
      const mouthCore =
        ax < lipWidth * 0.85
          ? Math.exp(-Math.pow((v - lipCenterV) / 0.0028, 2)) *
            Math.pow(1 - Math.pow(ax / (lipWidth * 0.85), 2), 0.4)
          : 0;
      rgb = mixRgb(rgb, mouthDark, mouthCore * 0.78);

      // Delicate freckle/melanin micro-variation so skin never looks plastic
      const microTone = (n1 - 0.5) * 14 + (pore - 0.5) * 8;
      const r = Math.max(0, Math.min(255, rgb[0] + microTone));
      const g = Math.max(0, Math.min(255, rgb[1] + microTone * 0.88));
      const b = Math.max(0, Math.min(255, rgb[2] + microTone * 0.78));

      const idx = (py * w + px) * 4;
      aImg.data[idx] = r;
      aImg.data[idx + 1] = g;
      aImg.data[idx + 2] = b;
      aImg.data[idx + 3] = 255;

      // Roughness map: T-zone & lips subtly shinier, cheeks/neck softer matte
      let rough = 0.56 + (pore - 0.5) * 0.1;
      rough -= gauss(ax, v, 0, 0.72, 0.09, 0.06) * 0.12; // forehead sheen
      rough -= noseTip * 0.16; // nose highlight
      rough -= cheek * 0.08;
      rough -= lipMask * 0.24; // moist natural lips
      const roughByte = Math.max(35, Math.min(235, Math.round(rough * 255)));
      rImg.data[idx] = roughByte;
      rImg.data[idx + 1] = roughByte;
      rImg.data[idx + 2] = roughByte;
      rImg.data[idx + 3] = 255;

      // Bump map: skin micro-pores + gentle vertical lip striations
      let bump = 128 + (pore - 0.5) * 38 + (n1 - 0.5) * 18;
      if (lipMask > 0.2) {
        bump += Math.sin(u * 620) * 16 * lipMask;
      }
      const bumpByte = Math.max(0, Math.min(255, Math.round(bump)));
      bImg.data[idx] = bumpByte;
      bImg.data[idx + 1] = bumpByte;
      bImg.data[idx + 2] = bumpByte;
      bImg.data[idx + 3] = 255;
    }
  }

  actx.putImageData(aImg, 0, 0);
  rctx.putImageData(rImg, 0, 0);
  bctx.putImageData(bImg, 0, 0);

  const map = new THREE.CanvasTexture(albedoCanvas);
  map.colorSpace = THREE.SRGBColorSpace;
  map.anisotropy = maxAnisotropy;

  const roughnessMap = new THREE.CanvasTexture(roughCanvas);
  roughnessMap.anisotropy = maxAnisotropy;

  const bumpMap = new THREE.CanvasTexture(bumpCanvas);
  bumpMap.anisotropy = maxAnisotropy;

  return { map, roughnessMap, bumpMap };
}

/**
 * Generates realistic layered eyeball texture (warm sclera + limbal ring + fibrous iris + pupil).
 * UV center (0.5, 0.5) is the front pole (+Z).
 */
export function createEyeTexture(irisHex: string, maxAnisotropy: number): THREE.CanvasTexture {
  const size = 512;
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d')!;
  const cx = size / 2;
  const cy = size / 2;

  // Warm natural sclera base
  ctx.fillStyle = '#f2ede8';
  ctx.fillRect(0, 0, size, size);

  // Subtle sclera corner vascular tint
  const scleraGrad = ctx.createRadialGradient(cx, cy, size * 0.16, cx, cy, size * 0.48);
  scleraGrad.addColorStop(0, 'rgba(244, 239, 234, 0)');
  scleraGrad.addColorStop(0.75, 'rgba(224, 198, 190, 0.28)');
  scleraGrad.addColorStop(1, 'rgba(182, 134, 128, 0.55)');
  ctx.fillStyle = scleraGrad;
  ctx.fillRect(0, 0, size, size);

  // Fine sclera capillaries around outer edges
  ctx.strokeStyle = 'rgba(190, 108, 102, 0.16)';
  ctx.lineWidth = 1.2;
  for (let i = 0; i < 18; i++) {
    const angle = (i / 18) * Math.PI * 2 + seededNoise(i, 2) * 0.2;
    ctx.beginPath();
    const r0 = size * 0.46;
    const r1 = size * (0.28 + seededNoise(i, 5) * 0.08);
    ctx.moveTo(cx + Math.cos(angle) * r0, cy + Math.sin(angle) * r0);
    ctx.quadraticCurveTo(
      cx + Math.cos(angle + 0.12) * ((r0 + r1) * 0.5),
      cy + Math.sin(angle + 0.12) * ((r0 + r1) * 0.5),
      cx + Math.cos(angle + (seededNoise(i, 9) - 0.5) * 0.18) * r1,
      cy + Math.sin(angle + (seededNoise(i, 9) - 0.5) * 0.18) * r1
    );
    ctx.stroke();
  }

  // Iris outer radius
  const irisR = size * 0.215;
  const irisRgb = hexToRgb(irisHex);
  const darkLimbal = mixRgb(irisRgb, [12, 10, 10], 0.72);
  const innerCollarette = mixRgb(irisRgb, [215, 178, 132], 0.34);

  const irisGrad = ctx.createRadialGradient(cx, cy, irisR * 0.28, cx, cy, irisR);
  irisGrad.addColorStop(0, `rgb(${innerCollarette[0]}, ${innerCollarette[1]}, ${innerCollarette[2]})`);
  irisGrad.addColorStop(0.58, `rgb(${irisRgb[0]}, ${irisRgb[1]}, ${irisRgb[2]})`);
  irisGrad.addColorStop(0.88, `rgb(${darkLimbal[0]}, ${darkLimbal[1]}, ${darkLimbal[2]})`);
  irisGrad.addColorStop(1, 'rgba(30, 26, 24, 0.92)');

  ctx.beginPath();
  ctx.arc(cx, cy, irisR, 0, Math.PI * 2);
  ctx.fillStyle = irisGrad;
  ctx.fill();

  // Radial fibrous iris crypts
  for (let i = 0; i < 160; i++) {
    const a = (i / 160) * Math.PI * 2 + (seededNoise(i, 11) - 0.5) * 0.04;
    const len = irisR * (0.45 + seededNoise(i, 13) * 0.42);
    const bright = seededNoise(i, 17) > 0.48;
    ctx.strokeStyle = bright
      ? `rgba(${Math.min(255, innerCollarette[0] + 35)}, ${Math.min(255, innerCollarette[1] + 28)}, ${Math.min(255, innerCollarette[2] + 22)}, 0.28)`
      : `rgba(${darkLimbal[0]}, ${darkLimbal[1]}, ${darkLimbal[2]}, 0.32)`;
    ctx.lineWidth = 1.4;
    ctx.beginPath();
    ctx.moveTo(cx + Math.cos(a) * irisR * 0.36, cy + Math.sin(a) * irisR * 0.36);
    ctx.lineTo(cx + Math.cos(a) * len, cy + Math.sin(a) * len);
    ctx.stroke();
  }

  // Soft outer limbal ring
  ctx.beginPath();
  ctx.arc(cx, cy, irisR * 0.98, 0, Math.PI * 2);
  ctx.strokeStyle = `rgba(${darkLimbal[0]}, ${darkLimbal[1]}, ${darkLimbal[2]}, 0.72)`;
  ctx.lineWidth = 5;
  ctx.stroke();

  // Pupil
  const pupilGrad = ctx.createRadialGradient(cx, cy, irisR * 0.1, cx, cy, irisR * 0.4);
  pupilGrad.addColorStop(0, '#050507');
  pupilGrad.addColorStop(0.82, '#07070a');
  pupilGrad.addColorStop(1, 'rgba(10, 8, 8, 0.2)');
  ctx.beginPath();
  ctx.arc(cx, cy, irisR * 0.4, 0, Math.PI * 2);
  ctx.fillStyle = pupilGrad;
  ctx.fill();

  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  texture.anisotropy = maxAnisotropy;
  return texture;
}

/**
 * Generates brushed hair-strand texture + bump map for natural anisotropic highlights.
 */
export function createHairTextures(
  hairHex: string,
  maxAnisotropy: number
): { map: THREE.CanvasTexture; bumpMap: THREE.CanvasTexture } {
  const w = 512;
  const h = 512;
  const base = hexToRgb(hairHex);
  const highlight = mixRgb(base, [175, 148, 128], 0.26);
  const shadow = mixRgb(base, [6, 6, 8], 0.52);

  const aCanvas = document.createElement('canvas');
  aCanvas.width = w;
  aCanvas.height = h;
  const actx = aCanvas.getContext('2d')!;
  actx.fillStyle = `rgb(${base[0]}, ${base[1]}, ${base[2]})`;
  actx.fillRect(0, 0, w, h);

  const bCanvas = document.createElement('canvas');
  bCanvas.width = w;
  bCanvas.height = h;
  const bctx = bCanvas.getContext('2d')!;
  bctx.fillStyle = '#808080';
  bctx.fillRect(0, 0, w, h);

  for (let i = 0; i < 650; i++) {
    const x = seededNoise(i, 1) * w;
    const width = 0.8 + seededNoise(i, 3) * 2.4;
    const pick = seededNoise(i, 7);
    const col = pick > 0.7 ? highlight : pick < 0.3 ? shadow : base;
    actx.strokeStyle = `rgba(${col[0]}, ${col[1]}, ${col[2]}, 0.55)`;
    actx.lineWidth = width;
    actx.beginPath();
    actx.moveTo(x, 0);
    actx.bezierCurveTo(
      x + (seededNoise(i, 11) - 0.5) * 14,
      h * 0.35,
      x + (seededNoise(i, 13) - 0.5) * 14,
      h * 0.65,
      x + (seededNoise(i, 15) - 0.5) * 8,
      h
    );
    actx.stroke();

    const g = Math.round(90 + pick * 110);
    bctx.strokeStyle = `rgb(${g},${g},${g})`;
    bctx.lineWidth = width;
    bctx.beginPath();
    bctx.moveTo(x, 0);
    bctx.lineTo(x, h);
    bctx.stroke();
  }

  const map = new THREE.CanvasTexture(aCanvas);
  map.wrapS = THREE.RepeatWrapping;
  map.wrapT = THREE.RepeatWrapping;
  map.repeat.set(2, 1);
  map.colorSpace = THREE.SRGBColorSpace;
  map.anisotropy = maxAnisotropy;

  const bumpMap = new THREE.CanvasTexture(bCanvas);
  bumpMap.wrapS = THREE.RepeatWrapping;
  bumpMap.wrapT = THREE.RepeatWrapping;
  bumpMap.repeat.set(2, 1);
  bumpMap.anisotropy = maxAnisotropy;

  return { map, bumpMap };
}

/**
 * Generates subtle ribbed knit fabric texture for the bust turtleneck collar & shoulders.
 */
export function createFabricTexture(
  colorHex: string,
  maxAnisotropy: number
): { map: THREE.CanvasTexture; bumpMap: THREE.CanvasTexture } {
  const size = 256;
  const base = hexToRgb(colorHex);
  const aCanvas = document.createElement('canvas');
  aCanvas.width = size;
  aCanvas.height = size;
  const actx = aCanvas.getContext('2d')!;
  actx.fillStyle = colorHex;
  actx.fillRect(0, 0, size, size);

  const bCanvas = document.createElement('canvas');
  bCanvas.width = size;
  bCanvas.height = size;
  const bctx = bCanvas.getContext('2d')!;
  bctx.fillStyle = '#808080';
  bctx.fillRect(0, 0, size, size);

  for (let x = 0; x < size; x += 6) {
    const shade = mixRgb(base, [255, 255, 255], 0.06);
    actx.fillStyle = `rgb(${shade[0]},${shade[1]},${shade[2]})`;
    actx.fillRect(x, 0, 2.5, size);
    bctx.fillStyle = '#a8a8a8';
    bctx.fillRect(x, 0, 2.5, size);
    bctx.fillStyle = '#5c5c5c';
    bctx.fillRect(x + 3, 0, 2, size);
  }

  for (let y = 0; y < size; y += 4) {
    actx.fillStyle = 'rgba(0,0,0,0.06)';
    actx.fillRect(0, y, size, 1);
  }

  const map = new THREE.CanvasTexture(aCanvas);
  map.wrapS = THREE.RepeatWrapping;
  map.wrapT = THREE.RepeatWrapping;
  map.repeat.set(6, 4);
  map.colorSpace = THREE.SRGBColorSpace;
  map.anisotropy = maxAnisotropy;

  const bumpMap = new THREE.CanvasTexture(bCanvas);
  bumpMap.wrapS = THREE.RepeatWrapping;
  bumpMap.wrapT = THREE.RepeatWrapping;
  bumpMap.repeat.set(6, 4);
  bumpMap.anisotropy = maxAnisotropy;

  return { map, bumpMap };
}
