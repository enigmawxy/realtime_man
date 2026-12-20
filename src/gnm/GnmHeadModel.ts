import * as THREE from 'three';
import type {
  GnmIdentityParams,
  GnmPoseParams,
  OpenXRWeights,
  RenderMode,
  TutorProfile,
} from '../types';
import {
  createEyeTexture,
  createFabricTexture,
  createHairTextures,
  createSkinTextures,
} from './textures';

/**
 * Helper smooth radial falloff in facial UV/angular coordinates.
 */
function gauss2(x: number, y: number, cx: number, cy: number, rx: number, ry: number): number {
  const dx = (x - cx) / rx;
  const dy = (y - cy) / ry;
  return Math.exp(-0.5 * (dx * dx + dy * dy));
}

function clamp(v: number, min: number, max: number): number {
  return v < min ? min : v > max ? max : v;
}

interface HeadVertexMeta {
  // Neutral anatomical coordinates
  baseX: number;
  baseY: number;
  baseZ: number;
  // Facial parametric space: u=0 center face, v in [0,1] from neck base to crown
  theta: number;
  v: number;
  // Masks for fast zero-GC GNM deformation loop
  jawMask: number;
  upperLipMask: number;
  lowerLipMask: number;
  leftMouthCornerMask: number;
  rightMouthCornerMask: number;
  leftCheekMask: number;
  rightCheekMask: number;
  leftBrowInnerMask: number;
  rightBrowInnerMask: number;
  leftBrowOuterMask: number;
  rightBrowOuterMask: number;
  leftUpperLidMask: number;
  rightUpperLidMask: number;
  leftLowerLidMask: number;
  rightLowerLidMask: number;
  leftNoseWingMask: number;
  rightNoseWingMask: number;
  // Identity basis sensitivity weights (B_id)
  idFaceWidth: number;
  idJawWidth: number;
  idCheekbone: number;
  idNoseBridge: number;
  idNoseWidth: number;
  idLipFullness: number;
  idBrowArch: number;
  idChinLength: number;
}

/**
 * Procedural GNM-architecture parametric 3D human head assembly.
 * Implements V(β, φ, θ) = LBS(T_neutral + B_id·β + B_exp·φ, J(β), θ)
 * with complete internal anatomy:
 *  - Dense sculpted craniofacial skin mesh with orbital sockets & oral cavity
 *  - Bilateral articulated eyeballs (sclera/iris/pupil + clearcoat cornea dome)
 *  - Upper & lower dentition arches (sculpted individual teeth crowns + gums)
 *  - Articulated 3D tongue mesh (5 OpenXR tongue channels)
 *  - Curved articulated eyebrow arches & eyelash ribbons
 *  - Layered sculpted hair styles (bob / chignon / short_sculpted)
 *  - Neck, collarbone, and ribbed knit turtleneck bust
 */
export class GnmHeadRig {
  public readonly root = new THREE.Group();
  public readonly headPivot = new THREE.Group();
  public readonly jawPivot = new THREE.Group();
  public readonly leftEyePivot = new THREE.Group();
  public readonly rightEyePivot = new THREE.Group();
  public readonly tonguePivot = new THREE.Group();
  public readonly hairGroup = new THREE.Group();
  public readonly bustGroup = new THREE.Group();
  public readonly browLeftGroup = new THREE.Group();
  public readonly browRightGroup = new THREE.Group();

  private readonly headGeometry: THREE.BufferGeometry;
  private readonly headMesh: THREE.Mesh;
  private readonly skinMaterial: THREE.MeshPhysicalMaterial;
  private readonly wireframeOverlay: THREE.Mesh;
  private readonly innerMouthMesh: THREE.Mesh;
  private readonly teethUpperGroup = new THREE.Group();
  private readonly teethLowerGroup = new THREE.Group();
  private readonly tongueMesh: THREE.Mesh;
  private readonly leftLashUpper: THREE.Mesh;
  private readonly rightLashUpper: THREE.Mesh;
  private readonly leftLashLower: THREE.Mesh;
  private readonly rightLashLower: THREE.Mesh;
  private readonly neckSleeve: THREE.Mesh;
  private readonly earLeft: THREE.Mesh;
  private readonly earRight: THREE.Mesh;

  private readonly vertexMeta: HeadVertexMeta[] = [];
  private readonly posAttr: THREE.BufferAttribute;
  private readonly basePositions: Float32Array;
  private readonly disposableTextures: THREE.Texture[] = [];
  private readonly disposableMaterials: THREE.Material[] = [];
  private readonly disposableGeometries: THREE.BufferGeometry[] = [];
  private readonly maxAnisotropy: number;

  private lastIdentityKey = '';
  private normalFrameCounter = 0;

  // Eye socket reference positions (matches vertex sculpting below: v=0.588 -> y=+0.0335)
  private readonly eyeCenterX = 0.0365;
  private readonly eyeCenterY = 0.0335;
  private readonly eyeCenterZ = 0.086;

  // Real temporomandibular jaw joint pivot in head local space (below ears, behind mouth)
  private readonly jawJointY = 0.008;
  private readonly jawJointZ = -0.014;

  constructor(profile: TutorProfile, maxAnisotropy = 4) {
    this.maxAnisotropy = maxAnisotropy;

    // Position head pivot atop anatomical neck
    this.headPivot.position.set(0, 0.145, 0.008);
    this.root.add(this.headPivot);

    // 1. Sculpted dense craniofacial mesh (84 x 72 grid)
    const skinTex = createSkinTextures(
      profile.skinToneHex,
      profile.skinSubsurfaceHex,
      this.maxAnisotropy
    );
    this.disposableTextures.push(skinTex.map, skinTex.roughnessMap, skinTex.bumpMap);

    this.skinMaterial = new THREE.MeshPhysicalMaterial({
      map: skinTex.map,
      roughnessMap: skinTex.roughnessMap,
      bumpMap: skinTex.bumpMap,
      bumpScale: 0.0014,
      roughness: 0.92,
      metalness: 0.0,
      sheen: 0.36,
      sheenRoughness: 0.65,
      sheenColor: new THREE.Color(profile.skinSubsurfaceHex).lerp(new THREE.Color('#ffd8c6'), 0.45),
      clearcoat: 0.08,
      clearcoatRoughness: 0.48,
      side: THREE.FrontSide,
    });
    this.disposableMaterials.push(this.skinMaterial);

    const { geometry, meta } = this.buildCraniofacialGeometry();
    this.headGeometry = geometry;
    this.vertexMeta = meta;
    this.disposableGeometries.push(geometry);

    this.posAttr = geometry.attributes.position as THREE.BufferAttribute;
    this.basePositions = new Float32Array(this.posAttr.array as Float32Array);

    this.headMesh = new THREE.Mesh(this.headGeometry, this.skinMaterial);
    this.headMesh.castShadow = true;
    this.headMesh.receiveShadow = true;
    this.headMesh.name = 'gnm_skin_mesh';
    this.headPivot.add(this.headMesh);

    // Optional wireframe mesh overlay for GNM topology inspection mode
    const wireMat = new THREE.MeshBasicMaterial({
      color: 0x7cb8ff,
      wireframe: true,
      transparent: true,
      opacity: 0.35,
      depthWrite: false,
    });
    this.disposableMaterials.push(wireMat);
    this.wireframeOverlay = new THREE.Mesh(this.headGeometry, wireMat);
    this.wireframeOverlay.visible = false;
    this.wireframeOverlay.scale.setScalar(1.002);
    this.headPivot.add(this.wireframeOverlay);

    // 2. Sculpted ears (bilateral auricles)
    const earGeo = this.buildEarGeometry();
    this.disposableGeometries.push(earGeo);
    this.earLeft = new THREE.Mesh(earGeo, this.skinMaterial);
    this.earLeft.position.set(0.095, 0.01, -0.008);
    this.earLeft.rotation.set(-0.06, 0.24, -0.08);
    this.earLeft.castShadow = true;
    this.headPivot.add(this.earLeft);

    this.earRight = new THREE.Mesh(earGeo, this.skinMaterial);
    this.earRight.scale.x = -1;
    this.earRight.position.set(-0.095, 0.01, -0.008);
    this.earRight.rotation.set(-0.06, -0.24, 0.08);
    this.earRight.castShadow = true;
    this.headPivot.add(this.earRight);

    // 3. Dark inner oral cavity shell (aligned with mouthV=0.402 -> y=-0.0214)
    const cavityGeo = new THREE.SphereGeometry(0.038, 24, 18);
    cavityGeo.scale(1.04, 0.68, 1.0);
    const cavityMat = new THREE.MeshStandardMaterial({
      color: 0x260d10,
      roughness: 0.9,
      side: THREE.BackSide,
    });
    this.disposableGeometries.push(cavityGeo);
    this.disposableMaterials.push(cavityMat);
    this.innerMouthMesh = new THREE.Mesh(cavityGeo, cavityMat);
    this.innerMouthMesh.position.set(0, -0.021, 0.068);
    this.headPivot.add(this.innerMouthMesh);

    // 4. Articulated jaw pivot carrying lower teeth + tongue
    this.jawPivot.position.set(0, this.jawJointY, this.jawJointZ);
    this.headPivot.add(this.jawPivot);

    // Upper dentition arch (attached to skull/headPivot)
    this.buildDentalArch(this.teethUpperGroup, true);
    this.teethUpperGroup.position.set(0, -0.0145, 0.081);
    this.headPivot.add(this.teethUpperGroup);

    // Lower dentition arch (attached to jawPivot so it opens realistically)
    this.buildDentalArch(this.teethLowerGroup, false);
    this.teethLowerGroup.position.set(
      0,
      -0.027 - this.jawJointY,
      0.079 - this.jawJointZ
    );
    this.jawPivot.add(this.teethLowerGroup);

    // 5. Articulated 3D tongue mesh (GNM internal anatomy)
    this.tonguePivot.position.set(
      0,
      -0.028 - this.jawJointY,
      0.064 - this.jawJointZ
    );
    this.jawPivot.add(this.tonguePivot);
    this.tongueMesh = this.buildTongueMesh();
    this.tonguePivot.add(this.tongueMesh);

    // 6. Bilateral articulated eyeballs (sclera + iris/pupil + clearcoat cornea)
    this.buildEyeball(this.leftEyePivot, profile.irisColorHex);
    this.leftEyePivot.position.set(this.eyeCenterX, this.eyeCenterY, this.eyeCenterZ);
    this.headPivot.add(this.leftEyePivot);

    this.buildEyeball(this.rightEyePivot, profile.irisColorHex);
    this.rightEyePivot.position.set(-this.eyeCenterX, this.eyeCenterY, this.eyeCenterZ);
    this.headPivot.add(this.rightEyePivot);

    // 7. Eyelashes (upper & lower lash ribbons tracking blink)
    const lashMat = new THREE.MeshStandardMaterial({
      color: new THREE.Color(profile.hairColorHex).multiplyScalar(0.55),
      roughness: 0.55,
      metalness: 0.05,
    });
    this.disposableMaterials.push(lashMat);

    const upperLashGeo = this.buildLashGeometry(0.0175, 0.0022, true);
    const lowerLashGeo = this.buildLashGeometry(0.0155, 0.0012, false);
    this.disposableGeometries.push(upperLashGeo, lowerLashGeo);

    this.leftLashUpper = new THREE.Mesh(upperLashGeo, lashMat);
    this.leftLashUpper.position.set(this.eyeCenterX, this.eyeCenterY + 0.007, this.eyeCenterZ + 0.015);
    this.headPivot.add(this.leftLashUpper);

    this.rightLashUpper = new THREE.Mesh(upperLashGeo, lashMat);
    this.rightLashUpper.scale.x = -1;
    this.rightLashUpper.position.set(-this.eyeCenterX, this.eyeCenterY + 0.007, this.eyeCenterZ + 0.015);
    this.headPivot.add(this.rightLashUpper);

    this.leftLashLower = new THREE.Mesh(lowerLashGeo, lashMat);
    this.leftLashLower.position.set(this.eyeCenterX, this.eyeCenterY - 0.0068, this.eyeCenterZ + 0.0145);
    this.headPivot.add(this.leftLashLower);

    this.rightLashLower = new THREE.Mesh(lowerLashGeo, lashMat);
    this.rightLashLower.scale.x = -1;
    this.rightLashLower.position.set(-this.eyeCenterX, this.eyeCenterY - 0.0068, this.eyeCenterZ + 0.0145);
    this.headPivot.add(this.rightLashLower);

    // 8. Layered sculpted eyebrows (move dynamically with OpenXR brow channels)
    this.buildEyebrows(profile.hairColorHex);
    this.headPivot.add(this.browLeftGroup, this.browRightGroup);

    // 9. Hair style group
    this.headPivot.add(this.hairGroup);
    this.buildHair(profile.hairStyle, profile.hairColorHex);

    // 10. Sculpted neck sleeve & tailored turtleneck bust
    this.neckSleeve = this.buildNeckAndBust(profile.outfitColorHex);
    this.root.add(this.bustGroup);

    // Apply initial identity vector
    this.applyIdentity(profile.identity);
  }

  private buildCraniofacialGeometry(): {
    geometry: THREE.BufferGeometry;
    meta: HeadVertexMeta[];
  } {
    const segU = 92; // azimuth around head
    const segV = 74; // bottom neck to crown
    const positions: number[] = [];
    const uvs: number[] = [];
    const indices: number[] = [];
    const meta: HeadVertexMeta[] = [];

    for (let iv = 0; iv <= segV; iv++) {
      const v = iv / segV; // 0 = base of neck, 1 = top crown
      // Vertical mapping from -0.145 (neck base) to +0.165 (top of cranium)
      const phi = v * Math.PI; // 0 bottom pole -> PI top pole
      // Non-linear height distribution to put extra density on the face (v in 0.3..0.72)
      const y = -0.14 + v * 0.295;

      for (let iu = 0; iu <= segU; iu++) {
        const u = iu / segU;
        // theta = 0 is directly facing +Z (nose center), ranges [-PI, +PI]
        const theta = (u - 0.5) * Math.PI * 2;
        const absT = Math.abs(theta);
        const frontMask = Math.max(0, Math.cos(theta));

        // Base craniofacial radial envelope (anatomical egg-skull, fuller at parietal back)
        let rx = 0.094;
        let rz = 0.114;

        // Vertical profile from jaw/neck transition to rounded cranium
        const crownCurve = Math.sin(clamp((v - 0.04) / 0.96, 0, 1) * Math.PI);
        const topDome = v > 0.55 ? Math.pow(Math.cos(((v - 0.55) / 0.45) * (Math.PI * 0.5)), 0.88) : 1.0;

        // Neck constriction below v=0.28, jaw expansion at v=0.3..0.52, broad cranium above
        let profileScale: number;
        if (v < 0.26) {
          // Smooth neck column tapering slightly toward throat
          profileScale = 0.59 + 0.08 * Math.sin(v * Math.PI * 2.2);
          rz = 0.092;
          rx = 0.092;
        } else if (v < 0.45) {
          // Transition from chin/jawline into cheeks
          const t = (v - 0.26) / 0.19;
          const ease = t * t * (3 - 2 * t);
          const neckFactor = 0.62;
          const jawFactor = 0.92;
          profileScale = neckFactor + (jawFactor - neckFactor) * ease;
          // Push chin forward, tuck throat cleanly underneath chin
          rz = 0.096 + 0.018 * ease;
        } else {
          // Full head/cranium dome
          profileScale = Math.max(0.015, topDome * (0.92 + 0.12 * Math.sin(clamp((v - 0.42) / 0.4, 0, 1) * Math.PI)));
          rz = 0.116;
          rx = 0.098;
        }

        let x = Math.sin(theta) * rx * profileScale;
        let z = Math.cos(theta) * rz * profileScale;
        let modY = y;

        // Back of head occipital bulge (realistic skull depth behind ears)
        const backMask = Math.max(0, -Math.cos(theta));
        z -= backMask * 0.024 * gauss2(absT, v, Math.PI, 0.68, 1.15, 0.22);

        // Close neck cleanly under jaw on the front side (submental plane)
        if (v < 0.31 && frontMask > 0.2) {
          const tuck = gauss2(absT, v, 0, 0.22, 0.72, 0.085);
          z -= tuck * 0.028 * frontMask;
        }

        // Taper face into natural jawline V-curve and chin pad
        const chinCurve = gauss2(absT, v, 0, 0.325, 0.3, 0.055);
        z += chinCurve * 0.026;
        modY -= chinCurve * 0.012;

        // Jaw angle narrowing toward chin (mandible silhouette)
        if (v > 0.24 && v < 0.48 && frontMask > 0.05) {
          const jawTaper = gauss2(absT, v, 0.38, 0.34, 0.35, 0.075);
          x *= 1 - jawTaper * 0.14;
        }

        // Zygomatic cheekbone fullness
        const cheekFull = gauss2(absT, v, 0.46, 0.525, 0.24, 0.068);
        x += Math.sign(theta) * cheekFull * 0.011;
        z += cheekFull * 0.012;

        // Soft temple flatness above cheekbones
        const temple = gauss2(absT, v, 0.78, 0.67, 0.24, 0.095);
        x -= Math.sign(theta) * temple * 0.008;

        // Forehead gentle curvature & brow ridge (supraorbital arch)
        const browRidge = gauss2(absT, v, 0.32, 0.642, 0.26, 0.026);
        z += browRidge * 0.0095;
        const foreheadPlane = gauss2(absT, v, 0, 0.75, 0.48, 0.085);
        z += foreheadPlane * 0.006;

        // === ORBITAL EYE SOCKETS === (genuine deep cavities for eyeballs!)
        const eyeTheta = 0.37;
        const eyeV = 0.588;
        const socket = gauss2(absT, v, eyeTheta, eyeV, 0.155, 0.036);
        z -= socket * 0.024;

        // Upper & lower sculpted eyelid rims wrapping cleanly around eyeballs
        const upperLidArc = gauss2(absT, v, eyeTheta, eyeV + 0.023, 0.145, 0.011);
        const lowerLidArc = gauss2(absT, v, eyeTheta, eyeV - 0.023, 0.135, 0.011);
        z += (upperLidArc * 0.014 + lowerLidArc * 0.01);

        // Inner eye opening cutout recess so eyeballs read crisply inside lids
        const eyeOpening = gauss2(absT, v, eyeTheta, eyeV, 0.105, 0.0155);
        z -= eyeOpening * 0.019;

        // Slight brow-bone nasal bridge indent (nasion)
        z -= gauss2(absT, v, 0, 0.6, 0.09, 0.022) * 0.009;

        // === ANATOMICAL SCULPTED NOSE ===
        const noseBridge =
          v > 0.495 && v < 0.625
            ? Math.exp(-Math.pow(absT / 0.085, 2)) *
              Math.pow(clamp(1 - (v - 0.495) / 0.135, 0, 1), 0.75)
            : 0;
        z += noseBridge * 0.025;

        const noseTip = gauss2(absT, v, 0, 0.495, 0.09, 0.024);
        z += noseTip * 0.034;
        modY -= noseTip * 0.003;

        // Flared nostril wings (alae)
        const noseWing = gauss2(absT, v, 0.115, 0.484, 0.056, 0.019);
        z += noseWing * 0.015;
        x += Math.sign(theta) * noseWing * 0.007;

        // Under-nose nostril crease
        const nostrilIndent = gauss2(absT, v, 0.068, 0.467, 0.034, 0.009);
        z -= nostrilIndent * 0.01;
        modY += nostrilIndent * 0.003;

        // Philtrum subtle groove above upper lip
        const philtrum = gauss2(absT, v, 0, 0.44, 0.048, 0.022);
        z -= philtrum * 0.004;

        // === SCULPTED LIPS & ORAL CAVITY ===
        const mouthV = 0.402;
        const mouthSpan = 0.255;
        const cupid = 0.005 * Math.cos(clamp(absT / 0.12, 0, 1) * Math.PI * 0.5);

        const lipHoriz = absT < mouthSpan * 1.25 ? Math.exp(-Math.pow(absT / mouthSpan, 2.2)) : 0;
        const upperLipShape = Math.exp(-Math.pow((v - (mouthV + 0.016 - cupid * 0.4)) / 0.014, 2)) * lipHoriz;
        const lowerLipShape = Math.exp(-Math.pow((v - (mouthV - 0.015)) / 0.016, 2)) * lipHoriz;

        z += upperLipShape * 0.0165 + lowerLipShape * 0.016;
        // Soft curve wrapping lips around dental cylinder
        const mouthCrack =
          Math.exp(-Math.pow((v - mouthV) / 0.0058, 2)) *
          (absT < mouthSpan * 1.05 ? Math.exp(-Math.pow(absT / (mouthSpan * 0.96), 3.0)) : 0);
        z -= mouthCrack * 0.014;

        // Labiomental sulcus (indent between lower lip and chin)
        const chinSulcus = gauss2(absT, v, 0, 0.362, 0.18, 0.015);
        z -= chinSulcus * 0.009;

        // Subtle mouth corner dimples (modiolus)
        const cornerDimple = gauss2(absT, v, mouthSpan * 1.02, mouthV + 0.001, 0.06, 0.013);
        z -= cornerDimple * 0.0065;

        // Avoid degenerate zero-radius seams on extreme crown cap
        if (iv === segV) {
          x = 0;
          z = 0;
        }
        // Keep base seam rounded
        if (iv === 0) {
          const baseScale = Math.max(0.01, crownCurve);
          x = Math.sin(theta) * rx * 0.56 * Math.max(baseScale, 0.9);
          z = Math.cos(theta) * rz * 0.56 * Math.max(baseScale, 0.9);
        }

        positions.push(x, modY, z);
        uvs.push(u, v);

        // Compute anatomical deformation masks for zero-GC real-time GNM rig
        const isLeft = theta >= 0 ? 1 : 0;
        const isRight = theta < 0 ? 1 : 0;

        // Smooth jaw rotation weight (everything below mouth seam on front swings cleanly)
        const jawVWeight = clamp((mouthV - v + 0.008) / 0.055, 0, 1);
        const jawZone =
          v > 0.22 && v < mouthV + 0.012
            ? jawVWeight *
              clamp((frontMask + 0.28) / 1.0, 0, 1) *
              clamp((v - 0.21) / 0.09, 0, 1)
            : 0;

        meta.push({
          baseX: x,
          baseY: modY,
          baseZ: z,
          theta,
          v,
          jawMask: jawZone,
          upperLipMask: upperLipShape,
          lowerLipMask: lowerLipShape,
          leftMouthCornerMask: isLeft * gauss2(absT, v, mouthSpan * 0.92, mouthV, 0.14, 0.028),
          rightMouthCornerMask: isRight * gauss2(absT, v, mouthSpan * 0.92, mouthV, 0.14, 0.028),
          leftCheekMask: isLeft * gauss2(absT, v, 0.44, 0.49, 0.22, 0.055),
          rightCheekMask: isRight * gauss2(absT, v, 0.44, 0.49, 0.22, 0.055),
          leftBrowInnerMask: isLeft * gauss2(absT, v, 0.15, 0.655, 0.14, 0.036),
          rightBrowInnerMask: isRight * gauss2(absT, v, 0.15, 0.655, 0.14, 0.036),
          leftBrowOuterMask: isLeft * gauss2(absT, v, 0.44, 0.648, 0.18, 0.036),
          rightBrowOuterMask: isRight * gauss2(absT, v, 0.44, 0.648, 0.18, 0.036),
          leftUpperLidMask: isLeft * gauss2(absT, v, eyeTheta, eyeV + 0.02, 0.135, 0.018),
          rightUpperLidMask: isRight * gauss2(absT, v, eyeTheta, eyeV + 0.02, 0.135, 0.018),
          leftLowerLidMask: isLeft * gauss2(absT, v, eyeTheta, eyeV - 0.02, 0.13, 0.016),
          rightLowerLidMask: isRight * gauss2(absT, v, eyeTheta, eyeV - 0.02, 0.13, 0.016),
          leftNoseWingMask: isLeft * noseWing,
          rightNoseWingMask: isRight * noseWing,
          idFaceWidth: Math.sign(theta) * clamp(Math.abs(Math.sin(theta)), 0, 1) * clamp((v - 0.26) / 0.18, 0, 1) * (1 - clamp((v - 0.85) / 0.15, 0, 1)),
          idJawWidth: Math.sign(theta) * gauss2(absT, v, 0.48, 0.34, 0.35, 0.085),
          idCheekbone: cheekFull,
          idNoseBridge: noseBridge + noseTip * 0.7,
          idNoseWidth: Math.sign(theta) * noseWing,
          idLipFullness: upperLipShape + lowerLipShape,
          idBrowArch: gauss2(absT, v, 0.38, 0.652, 0.18, 0.03),
          idChinLength: chinCurve + gauss2(absT, v, 0, 0.3, 0.25, 0.045) * 0.6,
        });
      }
    }

    for (let iv = 0; iv < segV; iv++) {
      for (let iu = 0; iu < segU; iu++) {
        const a = iv * (segU + 1) + iu;
        const b = a + 1;
        const c = (iv + 1) * (segU + 1) + iu;
        const d = c + 1;
        indices.push(a, b, d);
        indices.push(a, d, c);
      }
    }

    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
    geometry.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
    geometry.setIndex(indices);
    geometry.computeVertexNormals();
    return { geometry, meta };
  }

  private buildEarGeometry(): THREE.BufferGeometry {
    const geo = new THREE.SphereGeometry(0.021, 18, 16);
    geo.scale(0.45, 1.38, 0.82);
    const pos = geo.attributes.position as THREE.BufferAttribute;
    for (let i = 0; i < pos.count; i++) {
      const x = pos.getX(i);
      const y = pos.getY(i);
      const z = pos.getZ(i);
      // Hollow outer concha bowl slightly
      const bowl = gauss2(y, z, 0, 0.002, 0.015, 0.009);
      pos.setX(i, x + (x > 0 ? -bowl * 0.004 : 0) + (y > 0.01 ? 0.003 : -0.002));
    }
    geo.computeVertexNormals();
    return geo;
  }

  private buildDentalArch(group: THREE.Group, isUpper: boolean) {
    const toothMat = new THREE.MeshPhysicalMaterial({
      color: 0xf4f0e8,
      roughness: 0.2,
      metalness: 0.0,
      clearcoat: 0.72,
      clearcoatRoughness: 0.16,
    });
    const gumMat = new THREE.MeshPhysicalMaterial({
      color: 0xc26e6e,
      roughness: 0.42,
      clearcoat: 0.35,
      clearcoatRoughness: 0.28,
    });
    this.disposableMaterials.push(toothMat, gumMat);

    // Sculpted horseshoe gum ridge
    const gumCurve = new THREE.CatmullRomCurve3([
      new THREE.Vector3(-0.026, 0, -0.018),
      new THREE.Vector3(-0.023, 0, 0.004),
      new THREE.Vector3(-0.012, 0, 0.016),
      new THREE.Vector3(0, 0, 0.019),
      new THREE.Vector3(0.012, 0, 0.016),
      new THREE.Vector3(0.023, 0, 0.004),
      new THREE.Vector3(0.026, 0, -0.018),
    ]);
    const gumGeo = new THREE.TubeGeometry(gumCurve, 24, 0.0068, 10, false);
    this.disposableGeometries.push(gumGeo);
    const gumMesh = new THREE.Mesh(gumGeo, gumMat);
    gumMesh.position.y = isUpper ? 0.0085 : -0.0085;
    group.add(gumMesh);

    // Individual sculpted teeth along arch (10 visible anterior/premolar crowns)
    const toothGeo = new THREE.BoxGeometry(0.0056, 0.0088, 0.0038, 2, 2, 2);
    // Slightly round crown corners
    const tPos = toothGeo.attributes.position as THREE.BufferAttribute;
    for (let i = 0; i < tPos.count; i++) {
      const tx = tPos.getX(i);
      const ty = tPos.getY(i);
      const tz = tPos.getZ(i);
      const dist = Math.hypot(tx / 0.003, ty / 0.005, tz / 0.0022);
      if (dist > 1) {
        const s = 0.88 + 0.12 / dist;
        tPos.setXYZ(i, tx * s, ty * s, tz * s);
      }
    }
    toothGeo.computeVertexNormals();
    this.disposableGeometries.push(toothGeo);

    const count = 10;
    for (let i = 0; i < count; i++) {
      const t = (i + 0.5) / count;
      const p = gumCurve.getPoint(0.1 + t * 0.8);
      const tangent = gumCurve.getTangent(0.1 + t * 0.8);
      const tooth = new THREE.Mesh(toothGeo, toothMat);
      tooth.position.set(p.x, isUpper ? 0.0035 : -0.0035, p.z);
      tooth.rotation.y = Math.atan2(tangent.x, tangent.z) + Math.PI * 0.5;
      // Central incisors slightly wider & taller
      const centerBoost = 1 - Math.abs(t - 0.5) * 0.5;
      tooth.scale.set(isUpper ? 0.88 + centerBoost * 0.28 : 0.78 + centerBoost * 0.16, 0.85 + centerBoost * 0.25, 1);
      group.add(tooth);
    }
  }

  private buildTongueMesh(): THREE.Mesh {
    const geo = new THREE.SphereGeometry(0.019, 24, 18);
    geo.scale(1.05, 0.42, 1.85);
    // Taper tip forward
    const pos = geo.attributes.position as THREE.BufferAttribute;
    for (let i = 0; i < pos.count; i++) {
      const x = pos.getX(i);
      const y = pos.getY(i);
      const z = pos.getZ(i);
      const tipFactor = clamp(z / 0.035, 0, 1);
      // Slight central dorsal groove along tongue surface
      const groove = y > 0 ? Math.exp(-Math.pow(x / 0.006, 2)) * 0.0022 : 0;
      pos.setXYZ(i, x * (1 - tipFactor * 0.34), y - groove, z + 0.016);
    }
    geo.computeVertexNormals();

    const mat = new THREE.MeshPhysicalMaterial({
      color: 0xc86464,
      roughness: 0.32,
      metalness: 0.0,
      clearcoat: 0.65,
      clearcoatRoughness: 0.18,
      sheen: 0.25,
      sheenColor: new THREE.Color(0xffb5b5),
    });
    this.disposableGeometries.push(geo);
    this.disposableMaterials.push(mat);
    const mesh = new THREE.Mesh(geo, mat);
    mesh.name = 'gnm_tongue';
    return mesh;
  }

  private buildEyeball(pivot: THREE.Group, irisHex: string) {
    // Inner textured eyeball sphere (sclera + iris + pupil)
    const eyeTex = createEyeTexture(irisHex, this.maxAnisotropy);
    this.disposableTextures.push(eyeTex);

    const sphereGeo = new THREE.SphereGeometry(0.0165, 32, 24);
    // Map planar front-facing UVs so iris sits crisply on +Z pole
    const pos = sphereGeo.attributes.position as THREE.BufferAttribute;
    const uv = sphereGeo.attributes.uv as THREE.BufferAttribute;
    for (let i = 0; i < pos.count; i++) {
      const px = pos.getX(i);
      const py = pos.getY(i);
      const pz = pos.getZ(i);
      if (pz > -0.005) {
        uv.setXY(i, 0.5 + px / 0.036, 0.5 + py / 0.036);
      } else {
        uv.setXY(i, 0.04, 0.04);
      }
    }
    uv.needsUpdate = true;

    const eyeMat = new THREE.MeshStandardMaterial({
      map: eyeTex,
      roughness: 0.22,
      metalness: 0.0,
    });
    this.disposableGeometries.push(sphereGeo);
    this.disposableMaterials.push(eyeMat);
    const ball = new THREE.Mesh(sphereGeo, eyeMat);
    pivot.add(ball);

    // Outer wet glossy cornea shell for lifelike catchlights
    const corneaGeo = new THREE.SphereGeometry(0.0171, 24, 18);
    const corneaMat = new THREE.MeshPhysicalMaterial({
      color: 0xffffff,
      transparent: true,
      opacity: 0.14,
      roughness: 0.03,
      metalness: 0.0,
      clearcoat: 1.0,
      clearcoatRoughness: 0.02,
      depthWrite: false,
    });
    this.disposableGeometries.push(corneaGeo);
    this.disposableMaterials.push(corneaMat);
    const cornea = new THREE.Mesh(corneaGeo, corneaMat);
    cornea.renderOrder = 2;
    pivot.add(cornea);
  }

  private buildLashGeometry(width: number, thickness: number, upper: boolean): THREE.BufferGeometry {
    const curve = new THREE.CatmullRomCurve3([
      new THREE.Vector3(-width * 0.85, upper ? -0.0025 : 0.002, -0.001),
      new THREE.Vector3(-width * 0.25, upper ? 0.003 : -0.0012, 0.0045),
      new THREE.Vector3(width * 0.45, upper ? 0.0025 : -0.001, 0.0035),
      new THREE.Vector3(width, upper ? -0.0005 : 0.0015, -0.003),
    ]);
    return new THREE.TubeGeometry(curve, 14, thickness, 6, false);
  }

  private buildEyebrows(hairHex: string) {
    this.browLeftGroup.clear();
    this.browRightGroup.clear();

    const mat = new THREE.MeshStandardMaterial({
      color: new THREE.Color(hairHex).multiplyScalar(0.85),
      roughness: 0.72,
      metalness: 0.04,
    });
    this.disposableMaterials.push(mat);

    const browCurve = new THREE.CatmullRomCurve3([
      new THREE.Vector3(0.015, 0.052, 0.111),
      new THREE.Vector3(0.033, 0.057, 0.109),
      new THREE.Vector3(0.052, 0.0545, 0.098),
      new THREE.Vector3(0.068, 0.0485, 0.08),
    ]);

    const leftGeo = new THREE.TubeGeometry(browCurve, 20, 0.0038, 8, false);
    // Taper tail elegantly
    const pos = leftGeo.attributes.position as THREE.BufferAttribute;
    const uv = leftGeo.attributes.uv as THREE.BufferAttribute;
    for (let i = 0; i < pos.count; i++) {
      const t = uv.getX(i); // 0 inner -> 1 outer tail
      const center = browCurve.getPoint(clamp(t, 0, 1));
      const scale = t < 0.15 ? 0.8 + t * 1.4 : 1.0 - Math.pow((t - 0.15) / 0.85, 1.4) * 0.65;
      pos.setXYZ(
        i,
        center.x + (pos.getX(i) - center.x) * scale,
        center.y + (pos.getY(i) - center.y) * scale * 0.72,
        center.z + (pos.getZ(i) - center.z) * scale * 0.62
      );
    }
    leftGeo.computeVertexNormals();
    this.disposableGeometries.push(leftGeo);

    const leftBrow = new THREE.Mesh(leftGeo, mat);
    this.browLeftGroup.add(leftBrow);

    const rightBrow = new THREE.Mesh(leftGeo, mat);
    rightBrow.scale.x = -1;
    this.browRightGroup.add(rightBrow);
  }

  private buildHair(style: TutorProfile['hairStyle'], hairHex: string) {
    while (this.hairGroup.children.length > 0) {
      const child = this.hairGroup.children[0];
      this.hairGroup.remove(child);
    }

    const hairTex = createHairTextures(hairHex, this.maxAnisotropy);
    this.disposableTextures.push(hairTex.map, hairTex.bumpMap);

    const hairMat = new THREE.MeshPhysicalMaterial({
      map: hairTex.map,
      bumpMap: hairTex.bumpMap,
      bumpScale: 0.004,
      roughness: 0.42,
      metalness: 0.06,
      clearcoat: 0.34,
      clearcoatRoughness: 0.32,
      sheen: 0.45,
      sheenColor: new THREE.Color(hairHex).lerp(new THREE.Color('#c8a890'), 0.35),
      side: THREE.DoubleSide,
    });
    this.disposableMaterials.push(hairMat);

    // Sculpted cranial scalp cap leaving forehead & face cleanly exposed
    const capGeo = new THREE.SphereGeometry(0.106, 48, 36, 0, Math.PI * 2, 0, Math.PI * 0.68);
    capGeo.scale(0.99, 1.07, 1.15);
    const capPos = capGeo.attributes.position as THREE.BufferAttribute;
    for (let i = 0; i < capPos.count; i++) {
      let x = capPos.getX(i);
      let y = capPos.getY(i);
      let z = capPos.getZ(i);
      // Push hairline cleanly back over the forehead and sweep gently around ears
      if (z > 0.025 && y < 0.095) {
        const lift = clamp((z - 0.025) / 0.095, 0, 1);
        y += lift * 0.048 * (1 - Math.abs(x) / 0.14);
        z -= lift * 0.012;
      }
      // Back fullness
      if (z < -0.02) {
        z -= 0.012;
      }
      capPos.setXYZ(i, x, y + 0.024, z - 0.006);
    }
    capGeo.computeVertexNormals();
    this.disposableGeometries.push(capGeo);
    const cap = new THREE.Mesh(capGeo, hairMat);
    cap.castShadow = true;
    this.hairGroup.add(cap);

    // Layered sculpted side-framing locks / strands tailored by hairstyle
    const addLock = (pts: THREE.Vector3[], radius: number, flattenX = 0.55) => {
      const curve = new THREE.CatmullRomCurve3(pts);
      const geo = new THREE.TubeGeometry(curve, 22, radius, 10, false);
      const pos = geo.attributes.position as THREE.BufferAttribute;
      const uv = geo.attributes.uv as THREE.BufferAttribute;
      for (let i = 0; i < pos.count; i++) {
        const t = uv.getX(i);
        const c = curve.getPoint(clamp(t, 0, 1));
        const taper = 1 - Math.pow(t, 1.8) * 0.68;
        pos.setXYZ(
          i,
          c.x + (pos.getX(i) - c.x) * taper * flattenX,
          c.y + (pos.getY(i) - c.y) * taper,
          c.z + (pos.getZ(i) - c.z) * taper
        );
      }
      geo.computeVertexNormals();
      this.disposableGeometries.push(geo);
      const mesh = new THREE.Mesh(geo, hairMat);
      mesh.castShadow = true;
      this.hairGroup.add(mesh);
    };

    if (style === 'bob') {
      // Soft side-swept curtain bangs framing forehead
      addLock([
        new THREE.Vector3(-0.01, 0.145, 0.048),
        new THREE.Vector3(0.036, 0.118, 0.092),
        new THREE.Vector3(0.072, 0.078, 0.088),
        new THREE.Vector3(0.094, 0.018, 0.068),
      ], 0.022, 0.62);
      addLock([
        new THREE.Vector3(-0.008, 0.142, 0.052),
        new THREE.Vector3(-0.045, 0.112, 0.092),
        new THREE.Vector3(-0.078, 0.068, 0.084),
        new THREE.Vector3(-0.095, 0.005, 0.062),
      ], 0.02, 0.6);

      // Sculpted chin-length bob curtains on both sides & nape
      for (const side of [-1, 1]) {
        for (let k = 0; k < 5; k++) {
          const zBack = 0.042 - k * 0.034;
          const xBase = side * (0.092 + (k === 1 ? 0.012 : 0.004));
          addLock([
            new THREE.Vector3(side * 0.055, 0.132, zBack - 0.008),
            new THREE.Vector3(xBase * 1.06, 0.052, zBack),
            new THREE.Vector3(xBase * 1.04, -0.042, zBack - 0.008),
            new THREE.Vector3(xBase * 0.88, -0.096, zBack + 0.004),
          ], 0.028, 0.55);
        }
      }
      // Back bob drape
      for (let i = -2; i <= 2; i++) {
        addLock([
          new THREE.Vector3(i * 0.028, 0.125, -0.065),
          new THREE.Vector3(i * 0.032, 0.03, -0.118),
          new THREE.Vector3(i * 0.03, -0.075, -0.115),
          new THREE.Vector3(i * 0.026, -0.105, -0.082),
        ], 0.032, 1.0);
      }
    } else if (style === 'chignon') {
      // Polished swept-back bangs & side volume
      addLock([
        new THREE.Vector3(-0.015, 0.145, 0.05),
        new THREE.Vector3(0.042, 0.125, 0.086),
        new THREE.Vector3(0.082, 0.075, 0.062),
        new THREE.Vector3(0.095, 0.018, -0.012),
      ], 0.024, 0.58);
      addLock([
        new THREE.Vector3(0.005, 0.145, 0.052),
        new THREE.Vector3(-0.046, 0.12, 0.088),
        new THREE.Vector3(-0.084, 0.072, 0.058),
        new THREE.Vector3(-0.094, 0.012, -0.018),
      ], 0.024, 0.58);

      // Elegant low sculpted bun at nape
      const bunGeo = new THREE.SphereGeometry(0.056, 28, 22);
      bunGeo.scale(1.12, 0.92, 0.95);
      this.disposableGeometries.push(bunGeo);
      const bun = new THREE.Mesh(bunGeo, hairMat);
      bun.position.set(0, -0.01, -0.118);
      bun.castShadow = true;
      this.hairGroup.add(bun);

      for (const side of [-1, 1]) {
        addLock([
          new THREE.Vector3(side * 0.082, 0.058, 0.038),
          new THREE.Vector3(side * 0.092, 0.005, -0.025),
          new THREE.Vector3(side * 0.055, -0.018, -0.095),
          new THREE.Vector3(0, -0.012, -0.125),
        ], 0.026, 0.58);
      }
    } else {
      // Short modern sculpted crop (Mingyu)
      for (let i = -3; i <= 3; i++) {
        const xOff = i * 0.022;
        addLock([
          new THREE.Vector3(xOff * 0.7, 0.142, 0.005),
          new THREE.Vector3(xOff * 0.9, 0.138, 0.064),
          new THREE.Vector3(xOff * 1.05 + 0.014, 0.105, 0.095),
        ], 0.021, 0.85);
      }
      for (const side of [-1, 1]) {
        for (let k = 0; k < 3; k++) {
          const z = 0.025 - k * 0.036;
          addLock([
            new THREE.Vector3(side * 0.082, 0.1, z),
            new THREE.Vector3(side * 0.096, 0.048, z - 0.004),
            new THREE.Vector3(side * 0.091, 0.008, z - 0.006),
          ], 0.018, 0.48);
        }
      }
      for (let i = -2; i <= 2; i++) {
        addLock([
          new THREE.Vector3(i * 0.028, 0.11, -0.075),
          new THREE.Vector3(i * 0.03, 0.035, -0.115),
          new THREE.Vector3(i * 0.024, -0.038, -0.092),
        ], 0.028, 1.0);
      }
    }
  }

  private buildNeckAndBust(outfitHex: string): THREE.Mesh {
    const fabricTex = createFabricTexture(outfitHex, this.maxAnisotropy);
    this.disposableTextures.push(fabricTex.map, fabricTex.bumpMap);

    const fabricMat = new THREE.MeshPhysicalMaterial({
      map: fabricTex.map,
      bumpMap: fabricTex.bumpMap,
      bumpScale: 0.0025,
      roughness: 0.88,
      metalness: 0.0,
      sheen: 0.42,
      sheenRoughness: 0.72,
      sheenColor: new THREE.Color(outfitHex).lerp(new THREE.Color('#9fb2d1'), 0.35),
    });
    this.disposableMaterials.push(fabricMat);

    // Lower neck skin bridge seamlessly entering collar
    const neckGeo = new THREE.CylinderGeometry(0.056, 0.068, 0.095, 36);
    this.disposableGeometries.push(neckGeo);
    const neckMesh = new THREE.Mesh(neckGeo, this.skinMaterial);
    neckMesh.position.set(0, 0.022, -0.004);
    neckMesh.castShadow = true;
    neckMesh.receiveShadow = true;
    this.bustGroup.add(neckMesh);

    // Sculpted turtleneck collar ring
    const collarGeo = new THREE.LatheGeometry(
      [
        new THREE.Vector2(0.078, -0.02),
        new THREE.Vector2(0.074, 0.004),
        new THREE.Vector2(0.067, 0.032),
        new THREE.Vector2(0.069, 0.05),
        new THREE.Vector2(0.06, 0.054),
      ],
      48
    );
    this.disposableGeometries.push(collarGeo);
    const collar = new THREE.Mesh(collarGeo, fabricMat);
    collar.position.set(0, -0.015, -0.004);
    collar.scale.set(1.02, 1.0, 1.1);
    collar.castShadow = true;
    collar.receiveShadow = true;
    this.bustGroup.add(collar);

    // Broad graceful torso & shoulders silhouette
    const torsoGeo = new THREE.SphereGeometry(0.24, 52, 28, 0, Math.PI * 2, 0, Math.PI * 0.6);
    torsoGeo.scale(1.16, 0.72, 0.56);
    const tPos = torsoGeo.attributes.position as THREE.BufferAttribute;
    for (let i = 0; i < tPos.count; i++) {
      let x = tPos.getX(i);
      let y = tPos.getY(i);
      let z = tPos.getZ(i);
      // Flatten shoulder ridge slightly & drop softly below clavicles
      y -= Math.pow(Math.abs(x) / 0.28, 1.6) * 0.022;
      if (y < -0.14) y = -0.14;
      tPos.setXYZ(i, x, y, z);
    }
    torsoGeo.computeVertexNormals();
    this.disposableGeometries.push(torsoGeo);

    const torso = new THREE.Mesh(torsoGeo, fabricMat);
    torso.position.set(0, -0.155, -0.012);
    torso.castShadow = true;
    torso.receiveShadow = true;
    this.bustGroup.add(torso);

    return neckMesh;
  }

  public updateTutorAppearance(profile: TutorProfile) {
    const skinTex = createSkinTextures(
      profile.skinToneHex,
      profile.skinSubsurfaceHex,
      this.maxAnisotropy
    );
    this.skinMaterial.map = skinTex.map;
    this.skinMaterial.roughnessMap = skinTex.roughnessMap;
    this.skinMaterial.bumpMap = skinTex.bumpMap;
    this.skinMaterial.sheenColor = new THREE.Color(profile.skinSubsurfaceHex).lerp(
      new THREE.Color('#ffd8c6'),
      0.45
    );
    this.skinMaterial.needsUpdate = true;
    this.disposableTextures.push(skinTex.map, skinTex.roughnessMap, skinTex.bumpMap);

    // Update eyeballs iris color
    const newEyeTex = createEyeTexture(profile.irisColorHex, this.maxAnisotropy);
    this.disposableTextures.push(newEyeTex);
    [this.leftEyePivot, this.rightEyePivot].forEach((pivot) => {
      const innerBall = pivot.children[0] as THREE.Mesh | undefined;
      if (innerBall) {
        const mat = innerBall.material as THREE.MeshStandardMaterial;
        mat.map = newEyeTex;
        mat.needsUpdate = true;
      }
    });

    // Rebuild eyebrows, hairstyle, and bust fabric color
    this.buildEyebrows(profile.hairColorHex);
    this.buildHair(profile.hairStyle, profile.hairColorHex);

    const fabricTex = createFabricTexture(profile.outfitColorHex, this.maxAnisotropy);
    this.disposableTextures.push(fabricTex.map, fabricTex.bumpMap);
    this.bustGroup.children.forEach((child, idx) => {
      if (idx > 0 && child instanceof THREE.Mesh) {
        const mat = child.material as THREE.MeshPhysicalMaterial;
        mat.map = fabricTex.map;
        mat.bumpMap = fabricTex.bumpMap;
        mat.needsUpdate = true;
      }
    });

    this.lastIdentityKey = '';
    this.applyIdentity(profile.identity);
  }

  public setRenderMode(mode: RenderMode) {
    if (mode === 'pbr') {
      this.skinMaterial.transparent = false;
      this.skinMaterial.opacity = 1;
      this.skinMaterial.depthWrite = true;
      this.wireframeOverlay.visible = false;
      this.hairGroup.visible = true;
      this.headMesh.visible = true;
      this.earLeft.visible = true;
      this.earRight.visible = true;
      this.neckSleeve.visible = true;
    } else if (mode === 'anatomy') {
      // Translucent frosted skin shell so eyeballs, teeth, gums, and curling tongue are clearly visible!
      this.skinMaterial.transparent = true;
      this.skinMaterial.opacity = 0.28;
      this.skinMaterial.depthWrite = false;
      this.wireframeOverlay.visible = true;
      (this.wireframeOverlay.material as THREE.MeshBasicMaterial).opacity = 0.14;
      this.hairGroup.visible = false;
      this.headMesh.visible = true;
      this.earLeft.visible = true;
      this.earRight.visible = true;
      this.neckSleeve.visible = false;
    } else {
      // Pure topological wireframe inspection mode
      this.skinMaterial.transparent = true;
      this.skinMaterial.opacity = 0.2;
      this.skinMaterial.depthWrite = false;
      this.wireframeOverlay.visible = true;
      (this.wireframeOverlay.material as THREE.MeshBasicMaterial).opacity = 0.58;
      this.hairGroup.visible = false;
      this.headMesh.visible = true;
      this.earLeft.visible = false;
      this.earRight.visible = false;
      this.neckSleeve.visible = false;
    }
    this.skinMaterial.needsUpdate = true;
  }

  public applyIdentity(identity: GnmIdentityParams) {
    const key = `${identity.faceWidth.toFixed(3)},${identity.jawWidth.toFixed(3)},${identity.cheekboneProminence.toFixed(3)},${identity.noseBridgeHeight.toFixed(3)},${identity.noseWidth.toFixed(3)},${identity.lipFullness.toFixed(3)},${identity.browArch.toFixed(3)},${identity.eyeSpacing.toFixed(3)},${identity.chinLength.toFixed(3)},${identity.headScale.toFixed(3)}`;
    if (key === this.lastIdentityKey) return;
    this.lastIdentityKey = key;

    // Overall head scale
    const s = 1 + identity.headScale * 0.16;
    this.headPivot.scale.setScalar(s);

    // Eye spacing offset
    const spacingOffset = identity.eyeSpacing * 0.0055;
    this.leftEyePivot.position.x = this.eyeCenterX + spacingOffset;
    this.rightEyePivot.position.x = -(this.eyeCenterX + spacingOffset);
    this.leftLashUpper.position.x = this.eyeCenterX + spacingOffset;
    this.rightLashUpper.position.x = -(this.eyeCenterX + spacingOffset);
    this.leftLashLower.position.x = this.eyeCenterX + spacingOffset;
    this.rightLashLower.position.x = -(this.eyeCenterX + spacingOffset);
  }

  /**
   * Real-time zero-GC update applying GNM equation:
   * V(β, φ, θ) = LBS(T_neutral + B_id·β + B_exp·φ, J(β), θ)
   */
  public applyFrame(
    identity: GnmIdentityParams,
    weights: OpenXRWeights,
    pose: GnmPoseParams,
    breathingPhase: number
  ) {
    this.applyIdentity(identity);

    // 1. Head & neck pose (θ) + gentle breathing lift
    this.headPivot.rotation.set(
      pose.headPitch + Math.sin(breathingPhase) * 0.009,
      pose.headYaw,
      pose.headRoll
    );
    this.bustGroup.position.y = Math.sin(breathingPhase - 0.3) * 0.0035;

    // 2. Bilateral eye gaze rotation
    const eyeYaw = clamp(pose.gazeYaw, -0.38, 0.38);
    const eyePitch = clamp(pose.gazePitch, -0.28, 0.28);
    this.leftEyePivot.rotation.set(eyePitch, eyeYaw, 0);
    this.rightEyePivot.rotation.set(eyePitch, eyeYaw, 0);

    // 3. Articulated jaw bone pivot (rotates lower teeth + tongue around real TMJ)
    const jawAngle = clamp(weights.jawOpen, 0, 1) * 0.42;
    const jawSide = (weights.jawRight - weights.jawLeft) * 0.009;
    const jawFwd = clamp(weights.jawForward, 0, 1) * 0.008;
    this.jawPivot.rotation.set(jawAngle, (weights.jawRight - weights.jawLeft) * 0.08, 0);
    this.jawPivot.position.set(jawSide, this.jawJointY, this.jawJointZ + jawFwd);

    // 4. Articulated 3D tongue mesh (5 OpenXR tongue channels!)
    const tOut = clamp(weights.tongueOut, 0, 1);
    const tUp = clamp(weights.tongueUp, 0, 1);
    const tDown = clamp(weights.tongueDown, 0, 1);
    const tLR = clamp(weights.tongueRight - weights.tongueLeft, -1, 1);
    this.tonguePivot.position.set(
      tLR * 0.011,
      -0.028 - this.jawJointY + (tUp - tDown) * 0.009,
      0.064 - this.jawJointZ + tOut * 0.025
    );
    this.tonguePivot.rotation.set(-(tUp - tDown) * 0.38, tLR * 0.26, 0);
    this.tongueMesh.scale.set(1 - tOut * 0.14, 1 + tUp * 0.1, 1 + tOut * 0.35);

    // 5. Eyelash tracking blink + eyeWide
    const blinkL = clamp(weights.eyeBlinkLeft, 0, 1);
    const blinkR = clamp(weights.eyeBlinkRight, 0, 1);
    const wideL = clamp(weights.eyeWideLeft, 0, 1);
    const wideR = clamp(weights.eyeWideRight, 0, 1);

    this.leftLashUpper.position.y = this.eyeCenterY + 0.007 - blinkL * 0.0125 + wideL * 0.003;
    this.rightLashUpper.position.y = this.eyeCenterY + 0.007 - blinkR * 0.0125 + wideR * 0.003;
    this.leftLashLower.position.y = this.eyeCenterY - 0.0068 + blinkL * 0.0028 + weights.eyeSquintLeft * 0.0022;
    this.rightLashLower.position.y = this.eyeCenterY - 0.0068 + blinkR * 0.0028 + weights.eyeSquintRight * 0.0022;

    // 6. Sculpted eyebrows follow brow channels cleanly
    const browUpL = weights.browInnerUp * 0.008 + weights.browOuterUpLeft * 0.009 - weights.browDownLeft * 0.006;
    const browUpR = weights.browInnerUp * 0.008 + weights.browOuterUpRight * 0.009 - weights.browDownRight * 0.006;
    const browTiltL = (weights.browInnerUp - weights.browOuterUpLeft) * 0.14 - weights.browDownLeft * 0.15;
    const browTiltR = -(weights.browInnerUp - weights.browOuterUpRight) * 0.14 + weights.browDownRight * 0.15;
    this.browLeftGroup.position.y = browUpL + identity.browArch * 0.003;
    this.browLeftGroup.rotation.z = browTiltL;
    this.browRightGroup.position.y = browUpR + identity.browArch * 0.003;
    this.browRightGroup.rotation.z = browTiltR;

    // 7. Per-vertex parametric skin mesh update: V = T_neutral + B_id·β + B_exp·φ
    const smileL = clamp(weights.mouthSmileLeft, 0, 1);
    const smileR = clamp(weights.mouthSmileRight, 0, 1);
    const frownL = clamp(weights.mouthFrownLeft, 0, 1);
    const frownR = clamp(weights.mouthFrownRight, 0, 1);
    const stretchL = clamp(weights.mouthStretchLeft, 0, 1);
    const stretchR = clamp(weights.mouthStretchRight, 0, 1);
    const pucker = clamp(weights.lipsPucker, 0, 1);
    const funnel = clamp(weights.lipsFunnel, 0, 1);
    const upperUpL = clamp(weights.mouthUpperUpLeft, 0, 1);
    const upperUpR = clamp(weights.mouthUpperUpRight, 0, 1);
    const lowerDownL = clamp(weights.mouthLowerDownLeft, 0, 1);
    const lowerDownR = clamp(weights.mouthLowerDownRight, 0, 1);
    const cheekSqL = clamp(weights.cheekSquintLeft, 0, 1);
    const cheekSqR = clamp(weights.cheekSquintRight, 0, 1);
    const cheekPuffL = clamp(weights.cheekPuffLeft, 0, 1);
    const cheekPuffR = clamp(weights.cheekPuffRight, 0, 1);
    const shiftX = (weights.mouthRight - weights.mouthLeft) * 0.007;
    const jawDropCos = Math.cos(jawAngle);
    const jawDropSin = Math.sin(jawAngle);

    const arr = this.posAttr.array as Float32Array;
    const meta = this.vertexMeta;
    const count = meta.length;

    for (let i = 0; i < count; i++) {
      const m = meta[i];
      let x = m.baseX;
      let y = m.baseY;
      let z = m.baseZ;

      // Identity (β) linear displacements
      x += m.idFaceWidth * identity.faceWidth * 0.014;
      x += m.idJawWidth * identity.jawWidth * 0.012;
      z += m.idCheekbone * identity.cheekboneProminence * 0.007;
      z += m.idNoseBridge * identity.noseBridgeHeight * 0.009;
      x += m.idNoseWidth * identity.noseWidth * 0.005;
      z += m.idLipFullness * identity.lipFullness * 0.006;
      y += m.idBrowArch * identity.browArch * 0.0045;
      y -= m.idChinLength * identity.chinLength * 0.011;

      // Jaw rotation LBS around temporomandibular joint
      if (m.jawMask > 0.001 && (jawAngle > 0.001 || Math.abs(jawSide) > 0.0001 || jawFwd > 0.0001)) {
        const dy = y - this.jawJointY;
        const dz = z - this.jawJointZ;
        const ry = dy * jawDropCos - dz * jawDropSin + this.jawJointY;
        const rz = dy * jawDropSin + dz * jawDropCos + this.jawJointZ;
        const w = m.jawMask;
        x += jawSide * w;
        y += (ry - y) * w;
        z += (rz - z + jawFwd) * w;
      }

      // Upper lip articulation (lifts clearly to reveal upper teeth on smile / /θ/ / f / v)
      if (m.upperLipMask > 0.001) {
        const uLift = m.theta >= 0 ? upperUpL : upperUpR;
        y += m.upperLipMask * (uLift * 0.01 + funnel * 0.005 - weights.mouthClose * 0.006);
        z += m.upperLipMask * (pucker * 0.015 + funnel * 0.011 - weights.mouthRollUpper * 0.008);
        x *= 1 - m.upperLipMask * (pucker * 0.24 + funnel * 0.14);
      }

      // Lower lip articulation
      if (m.lowerLipMask > 0.001) {
        const lDrop = m.theta >= 0 ? lowerDownL : lowerDownR;
        y -= m.lowerLipMask * (lDrop * 0.011 + funnel * 0.005 - weights.mouthClose * 0.006);
        z += m.lowerLipMask * (pucker * 0.015 + funnel * 0.012 - weights.mouthRollLower * 0.008);
        x *= 1 - m.lowerLipMask * (pucker * 0.24 + funnel * 0.14);
      }

      // Oral commissures (smiles, frowns, lip stretch for /iː/)
      if (m.leftMouthCornerMask > 0.001) {
        const w = m.leftMouthCornerMask;
        x += w * (smileL * 0.0085 + stretchL * 0.009 - pucker * 0.008);
        y += w * (smileL * 0.0095 - frownL * 0.0085);
        z -= w * smileL * 0.0055;
      }
      if (m.rightMouthCornerMask > 0.001) {
        const w = m.rightMouthCornerMask;
        x -= w * (smileR * 0.0085 + stretchR * 0.009 - pucker * 0.008);
        y += w * (smileR * 0.0095 - frownR * 0.0085);
        z -= w * smileR * 0.0055;
      }

      // Subtle lateral mouth shift
      if (Math.abs(shiftX) > 0.0001 && (m.upperLipMask > 0.05 || m.lowerLipMask > 0.05)) {
        x += shiftX * (m.upperLipMask + m.lowerLipMask) * 0.65;
      }

      // Cheeks puff & zygomatic smile lift
      if (m.leftCheekMask > 0.001) {
        const w = m.leftCheekMask;
        y += w * cheekSqL * 0.006;
        z += w * (cheekSqL * 0.0055 + cheekPuffL * 0.013);
        x += w * cheekPuffL * 0.01;
      }
      if (m.rightCheekMask > 0.001) {
        const w = m.rightCheekMask;
        y += w * cheekSqR * 0.006;
        z += w * (cheekSqR * 0.0055 + cheekPuffR * 0.013);
        x -= w * cheekPuffR * 0.01;
      }

      // Brow ridge deformation
      if (m.leftBrowInnerMask > 0.001) {
        y += m.leftBrowInnerMask * (weights.browInnerUp * 0.008 - weights.browDownLeft * 0.006);
      }
      if (m.rightBrowInnerMask > 0.001) {
        y += m.rightBrowInnerMask * (weights.browInnerUp * 0.008 - weights.browDownRight * 0.006);
      }
      if (m.leftBrowOuterMask > 0.001) {
        y += m.leftBrowOuterMask * (weights.browOuterUpLeft * 0.008 - weights.browDownLeft * 0.005);
      }
      if (m.rightBrowOuterMask > 0.001) {
        y += m.rightBrowOuterMask * (weights.browOuterUpRight * 0.008 - weights.browDownRight * 0.005);
      }

      // Upper & lower eyelid blinking & squints
      if (m.leftUpperLidMask > 0.001) {
        y += m.leftUpperLidMask * (-blinkL * 0.012 + wideL * 0.003);
        z += m.leftUpperLidMask * blinkL * 0.003;
      }
      if (m.rightUpperLidMask > 0.001) {
        y += m.rightUpperLidMask * (-blinkR * 0.012 + wideR * 0.003);
        z += m.rightUpperLidMask * blinkR * 0.003;
      }
      if (m.leftLowerLidMask > 0.001) {
        y += m.leftLowerLidMask * (blinkL * 0.003 + weights.eyeSquintLeft * 0.0035);
      }
      if (m.rightLowerLidMask > 0.001) {
        y += m.rightLowerLidMask * (blinkR * 0.003 + weights.eyeSquintRight * 0.0035);
      }

      // Nose sneer wings
      if (m.leftNoseWingMask > 0.001) {
        y += m.leftNoseWingMask * weights.noseSneerLeft * 0.005;
      }
      if (m.rightNoseWingMask > 0.001) {
        y += m.rightNoseWingMask * weights.noseSneerRight * 0.005;
      }

      const i3 = i * 3;
      arr[i3] = x;
      arr[i3 + 1] = y;
      arr[i3 + 2] = z;
    }

    this.posAttr.needsUpdate = true;
    // Recompute normals every 2nd frame for buttery lighting with low CPU overhead
    this.normalFrameCounter++;
    if (this.normalFrameCounter % 2 === 0) {
      this.headGeometry.computeVertexNormals();
    }
  }

  public dispose() {
    this.disposableGeometries.forEach((g) => g.dispose());
    this.disposableMaterials.forEach((m) => m.dispose());
    this.disposableTextures.forEach((t) => t.dispose());
  }
}
