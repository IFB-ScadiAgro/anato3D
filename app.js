import { FilesetResolver, PoseLandmarker, FaceLandmarker } from 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@latest';
import { MTLLoader } from 'https://cdn.jsdelivr.net/npm/three@0.160.1/examples/jsm/loaders/MTLLoader.js';
import { OBJLoader } from 'https://cdn.jsdelivr.net/npm/three@0.160.1/examples/jsm/loaders/OBJLoader.js';

const video = document.getElementById('video');
const poseCanvas = document.getElementById('poseCanvas');
const statusPill = document.getElementById('statusPill');
const startCameraBtn = document.getElementById('startCameraBtn');
const toggleCameraBtn = document.getElementById('toggleCameraBtn');
const sceneContainer = document.getElementById('sceneContainer');
const fpsBadge = document.getElementById('fpsBadge');

const toggleBrain = document.getElementById('toggleBrain');
const toggleHeart = document.getElementById('toggleHeart');
const toggleLungs = document.getElementById('toggleLungs');
const toggleLabels = document.getElementById('toggleLabels');
const toggleSkeleton = document.getElementById('toggleSkeleton');
const toggleVitalMotion = document.getElementById('toggleVitalMotion');

const labelsLayer = document.getElementById('labelsLayer');
const labelsSvg = document.getElementById('labelsSvg');

const badgeBrain = document.getElementById('badgeBrain');
const badgeHeart = document.getElementById('badgeHeart');
const badgeLungs = document.getElementById('badgeLungs');

const opacitySlider = document.getElementById('opacitySlider');
const opacityValue = document.getElementById('opacityValue');

const organCards = document.querySelectorAll('.organ-card');
const modeButtons = document.querySelectorAll('.mode-btn');
const modeHint = document.getElementById('modeHint');
const detailTitle = document.getElementById('detailTitle');
const detailDesc = document.getElementById('detailDesc');
const detailRegion = document.getElementById('detailRegion');
const detailRef = document.getElementById('detailRef');

const ctx = poseCanvas.getContext('2d');

const ORGAN_INFO = {
  brain: {
    title: 'Cérebro',
    desc: 'Principal órgão do sistema nervoso central, localizado na caixa craniana. Controla funções cognitivas, sensoriais, memória e comando motor.',
    region: 'Região: Cavidade Craniana',
    ref: 'Ancoragem: Malha Facial / Orbital 3D'
  },
  heart: {
    title: 'Coração',
    desc: 'Órgão muscular oco localizado no mediastino médio, levemente inclinado à esquerda. Responsável por bombear o sangue por todo o sistema circulatório.',
    region: 'Região: Mediastino / Caixa Torácica',
    ref: 'Ancoragem: Eixo Escapular (Ombros e Tronco)'
  },
  lungs: {
    title: 'Pulmões',
    desc: 'Órgãos esponjosos do sistema respiratório situados na cavidade torácica, protegidos pelas costelas. Realizam a hematose (troca gasosa de oxigênio e CO₂).',
    region: 'Região: Cavidade Pleural / Tórax',
    ref: 'Ancoragem: Eixo Escapular e Costal'
  }
};

const FACE_OUTLINE = [
  10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400,
  377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103,
  67, 109, 104, 71, 63, 105, 66, 107, 55, 65, 52, 53, 46
];

const FACE_GUIDE_POINTS = [1, 33, 61, 291, 199, 152, 263, 454, 234];

// Clean anatomical torso & limb connections (no crossed chest lines or noisy face-to-shoulder lines)
const BODY_POSE_CONNECTIONS = [
  [11, 12], // Collarbone / Shoulders
  [11, 13], [13, 15], // Left Arm
  [12, 14], [14, 16], // Right Arm
  [11, 23], [12, 24], // Torso sides
  [23, 24], // Pelvis / Hips
  [23, 25], [25, 27], // Left Leg
  [24, 26], [26, 28]  // Right Leg
];

const BODY_JOINT_INDICES = [11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28];

let poseLandmarker = null;
let faceLandmarker = null;
let animationFrameId = null;
let isCameraActive = false;
let isCameraPaused = false;
let lastVideoTime = -1;

let threeScene = null;
let camera = null;
let renderer = null;
let headGroup = null;
let brainMesh = null;
let torsoGroup = null;
let heartMesh = null;
let lungsMesh = null;

let headPose = {
  x: 0,
  y: 0,
  scale: 1,
  yaw: 0,
  pitch: 0,
  roll: 0,
  initialized: false
};

let torsoPose = {
  x: 0,
  y: 0,
  scale: 1,
  yaw: 0,
  pitch: 0,
  roll: 0,
  torsoRatio: 1.25,
  initialized: false
};

let smoothedPoseLandmarks = null;
let organOpacity = 1.0;

const BRAIN_MODEL_BASE_URL = './assets/brain/';
const HEART_MODEL_BASE_URL = './assets/heart/';
const LUNGS_MODEL_BASE_URL = './assets/lungs/';

const VIEW_MODES = {
  head: {
    hint: 'Aproxime o rosto da câmera para estudar o Cérebro e seus lobos com clareza.',
    allowHead: true,
    allowTorso: false,
    defaultDetail: 'brain'
  },
  torso: {
    hint: 'Enquadre o peito e os ombros para estudar o Coração e os Pulmões em detalhes.',
    allowHead: false,
    allowTorso: true,
    defaultDetail: 'lungs'
  },
  full: {
    hint: 'Afaste-se da câmera para enquadrar cabeça e tronco ao mesmo tempo.',
    allowHead: true,
    allowTorso: true,
    defaultDetail: 'brain'
  }
};

let activeViewMode = 'head';

const HEAD_Z = 0.8;
const TORSO_Z = 0.6;
const BRAIN_NORMALIZED_WIDTH = 0.844;
const LUNGS_NORMALIZED_WIDTH = 1.37;

const organToggles = {
  brain: true,
  heart: true,
  lungs: true,
  labels: true,
  skeleton: true,
  vitalMotion: true
};

const ANATOMICAL_LABELS = [
  // Cérebro (âncoras em coordenadas locais do brainMesh)
  {
    id: 'brain-frontal',
    organ: 'brain',
    title: 'Lobo Frontal',
    subtitle: 'Raciocínio, fala e decisões',
    anchor: [-0.18, 0.22, 0.28],
    side: 'left',
    color: '#38bdf8'
  },
  {
    id: 'brain-temporal',
    organ: 'brain',
    title: 'Lobo Temporal',
    subtitle: 'Audição, linguagem e memória',
    anchor: [0.30, -0.02, 0.10],
    side: 'right',
    color: '#38bdf8'
  },
  {
    id: 'brain-cerebellum',
    organ: 'brain',
    title: 'Cerebelo',
    subtitle: 'Equilíbrio e coordenação motora',
    anchor: [-0.22, -0.22, -0.14],
    side: 'left',
    color: '#38bdf8'
  },
  // Pulmões (âncoras em coordenadas locais do lungsMesh)
  {
    id: 'lungs-trachea',
    organ: 'lungs',
    title: 'Traqueia',
    subtitle: 'Conduz o ar até os brônquios',
    anchor: [0.0, 0.56, 0.08],
    side: 'left',
    color: '#fb7185'
  },
  {
    id: 'lungs-bronchi',
    organ: 'lungs',
    title: 'Brônquios',
    subtitle: 'Distribuem o ar nos pulmões',
    anchor: [-0.20, -0.02, 0.14],
    side: 'left',
    color: '#fb7185'
  },
  {
    id: 'lungs-right',
    organ: 'lungs',
    title: 'Pulmão Direito',
    subtitle: '3 lobos • Hematose (O₂/CO₂)',
    anchor: [-0.42, -0.40, 0.14],
    side: 'left',
    color: '#fb7185'
  },
  {
    id: 'lungs-left',
    organ: 'lungs',
    title: 'Pulmão Esquerdo',
    subtitle: '2 lobos • Abriga o coração',
    anchor: [0.46, -0.46, 0.14],
    side: 'right',
    color: '#fb7185'
  },
  // Coração (âncoras em coordenadas locais do heartMesh)
  {
    id: 'heart-aorta',
    organ: 'heart',
    title: 'Artéria Aorta',
    subtitle: 'Leva sangue oxigenado ao corpo',
    anchor: [0.02, 0.20, 0.10],
    side: 'right',
    color: '#f87171'
  },
  {
    id: 'heart-ventricles',
    organ: 'heart',
    title: 'Ventrículos',
    subtitle: 'Bombeiam sangue (~72 bpm)',
    anchor: [0.02, -0.06, 0.14],
    side: 'right',
    color: '#f87171'
  }
];

const labelNodes = new Map();
const tempLabelVec = new THREE.Vector3();

// Frame rate tracking
let frameCount = 0;
let lastFpsUpdate = performance.now();

function lerpWithDeadzone(current, target, alpha, deadzone = 0.002) {
  if (Math.abs(target - current) < deadzone) {
    return current;
  }
  return THREE.MathUtils.lerp(current, target, alpha);
}

function smoothHeadPose(target) {
  if (!headPose.initialized) {
    headPose.x = target.x;
    headPose.y = target.y;
    headPose.scale = target.scale;
    headPose.yaw = target.yaw;
    headPose.pitch = target.pitch;
    headPose.roll = target.roll;
    headPose.initialized = true;
    return;
  }

  headPose.x = lerpWithDeadzone(headPose.x, target.x, 0.22, 0.003);
  headPose.y = lerpWithDeadzone(headPose.y, target.y, 0.22, 0.003);
  headPose.scale = lerpWithDeadzone(headPose.scale, target.scale, 0.16, 0.004);
  headPose.yaw = lerpWithDeadzone(headPose.yaw, target.yaw, 0.15, 0.005);
  headPose.pitch = lerpWithDeadzone(headPose.pitch, target.pitch, 0.15, 0.005);
  headPose.roll = lerpWithDeadzone(headPose.roll, target.roll, 0.15, 0.005);
}

function smoothTorsoPose(target) {
  if (!torsoPose.initialized) {
    torsoPose.x = target.x;
    torsoPose.y = target.y;
    torsoPose.scale = target.scale;
    torsoPose.yaw = target.yaw;
    torsoPose.pitch = target.pitch;
    torsoPose.roll = target.roll;
    torsoPose.initialized = true;
    return;
  }

  torsoPose.x = lerpWithDeadzone(torsoPose.x, target.x, 0.18, 0.004);
  torsoPose.y = lerpWithDeadzone(torsoPose.y, target.y, 0.18, 0.004);
  torsoPose.scale = lerpWithDeadzone(torsoPose.scale, target.scale, 0.14, 0.005);
  torsoPose.yaw = lerpWithDeadzone(torsoPose.yaw, target.yaw, 0.1, 0.008);
  torsoPose.pitch = lerpWithDeadzone(torsoPose.pitch, target.pitch, 0.1, 0.008);
  torsoPose.roll = lerpWithDeadzone(torsoPose.roll, target.roll, 0.14, 0.005);
}

function isLandmarkConfident(point, minVisibility = 0.5, margin = 0.02) {
  if (!point) {
    return false;
  }
  const vis = point.visibility ?? 1;
  if (vis < minVisibility) {
    return false;
  }
  if (point.x < margin || point.x > 1 - margin || point.y < margin || point.y > 1 - margin) {
    return false;
  }
  return true;
}

function getSmoothedPoseLandmarks(rawLandmarks) {
  if (!rawLandmarks) {
    smoothedPoseLandmarks = null;
    return null;
  }

  if (!smoothedPoseLandmarks || smoothedPoseLandmarks.length !== rawLandmarks.length) {
    smoothedPoseLandmarks = rawLandmarks.map(pt => ({ ...pt }));
    return smoothedPoseLandmarks;
  }

  for (let i = 0; i < rawLandmarks.length; i++) {
    const raw = rawLandmarks[i];
    const prev = smoothedPoseLandmarks[i];
    if (!raw) {
      continue;
    }

    prev.x = lerpWithDeadzone(prev.x, raw.x, 0.35, 0.0015);
    prev.y = lerpWithDeadzone(prev.y, raw.y, 0.35, 0.0015);
    prev.z = lerpWithDeadzone(prev.z || 0, raw.z || 0, 0.2, 0.003);
    prev.visibility = THREE.MathUtils.lerp(prev.visibility ?? 1, raw.visibility ?? 1, 0.3);
  }

  return smoothedPoseLandmarks;
}

function applyMaterialOpacity(rootObject, opacity) {
  if (!rootObject) {
    return;
  }

  rootObject.traverse((child) => {
    if (!child.isMesh || !child.material) {
      return;
    }

    const materials = Array.isArray(child.material) ? child.material : [child.material];
    materials.forEach((mat) => {
      mat.transparent = opacity < 0.99;
      mat.opacity = opacity;
      mat.needsUpdate = true;
    });
  });
}

function updateAllOrganOpacities() {
  applyMaterialOpacity(brainMesh, organOpacity);
  applyMaterialOpacity(heartMesh, organOpacity);
  applyMaterialOpacity(lungsMesh, organOpacity);
  if (renderer && threeScene && camera) {
    renderer.render(threeScene, camera);
  }
}

function videoNormToStageNorm(u, v) {
  const mirroredU = 1 - u;
  const videoW = video.videoWidth || 640;
  const videoH = video.videoHeight || 480;
  const stageW = sceneContainer.clientWidth || 640;
  const stageH = sceneContainer.clientHeight || 400;

  const videoAspect = videoW / videoH;
  const stageAspect = stageW / stageH;

  let sx = mirroredU;
  let sy = v;

  if (videoAspect > stageAspect) {
    // Video is wider than stage: object-fit cover crops left/right
    const scale = videoAspect / stageAspect;
    sx = (mirroredU - 0.5) * scale + 0.5;
  } else {
    // Video is taller than stage: object-fit cover crops top/bottom
    const scale = stageAspect / videoAspect;
    sy = (v - 0.5) * scale + 0.5;
  }

  return { sx, sy };
}

function videoNormToWorld(u, v, targetZ) {
  const { sx, sy } = videoNormToStageNorm(u, v);
  const ndcX = sx * 2 - 1;
  const ndcY = 1 - sy * 2;
  const dist = camera ? camera.position.z - targetZ : 5.0;
  const fovRad = THREE.MathUtils.degToRad(camera ? camera.fov : 32);
  const halfH = dist * Math.tan(fovRad * 0.5);
  const halfW = halfH * (camera ? camera.aspect : 1.6);

  return {
    x: ndcX * halfW,
    y: ndcY * halfH,
    sx,
    sy
  };
}

function setViewMode(mode) {
  const config = VIEW_MODES[mode];
  if (!config) {
    return;
  }

  activeViewMode = mode;

  modeButtons.forEach((btn) => {
    btn.classList.toggle('active', btn.dataset.mode === mode);
  });

  if (modeHint) {
    modeHint.textContent = config.hint;
  }

  organCards.forEach((card) => {
    const organ = card.dataset.organ;
    const inMode = organ === 'brain' ? config.allowHead : config.allowTorso;
    card.classList.toggle('dimmed', !inMode);
  });

  selectOrganDetail(config.defaultDetail);

  if (!config.allowHead && headGroup) {
    headGroup.visible = false;
    headPose.initialized = false;
  }
  if (!config.allowTorso && torsoGroup) {
    torsoGroup.visible = false;
    torsoPose.initialized = false;
  }

  applyOrganToggles();
}

function applyOrganToggles() {
  const modeCfg = VIEW_MODES[activeViewMode] || VIEW_MODES.full;

  if (brainMesh) {
    brainMesh.visible = organToggles.brain && modeCfg.allowHead;
  }
  if (heartMesh) {
    heartMesh.visible = organToggles.heart && modeCfg.allowTorso;
  }
  if (lungsMesh) {
    lungsMesh.visible = organToggles.lungs && modeCfg.allowTorso;
  }
  if (headGroup && (!organToggles.brain || !modeCfg.allowHead)) {
    headGroup.visible = false;
  }
  if (torsoGroup && ((!organToggles.heart && !organToggles.lungs) || !modeCfg.allowTorso)) {
    torsoGroup.visible = false;
  }

  if (renderer && threeScene && camera) {
    renderer.render(threeScene, camera);
  }
  updateAnatomicalLabels();
}

function updateBadgeState(badgeEl, isEnabled, isTracking, isInActiveMode = true) {
  if (!badgeEl) {
    return;
  }

  badgeEl.classList.remove('tracking', 'waiting', 'hidden-organ');
  if (!isInActiveMode) {
    badgeEl.textContent = 'Outro modo';
    badgeEl.classList.add('waiting');
  } else if (!isEnabled) {
    badgeEl.textContent = 'Oculto';
    badgeEl.classList.add('hidden-organ');
  } else if (isTracking) {
    badgeEl.textContent = 'Rastreando';
    badgeEl.classList.add('tracking');
  } else {
    badgeEl.textContent = 'Fora de quadro';
    badgeEl.classList.add('waiting');
  }
}

function selectOrganDetail(organKey) {
  const info = ORGAN_INFO[organKey];
  if (!info) {
    return;
  }

  organCards.forEach((card) => {
    card.classList.toggle('active', card.dataset.organ === organKey);
  });

  if (detailTitle) detailTitle.textContent = info.title;
  if (detailDesc) detailDesc.textContent = info.desc;
  if (detailRegion) detailRegion.textContent = info.region;
  if (detailRef) detailRef.textContent = info.ref;
}

function setupUIListeners() {
  modeButtons.forEach((btn) => {
    btn.addEventListener('click', () => {
      const mode = btn.dataset.mode;
      if (mode) {
        setViewMode(mode);
      }
    });
  });

  if (toggleBrain) {
    organToggles.brain = toggleBrain.checked;
    toggleBrain.addEventListener('change', (event) => {
      organToggles.brain = event.target.checked;
      if (organToggles.brain && !VIEW_MODES[activeViewMode].allowHead) {
        setViewMode('head');
        return;
      }
      applyOrganToggles();
    });
  }

  if (toggleHeart) {
    organToggles.heart = toggleHeart.checked;
    toggleHeart.addEventListener('change', (event) => {
      organToggles.heart = event.target.checked;
      if (organToggles.heart && !VIEW_MODES[activeViewMode].allowTorso) {
        setViewMode('torso');
        return;
      }
      applyOrganToggles();
    });
  }

  if (toggleLungs) {
    organToggles.lungs = toggleLungs.checked;
    toggleLungs.addEventListener('change', (event) => {
      organToggles.lungs = event.target.checked;
      if (organToggles.lungs && !VIEW_MODES[activeViewMode].allowTorso) {
        setViewMode('torso');
        return;
      }
      applyOrganToggles();
    });
  }

  if (toggleLabels) {
    organToggles.labels = toggleLabels.checked;
    toggleLabels.addEventListener('change', (event) => {
      organToggles.labels = event.target.checked;
      if (!organToggles.labels) {
        hideAllAnatomicalLabels();
      } else {
        updateAnatomicalLabels();
      }
    });
  }

  if (toggleSkeleton) {
    organToggles.skeleton = toggleSkeleton.checked;
    toggleSkeleton.addEventListener('change', (event) => {
      organToggles.skeleton = event.target.checked;
    });
  }

  if (toggleVitalMotion) {
    organToggles.vitalMotion = toggleVitalMotion.checked;
    toggleVitalMotion.addEventListener('change', (event) => {
      organToggles.vitalMotion = event.target.checked;
      if (!organToggles.vitalMotion) {
        if (heartMesh) heartMesh.scale.setScalar(1);
        if (lungsMesh) lungsMesh.scale.set(1, 1, 1);
      }
    });
  }

  if (opacitySlider && opacityValue) {
    opacitySlider.addEventListener('input', (event) => {
      const val = Number(event.target.value);
      opacityValue.textContent = `${val}%`;
      organOpacity = val / 100;
      updateAllOrganOpacities();
    });
  }

  organCards.forEach((card) => {
    card.addEventListener('click', () => {
      const organKey = card.dataset.organ;
      if (organKey) {
        selectOrganDetail(organKey);
      }
    });
  });

  if (toggleCameraBtn) {
    toggleCameraBtn.addEventListener('click', () => {
      if (!isCameraActive) {
        return;
      }
      isCameraPaused = !isCameraPaused;
      if (isCameraPaused) {
        video.pause();
        toggleCameraBtn.textContent = 'RETOMAR CÂMERA';
        statusPill.textContent = 'Câmera pausada';
      } else {
        video.play();
        toggleCameraBtn.textContent = 'PAUSAR CÂMERA';
      }
    });
  }
}

function setupThreeScene() {
  if (threeScene) {
    return;
  }

  threeScene = new THREE.Scene();
  camera = new THREE.PerspectiveCamera(32, sceneContainer.clientWidth / sceneContainer.clientHeight, 0.1, 1000);
  camera.position.set(0, 0, 5.8);

  renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.setSize(sceneContainer.clientWidth, sceneContainer.clientHeight);
  renderer.setClearColor(0x000000, 0);
  sceneContainer.appendChild(renderer.domElement);

  const ambientLight = new THREE.AmbientLight(0xffffff, 1.65);
  const directionalLight = new THREE.DirectionalLight(0xffffff, 1.35);
  directionalLight.position.set(2, 3, 5);

  const rimLight = new THREE.DirectionalLight(0x7dd3fc, 0.5);
  rimLight.position.set(-3, -2, 2);

  threeScene.add(ambientLight);
  threeScene.add(directionalLight);
  threeScene.add(rimLight);

  headGroup = new THREE.Group();

  const brainMaterial = new THREE.MeshStandardMaterial({
    color: 0x7dd3fc,
    emissive: 0x1d4ed8,
    transparent: true,
    opacity: 0.82,
    roughness: 0.45,
    metalness: 0.2
  });

  brainMesh = new THREE.Group();
  const fallbackBrain = new THREE.Mesh(
    new THREE.SphereGeometry(0.8, 28, 28),
    brainMaterial
  );
  fallbackBrain.scale.set(0.9, 0.78, 0.72);
  brainMesh.add(fallbackBrain);
  brainMesh.position.set(0, 0, 0);

  headGroup.add(brainMesh);
  headGroup.visible = false;
  threeScene.add(headGroup);

  torsoGroup = new THREE.Group();

  const lungsMaterial = new THREE.MeshStandardMaterial({
    color: 0xfda4af,
    emissive: 0x9f1239,
    transparent: true,
    opacity: 0.82,
    roughness: 0.5,
    metalness: 0.15
  });

  lungsMesh = new THREE.Group();
  const fallbackLeftLung = new THREE.Mesh(
    new THREE.SphereGeometry(0.45, 24, 24),
    lungsMaterial
  );
  fallbackLeftLung.scale.set(0.75, 1.35, 0.65);
  fallbackLeftLung.position.set(-0.42, 0, 0);

  const fallbackRightLung = new THREE.Mesh(
    new THREE.SphereGeometry(0.45, 24, 24),
    lungsMaterial
  );
  fallbackRightLung.scale.set(0.75, 1.35, 0.65);
  fallbackRightLung.position.set(0.42, 0, 0);

  lungsMesh.add(fallbackLeftLung);
  lungsMesh.add(fallbackRightLung);
  lungsMesh.position.set(0, 0, 0);

  const heartMaterial = new THREE.MeshStandardMaterial({
    color: 0xef4444,
    emissive: 0x7f1d1d,
    transparent: true,
    opacity: 0.88,
    roughness: 0.4,
    metalness: 0.2
  });

  heartMesh = new THREE.Group();
  const fallbackHeart = new THREE.Mesh(
    new THREE.SphereGeometry(0.28, 24, 24),
    heartMaterial
  );
  fallbackHeart.scale.set(0.9, 1.15, 0.85);
  heartMesh.add(fallbackHeart);
  heartMesh.position.set(0.065, -0.125, 0.19);
  heartMesh.rotation.set(0.04, -0.08, 0.1);

  torsoGroup.add(lungsMesh);
  torsoGroup.add(heartMesh);
  torsoGroup.visible = false;

  threeScene.add(torsoGroup);

  loadBrainModel();
  loadLungsModel();
  loadHeartModel();
  applyOrganToggles();

  const syncThreeRendererSize = () => {
    if (!sceneContainer || !camera || !renderer) {
      return;
    }

    const width = sceneContainer.clientWidth;
    const height = sceneContainer.clientHeight;
    if (!width || !height) {
      return;
    }

    camera.aspect = width / height;
    camera.updateProjectionMatrix();
    renderer.setSize(width, height);
  };

  window.addEventListener('resize', syncThreeRendererSize);
  if (typeof ResizeObserver !== 'undefined' && sceneContainer) {
    const observer = new ResizeObserver(syncThreeRendererSize);
    observer.observe(sceneContainer);
  }
}

async function loadObjWithMtl(baseUrl, mtlFile, objFile, targetSize) {
  const materialsLoader = new MTLLoader();
  const objectLoader = new OBJLoader();

  materialsLoader.setPath(baseUrl);
  const materials = await materialsLoader.loadAsync(mtlFile);
  materials.preload();

  objectLoader.setMaterials(materials);
  objectLoader.setPath(baseUrl);
  const model = await objectLoader.loadAsync(objFile);
  const bounds = new THREE.Box3().setFromObject(model);
  const size = bounds.getSize(new THREE.Vector3());
  const center = bounds.getCenter(new THREE.Vector3());
  const largestDimension = Math.max(size.x, size.y, size.z) || 1;
  const modelScale = targetSize / largestDimension;

  model.position.set(-center.x * modelScale, -center.y * modelScale, -center.z * modelScale);
  model.scale.setScalar(modelScale);

  model.traverse((object) => {
    if (!object.isMesh) {
      return;
    }

    object.frustumCulled = false;

    if (object.material) {
      object.material.side = THREE.DoubleSide;
    }
  });

  return model;
}

async function loadBrainModel() {
  if (!brainMesh) {
    return;
  }

  try {
    const model = await loadObjWithMtl(
      BRAIN_MODEL_BASE_URL,
      'Meshy_AI_Human_Brain_Anatomy_0921190125_texture.mtl',
      'Meshy_AI_Human_Brain_Anatomy_0921190125_texture.obj',
      0.95
    );
    brainMesh.clear();
    brainMesh.add(model);
    applyMaterialOpacity(brainMesh, organOpacity);
    console.log('[Anato3D] Modelo OBJ do cérebro carregado com MTL e textura.');
  } catch (error) {
    console.warn('[Anato3D] Não foi possível carregar o cérebro OBJ. Usando fallback.', error);
  }
}

async function loadHeartModel() {
  if (!heartMesh) {
    return;
  }

  try {
    const model = await loadObjWithMtl(
      HEART_MODEL_BASE_URL,
      'Meshy_AI_Anatomical_Heart_0921131925_texture.mtl',
      'Meshy_AI_Anatomical_Heart_0921131925_texture.obj',
      0.56
    );
    heartMesh.clear();
    heartMesh.add(model);
    applyMaterialOpacity(heartMesh, organOpacity);
    console.log('[Anato3D] Modelo OBJ do coração carregado com MTL e textura.');
  } catch (error) {
    console.warn('[Anato3D] Não foi possível carregar o coração OBJ. Usando fallback.', error);
  }
}

async function loadLungsModel() {
  if (!lungsMesh) {
    return;
  }

  try {
    const model = await loadObjWithMtl(
      LUNGS_MODEL_BASE_URL,
      'Meshy_AI_Human_Lungs_0921185400_texture.mtl',
      'Meshy_AI_Human_Lungs_0921185400_texture.obj',
      1.50
    );
    lungsMesh.clear();
    lungsMesh.add(model);
    applyMaterialOpacity(lungsMesh, organOpacity);
    console.log('[Anato3D] Modelo OBJ dos pulmões carregado com MTL e textura.');
  } catch (error) {
    console.warn('[Anato3D] Não foi possível carregar os pulmões OBJ. Usando fallback.', error);
  }
}

function updateHeadFromFace(faceLandmarks) {
  if (!headGroup || !brainMesh) {
    return false;
  }

  const leftEye = faceLandmarks[33] || faceLandmarks[133];
  const rightEye = faceLandmarks[263] || faceLandmarks[362];
  const nose = faceLandmarks[1] || faceLandmarks[168];
  const chin = faceLandmarks[152] || faceLandmarks[14];
  const forehead = faceLandmarks[10] || faceLandmarks[151];

  if (
    !leftEye || !rightEye || !nose || !chin || !forehead ||
    forehead.y < 0.01 || nose.y < 0.02
  ) {
    headGroup.visible = false;
    headPose.initialized = false;
    return false;
  }

  // Exact world-space projection at HEAD_Z accounting for camera FOV and object-fit: cover
  const leWorld = videoNormToWorld(leftEye.x, leftEye.y, HEAD_Z);
  const reWorld = videoNormToWorld(rightEye.x, rightEye.y, HEAD_Z);
  const noseWorld = videoNormToWorld(nose.x, nose.y, HEAD_Z);
  const foreheadWorld = videoNormToWorld(forehead.x, forehead.y, HEAD_Z);
  const chinWorld = videoNormToWorld(chin.x, chin.y, HEAD_Z);

  const eyeCenterWorldX = (leWorld.x + reWorld.x) / 2;
  const eyeCenterWorldY = (leWorld.y + reWorld.y) / 2;
  const worldEyeDist = Math.max(0.08, Math.hypot(leWorld.x - reWorld.x, leWorld.y - reWorld.y));
  const worldFaceHeight = Math.max(0.15, foreheadWorld.y - chinWorld.y);

  // Place brain inside the cranial vault (forehead/top of skull, above eyes, not over the nose)
  const x = THREE.MathUtils.lerp(eyeCenterWorldX, foreheadWorld.x, 0.65);
  const y = eyeCenterWorldY + (worldEyeDist * 0.50);

  // Real anatomical brain width (~1.66x outer eye distance), snugly inside the skull at any distance
  const desiredBrainWidth = worldEyeDist * 1.66;
  const scale = THREE.MathUtils.clamp(desiredBrainWidth / BRAIN_NORMALIZED_WIDTH, 0.25, 2.2);

  // Compute exact 3D head orientation in mirrored world coordinates
  const rawYaw = (noseWorld.x - eyeCenterWorldX) / worldEyeDist;
  const targetYaw = THREE.MathUtils.clamp(rawYaw * 1.65, -1.05, 1.05);

  const expectedNoseY = eyeCenterWorldY - (worldFaceHeight * 0.30);
  const rawPitch = (expectedNoseY - noseWorld.y) / worldFaceHeight;
  const targetPitch = THREE.MathUtils.clamp(rawPitch * 1.9, -0.65, 0.65);

  // In mirrored world space, leWorld (landmark 33) is on the right (+X) and reWorld (263) on the left (-X)
  const dx = leWorld.x - reWorld.x;
  const dy = leWorld.y - reWorld.y;
  const targetRoll = THREE.MathUtils.clamp(Math.atan2(dy, Math.max(0.05, dx)), -0.85, 0.85);

  smoothHeadPose({ x, y, scale, yaw: targetYaw, pitch: targetPitch, roll: targetRoll });

  headGroup.visible = organToggles.brain && VIEW_MODES[activeViewMode].allowHead;
  headGroup.position.set(headPose.x, headPose.y, HEAD_Z);
  headGroup.rotation.set(headPose.pitch, headPose.yaw, headPose.roll);
  headGroup.scale.setScalar(headPose.scale);

  return true;
}

function updateHeadFromPose(poseLandmarks) {
  if (!headGroup || !brainMesh || !poseLandmarks) {
    return false;
  }

  const nose = poseLandmarks[0];
  const leftEye = poseLandmarks[2];
  const rightEye = poseLandmarks[5];
  const leftShoulder = poseLandmarks[11];
  const rightShoulder = poseLandmarks[12];

  // Strict confidence & frame boundary check so we don't render a "phantom" head on the neck when off-screen
  if (
    !isLandmarkConfident(nose, 0.72, 0.04) ||
    !isLandmarkConfident(leftEye, 0.72, 0.04) ||
    !isLandmarkConfident(rightEye, 0.72, 0.04)
  ) {
    headGroup.visible = false;
    headPose.initialized = false;
    return false;
  }

  const eyeDistanceNorm = Math.hypot(rightEye.x - leftEye.x, rightEye.y - leftEye.y);

  // Reject collapsed/clustered head points (which happen when head is cut off at top of camera)
  if (eyeDistanceNorm < 0.025) {
    headGroup.visible = false;
    headPose.initialized = false;
    return false;
  }

  if (leftShoulder && rightShoulder) {
    const shoulderMidY = (leftShoulder.y + rightShoulder.y) / 2;
    const shoulderWidth = Math.hypot(leftShoulder.x - rightShoulder.x, leftShoulder.y - rightShoulder.y);
    // Ensure head is anatomically well above shoulders
    if (shoulderMidY - nose.y < shoulderWidth * 0.28) {
      headGroup.visible = false;
      headPose.initialized = false;
      return false;
    }
  }

  const leWorld = videoNormToWorld(leftEye.x, leftEye.y, HEAD_Z);
  const reWorld = videoNormToWorld(rightEye.x, rightEye.y, HEAD_Z);
  const noseWorld = videoNormToWorld(nose.x, nose.y, HEAD_Z);

  const eyeCenterWorldX = (leWorld.x + reWorld.x) / 2;
  const eyeCenterWorldY = (leWorld.y + reWorld.y) / 2;
  // Pose eye landmarks (2 & 5) are pupil centers (~0.68 of outer eye distance)
  const worldPupilDist = Math.max(0.05, Math.hypot(leWorld.x - reWorld.x, leWorld.y - reWorld.y));
  const estimatedOuterEyeDist = worldPupilDist * 1.45;

  const x = eyeCenterWorldX;
  const y = eyeCenterWorldY + (estimatedOuterEyeDist * 0.50);
  const desiredBrainWidth = estimatedOuterEyeDist * 1.66;
  const scale = THREE.MathUtils.clamp(desiredBrainWidth / BRAIN_NORMALIZED_WIDTH, 0.25, 2.2);

  const rawYaw = (noseWorld.x - eyeCenterWorldX) / estimatedOuterEyeDist;
  const targetYaw = THREE.MathUtils.clamp(rawYaw * 1.5, -1.0, 1.0);

  // Pose landmark 2 is user's left eye (screen left -X), landmark 5 is user's right eye (screen right +X)
  const dx = reWorld.x - leWorld.x;
  const dy = reWorld.y - leWorld.y;
  const targetRoll = THREE.MathUtils.clamp(Math.atan2(dy, Math.max(0.04, dx)), -0.85, 0.85);

  smoothHeadPose({ x, y, scale, yaw: targetYaw, pitch: 0, roll: targetRoll });

  headGroup.visible = organToggles.brain && VIEW_MODES[activeViewMode].allowHead;
  headGroup.position.set(headPose.x, headPose.y, HEAD_Z);
  headGroup.rotation.set(headPose.pitch, headPose.yaw, headPose.roll);
  headGroup.scale.setScalar(headPose.scale);

  return true;
}

function updateTorsoFromPose(poseLandmarks) {
  if (!torsoGroup || !poseLandmarks) {
    return false;
  }

  const leftShoulder = poseLandmarks[11];
  const rightShoulder = poseLandmarks[12];
  const leftHip = poseLandmarks[23];
  const rightHip = poseLandmarks[24];

  if (!isLandmarkConfident(leftShoulder, 0.45, 0.01) || !isLandmarkConfident(rightShoulder, 0.45, 0.01)) {
    torsoGroup.visible = false;
    torsoPose.initialized = false;
    return false;
  }

  const lsWorld = videoNormToWorld(leftShoulder.x, leftShoulder.y, TORSO_Z);
  const rsWorld = videoNormToWorld(rightShoulder.x, rightShoulder.y, TORSO_Z);

  const shoulderMidWorldX = (lsWorld.x + rsWorld.x) / 2;
  const shoulderMidWorldY = (lsWorld.y + rsWorld.y) / 2;
  const worldShoulderWidth = Math.max(
    0.12,
    Math.hypot(rsWorld.x - lsWorld.x, rsWorld.y - lsWorld.y)
  );

  // Blend X slightly with hips only when clearly visible inside the frame
  const hipsConfident =
    isLandmarkConfident(leftHip, 0.6, 0.03) &&
    isLandmarkConfident(rightHip, 0.6, 0.03);

  let x = shoulderMidWorldX;
  if (hipsConfident) {
    const lhWorld = videoNormToWorld(leftHip.x, leftHip.y, TORSO_Z);
    const rhWorld = videoNormToWorld(rightHip.x, rightHip.y, TORSO_Z);
    const hipMidWorldX = (lhWorld.x + rhWorld.x) / 2;
    x = THREE.MathUtils.lerp(shoulderMidWorldX, hipMidWorldX, 0.18);
  }

  // Anatomically anchor chest center below shoulder midpoint so trachea reaches base of neck
  // and lungs stay cleanly inside the ribcage at any camera distance
  const y = shoulderMidWorldY - (worldShoulderWidth * 0.37);

  // Lungs width (~78% of shoulder-joint width) keeps them strictly inside the ribcage
  const desiredLungsWidth = worldShoulderWidth * 0.78;
  const scale = THREE.MathUtils.clamp(desiredLungsWidth / LUNGS_NORMALIZED_WIDTH, 0.25, 2.2);

  // Exact screen-space shoulder roll (rsWorld is screen right +X, lsWorld is screen left -X)
  const dx = rsWorld.x - lsWorld.x;
  const dy = rsWorld.y - lsWorld.y;
  const roll = THREE.MathUtils.clamp(Math.atan2(dy, Math.max(0.08, Math.abs(dx))), -0.45, 0.45);

  // Heavily damped Z-based yaw so uneven room lighting does not tilt the torso artificially
  const rawShoulderWidth = Math.max(0.08, Math.hypot(leftShoulder.x - rightShoulder.x, leftShoulder.y - rightShoulder.y));
  const zDiff = (rightShoulder.z || 0) - (leftShoulder.z || 0);
  const yaw = THREE.MathUtils.clamp((zDiff / rawShoulderWidth) * 0.30, -0.40, 0.40);

  smoothTorsoPose({ x, y, scale, yaw, pitch: 0, roll });

  torsoGroup.visible = (organToggles.heart || organToggles.lungs) && VIEW_MODES[activeViewMode].allowTorso;
  torsoGroup.position.set(torsoPose.x, torsoPose.y, TORSO_Z);
  torsoGroup.rotation.set(torsoPose.pitch, torsoPose.yaw, torsoPose.roll);
  torsoGroup.scale.setScalar(torsoPose.scale);

  if (heartMesh) {
    heartMesh.visible = organToggles.heart && VIEW_MODES[activeViewMode].allowTorso;
  }
  if (lungsMesh) {
    lungsMesh.visible = organToggles.lungs && VIEW_MODES[activeViewMode].allowTorso;
  }

  return true;
}

function updateVitalAnimations(timestampMs) {
  if (!organToggles.vitalMotion) {
    return;
  }

  const t = timestampMs * 0.001;

  // Realistic double-pulse heartbeat (~72 BPM)
  if (heartMesh && torsoGroup && torsoGroup.visible && organToggles.heart) {
    const cycle = (t * 1.2) % 1;
    const pulse1 = Math.exp(-Math.pow((cycle - 0.15) / 0.055, 2)) * 0.07;
    const pulse2 = Math.exp(-Math.pow((cycle - 0.30) / 0.07, 2)) * 0.045;
    const heartBeatScale = 1 + pulse1 + pulse2;
    heartMesh.scale.setScalar(heartBeatScale);
  }

  // Gentle respiratory expansion (~15 breaths/min)
  if (lungsMesh && torsoGroup && torsoGroup.visible && organToggles.lungs) {
    const breath = (Math.sin(t * 1.55) + 1) * 0.5;
    lungsMesh.scale.set(
      1 + breath * 0.038,
      1 + breath * 0.025,
      1 + breath * 0.045
    );
  }
}

async function initPoseLandmarker() {
  if (poseLandmarker) {
    return poseLandmarker;
  }

  try {
    const vision = await FilesetResolver.forVisionTasks(
      'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@latest/wasm'
    );

    poseLandmarker = await PoseLandmarker.createFromOptions(vision, {
      baseOptions: {
        modelAssetPath:
          'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task'
      },
      runningMode: 'VIDEO',
      numPoses: 1,
      minPoseDetectionConfidence: 0.55,
      minPosePresenceConfidence: 0.55,
      minTrackingConfidence: 0.55
    });

    return poseLandmarker;
  } catch (error) {
    console.error('Erro ao inicializar o MediaPipe:', error);
    throw new Error('Não foi possível carregar o detector corporal.');
  }
}

async function initFaceLandmarker() {
  if (faceLandmarker) {
    return faceLandmarker;
  }

  try {
    const vision = await FilesetResolver.forVisionTasks(
      'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@latest/wasm'
    );

    faceLandmarker = await FaceLandmarker.createFromOptions(vision, {
      baseOptions: {
        modelAssetPath:
          'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task'
      },
      runningMode: 'VIDEO',
      numFaces: 1,
      minFaceDetectionConfidence: 0.55,
      minFacePresenceConfidence: 0.55,
      minTrackingConfidence: 0.55
    });

    return faceLandmarker;
  } catch (error) {
    console.error('Erro ao inicializar o Face Landmarker:', error);
    throw new Error('Não foi possível carregar o detector facial.');
  }
}

function resizeCanvas() {
  const width = video.videoWidth || 640;
  const height = video.videoHeight || 480;

  poseCanvas.width = width;
  poseCanvas.height = height;
}

function drawSkeleton(landmarks) {
  if (!organToggles.skeleton || !landmarks) {
    return;
  }

  ctx.save();
  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';

  // Draw clean anatomical connections only when both endpoints are confident and inside frame
  for (const [startIndex, endIndex] of BODY_POSE_CONNECTIONS) {
    const start = landmarks[startIndex];
    const end = landmarks[endIndex];

    if (!isLandmarkConfident(start, 0.45, 0.015) || !isLandmarkConfident(end, 0.45, 0.015)) {
      continue;
    }

    const startX = (1 - start.x) * poseCanvas.width;
    const startY = start.y * poseCanvas.height;
    const endX = (1 - end.x) * poseCanvas.width;
    const endY = end.y * poseCanvas.height;

    const alpha = Math.min(start.visibility ?? 1, end.visibility ?? 1) * 0.55;

    ctx.lineWidth = 2.4;
    ctx.strokeStyle = `rgba(125, 211, 252, ${alpha.toFixed(2)})`;
    ctx.beginPath();
    ctx.moveTo(startX, startY);
    ctx.lineTo(endX, endY);
    ctx.stroke();
  }

  // Draw only clean body joints (excluding noisy face/finger landmarks when out of frame)
  for (const index of BODY_JOINT_INDICES) {
    const point = landmarks[index];
    if (!isLandmarkConfident(point, 0.5, 0.015)) {
      continue;
    }

    const x = (1 - point.x) * poseCanvas.width;
    const y = point.y * poseCanvas.height;

    ctx.beginPath();
    ctx.fillStyle = 'rgba(94, 234, 212, 0.25)';
    ctx.arc(x, y, 6.5, 0, Math.PI * 2);
    ctx.fill();

    ctx.beginPath();
    ctx.fillStyle = '#e2f1ff';
    ctx.arc(x, y, 3.2, 0, Math.PI * 2);
    ctx.fill();
  }

  ctx.restore();
}

function drawFaceLandmarks(faceLandmarks) {
  if (!organToggles.skeleton || !faceLandmarks || faceLandmarks.length === 0) {
    return;
  }

  const forehead = faceLandmarks[10] || faceLandmarks[151];
  const nose = faceLandmarks[1] || faceLandmarks[168];
  if (!forehead || !nose || forehead.y < 0.01 || nose.y < 0.02) {
    return;
  }

  ctx.save();
  ctx.lineWidth = 1.8;
  ctx.strokeStyle = 'rgba(52, 211, 153, 0.65)';
  ctx.fillStyle = 'rgba(220, 252, 231, 0.85)';
  ctx.lineJoin = 'round';
  ctx.lineCap = 'round';

  const outline = FACE_OUTLINE.map(index => faceLandmarks[index]).filter(Boolean);
  if (outline.length > 1) {
    ctx.beginPath();
    outline.forEach((point, index) => {
      const x = (1 - point.x) * poseCanvas.width;
      const y = point.y * poseCanvas.height;
      if (index === 0) {
        ctx.moveTo(x, y);
      } else {
        ctx.lineTo(x, y);
      }
    });
    ctx.closePath();
    ctx.stroke();
  }

  for (const index of FACE_GUIDE_POINTS) {
    const point = faceLandmarks[index];
    if (!point) {
      continue;
    }

    const x = (1 - point.x) * poseCanvas.width;
    const y = point.y * poseCanvas.height;

    ctx.beginPath();
    ctx.arc(x, y, 2.5, 0, Math.PI * 2);
    ctx.fill();
  }

  ctx.restore();
}

function updateStatus(isDetected) {
  if (isDetected) {
    statusPill.textContent = 'Corpo detectado';
    statusPill.classList.remove('not-detected');
    statusPill.classList.add('detected');
    return;
  }

  statusPill.textContent = 'Corpo não detectado';
  statusPill.classList.remove('detected');
  statusPill.classList.add('not-detected');
}

function updateFpsCounter(now) {
  frameCount++;
  if (now - lastFpsUpdate >= 600) {
    const fps = Math.round((frameCount * 1000) / (now - lastFpsUpdate));
    if (fpsBadge) {
      fpsBadge.textContent = `${fps} FPS • 3D ATIVO`;
    }
    frameCount = 0;
    lastFpsUpdate = now;
  }
}

function processFrame() {
  if (!video || video.readyState < 2 || isCameraPaused) {
    return;
  }

  const now = performance.now();
  updateFpsCounter(now);

  // Only run MediaPipe inference when the video frame has updated
  if (video.currentTime !== lastVideoTime) {
    lastVideoTime = video.currentTime;
    ctx.clearRect(0, 0, poseCanvas.width, poseCanvas.height);

    const modeCfg = VIEW_MODES[activeViewMode] || VIEW_MODES.full;

    let rawPoseLandmarks = null;
    let faceLandmarks = null;

    if (poseLandmarker && (modeCfg.allowTorso || activeViewMode === 'full')) {
      const poseResult = poseLandmarker.detectForVideo(video, now);
      if (poseResult.landmarks && poseResult.landmarks.length > 0) {
        rawPoseLandmarks = poseResult.landmarks[0];
      }
    }

    if (faceLandmarker && modeCfg.allowHead) {
      const faceResult = faceLandmarker.detectForVideo(video, now + 0.1);
      if (faceResult.faceLandmarks && faceResult.faceLandmarks.length > 0) {
        faceLandmarks = faceResult.faceLandmarks[0];
      }
    }

    const poseLandmarks = getSmoothedPoseLandmarks(rawPoseLandmarks);

    let headDetected = false;
    let torsoDetected = false;

    if (modeCfg.allowTorso && poseLandmarks) {
      drawSkeleton(poseLandmarks);
      torsoDetected = updateTorsoFromPose(poseLandmarks);
    } else if (torsoGroup) {
      torsoGroup.visible = false;
      torsoPose.initialized = false;
    }

    if (modeCfg.allowHead) {
      if (faceLandmarks) {
        drawFaceLandmarks(faceLandmarks);
        headDetected = updateHeadFromFace(faceLandmarks);
      } else if (poseLandmarks) {
        headDetected = updateHeadFromPose(poseLandmarks);
      } else if (headGroup) {
        headGroup.visible = false;
        headPose.initialized = false;
      }
    } else if (headGroup) {
      headGroup.visible = false;
      headPose.initialized = false;
    }

    updateBadgeState(badgeBrain, organToggles.brain, headDetected, modeCfg.allowHead);
    updateBadgeState(badgeHeart, organToggles.heart, torsoDetected, modeCfg.allowTorso);
    updateBadgeState(badgeLungs, organToggles.lungs, torsoDetected, modeCfg.allowTorso);

    if (headDetected || torsoDetected) {
      const detectedParts = [];
      if (headDetected) {
        const normalizedYaw = Math.abs(headPose.yaw);
        const orientationLabel = normalizedYaw < 0.3
          ? 'frontal'
          : normalizedYaw < 1.0
            ? 'lateral'
            : 'girando';
        detectedParts.push(`Cabeça (${orientationLabel})`);
      }
      if (torsoDetected) {
        detectedParts.push('Tórax (Coração e Pulmões)');
      }

      statusPill.textContent = `Rastreando: ${detectedParts.join(' + ')}`;
      statusPill.classList.remove('not-detected');
      statusPill.classList.add('detected');
    } else if (poseLandmarks) {
      updateStatus(true);
    } else {
      statusPill.textContent = modeCfg.allowHead && !modeCfg.allowTorso
        ? 'Posicione o rosto em frente à câmera'
        : !modeCfg.allowHead && modeCfg.allowTorso
          ? 'Enquadre o tórax e os ombros na câmera'
          : 'Corpo não detectado';
      statusPill.classList.remove('detected');
      statusPill.classList.add('not-detected');
    }
  }

  updateVitalAnimations(now);

  if (renderer && threeScene && camera) {
    renderer.render(threeScene, camera);
  }

  updateAnatomicalLabels();
}

function setupAnatomicalLabels() {
  if (!labelsLayer || !labelsSvg || labelNodes.size > 0) {
    return;
  }

  const svgNS = 'http://www.w3.org/2000/svg';

  ANATOMICAL_LABELS.forEach((item) => {
    const el = document.createElement('div');
    el.className = `ar-label ar-label--${item.organ}`;
    el.innerHTML = `<span class="ar-label-title">${item.title}</span><span class="ar-label-sub">${item.subtitle}</span>`;
    labelsLayer.appendChild(el);

    const line = document.createElementNS(svgNS, 'polyline');
    line.setAttribute('fill', 'none');
    line.setAttribute('stroke', item.color);
    line.setAttribute('stroke-width', '1.6');
    line.setAttribute('stroke-opacity', '0.82');
    line.setAttribute('stroke-linecap', 'round');
    line.setAttribute('stroke-linejoin', 'round');
    line.style.display = 'none';
    labelsSvg.appendChild(line);

    const halo = document.createElementNS(svgNS, 'circle');
    halo.setAttribute('r', '5.5');
    halo.setAttribute('fill', item.color);
    halo.setAttribute('fill-opacity', '0.28');
    halo.style.display = 'none';
    labelsSvg.appendChild(halo);

    const dot = document.createElementNS(svgNS, 'circle');
    dot.setAttribute('r', '2.8');
    dot.setAttribute('fill', '#f8fafc');
    dot.setAttribute('stroke', item.color);
    dot.setAttribute('stroke-width', '1.5');
    dot.style.display = 'none';
    labelsSvg.appendChild(dot);

    labelNodes.set(item.id, { item, el, line, halo, dot });
  });
}

function hideAllAnatomicalLabels() {
  labelNodes.forEach(({ el, line, halo, dot }) => {
    el.classList.remove('visible');
    line.style.display = 'none';
    halo.style.display = 'none';
    dot.style.display = 'none';
  });
}

function resolveLabelColumnCollisions(items, minGap, minY, maxY) {
  if (items.length === 0) {
    return;
  }

  items.sort((a, b) => a.labelY - b.labelY);

  // Forward pass: push overlapping labels down
  for (let i = 0; i < items.length; i++) {
    if (i === 0) {
      items[i].labelY = Math.max(minY, items[i].labelY);
    } else {
      const prevBottom = items[i - 1].labelY + minGap;
      if (items[i].labelY < prevBottom) {
        items[i].labelY = prevBottom;
      }
    }
  }

  // Backward pass: clamp to bottom edge and push up if needed
  const last = items[items.length - 1];
  if (last.labelY > maxY) {
    last.labelY = maxY;
    for (let i = items.length - 2; i >= 0; i--) {
      const nextTop = items[i + 1].labelY - minGap;
      if (items[i].labelY > nextTop) {
        items[i].labelY = nextTop;
      }
    }
    if (items[0].labelY < minY) {
      items[0].labelY = minY;
    }
  }
}

function updateAnatomicalLabels() {
  if (!labelsLayer || !labelsSvg || !threeScene || !camera || labelNodes.size === 0) {
    return;
  }

  if (!organToggles.labels) {
    hideAllAnatomicalLabels();
    return;
  }

  const stageW = sceneContainer.clientWidth;
  const stageH = sceneContainer.clientHeight;
  if (!stageW || !stageH) {
    return;
  }

  threeScene.updateMatrixWorld(true);

  const leftColumn = [];
  const rightColumn = [];

  const modeCfg = VIEW_MODES[activeViewMode] || VIEW_MODES.full;

  labelNodes.forEach(({ item, el, line, halo, dot }) => {
    let mesh = null;
    let isVisible = false;

    if (item.organ === 'brain') {
      mesh = brainMesh;
      isVisible = Boolean(headGroup && headGroup.visible && organToggles.brain && modeCfg.allowHead);
    } else if (item.organ === 'heart') {
      mesh = heartMesh;
      isVisible = Boolean(torsoGroup && torsoGroup.visible && organToggles.heart && modeCfg.allowTorso);
    } else if (item.organ === 'lungs') {
      mesh = lungsMesh;
      isVisible = Boolean(torsoGroup && torsoGroup.visible && organToggles.lungs && modeCfg.allowTorso);
    }

    if (!isVisible || !mesh) {
      el.classList.remove('visible');
      line.style.display = 'none';
      halo.style.display = 'none';
      dot.style.display = 'none';
      return;
    }

    tempLabelVec.set(item.anchor[0], item.anchor[1], item.anchor[2]);
    mesh.localToWorld(tempLabelVec);
    tempLabelVec.project(camera);

    const ax = (tempLabelVec.x * 0.5 + 0.5) * stageW;
    const ay = (-tempLabelVec.y * 0.5 + 0.5) * stageH;

    // Hide if outside camera frustum or clipped outside video stage
    if (tempLabelVec.z > 1 || ax < 14 || ax > stageW - 14 || ay < 14 || ay > stageH - 14) {
      el.classList.remove('visible');
      line.style.display = 'none';
      halo.style.display = 'none';
      dot.style.display = 'none';
      return;
    }

    const boxW = el.offsetWidth || 168;
    const boxH = el.offsetHeight || 38;
    const entry = {
      item,
      el,
      line,
      halo,
      dot,
      ax,
      ay,
      boxW,
      boxH,
      labelY: ay
    };

    if (item.side === 'left') {
      leftColumn.push(entry);
    } else {
      rightColumn.push(entry);
    }
  });

  const isCompactMobile = stageW < 520;
  const minY = isCompactMobile ? 38 : 56; // Keep clear of top HUD tags
  const maxY = stageH - (isCompactMobile ? 22 : 34);
  const minGap = isCompactMobile ? 28 : 48;

  resolveLabelColumnCollisions(leftColumn, minGap, minY, maxY);
  resolveLabelColumnCollisions(rightColumn, minGap, minY, maxY);

  const renderColumn = (column, isLeft) => {
    column.forEach((entry) => {
      const { el, line, halo, dot, ax, ay, boxW, boxH, labelY } = entry;
      const margin = isCompactMobile ? 8 : 12;
      const horizontalReach = isCompactMobile
        ? Math.max(36, stageW * 0.14)
        : Math.min(135, Math.max(72, stageW * 0.16));

      let boxX;
      let edgeX;
      let elbowX;

      if (isCompactMobile) {
        if (isLeft) {
          boxX = margin;
          edgeX = boxX + boxW;
          elbowX = Math.min(ax - 8, edgeX + 10);
        } else {
          boxX = Math.max(margin, stageW - boxW - margin);
          edgeX = boxX;
          elbowX = Math.max(ax + 8, edgeX - 10);
        }
      } else if (isLeft) {
        boxX = THREE.MathUtils.clamp(ax - horizontalReach - boxW, margin, Math.max(margin, ax - boxW - 22));
        edgeX = boxX + boxW;
        elbowX = Math.min(ax - 12, edgeX + 16);
      } else {
        boxX = THREE.MathUtils.clamp(ax + horizontalReach, Math.min(stageW - boxW - margin, ax + 22), stageW - boxW - margin);
        edgeX = boxX;
        elbowX = Math.max(ax + 12, edgeX - 16);
      }

      const boxTop = labelY - boxH / 2;

      el.style.transform = `translate3d(${boxX.toFixed(1)}px, ${boxTop.toFixed(1)}px, 0)`;
      el.classList.add('visible');

      line.setAttribute(
        'points',
        `${ax.toFixed(1)},${ay.toFixed(1)} ${elbowX.toFixed(1)},${labelY.toFixed(1)} ${edgeX.toFixed(1)},${labelY.toFixed(1)}`
      );
      line.style.display = '';

      halo.setAttribute('cx', ax.toFixed(1));
      halo.setAttribute('cy', ay.toFixed(1));
      halo.style.display = '';

      dot.setAttribute('cx', ax.toFixed(1));
      dot.setAttribute('cy', ay.toFixed(1));
      dot.style.display = '';
    });
  };

  renderColumn(leftColumn, true);
  renderColumn(rightColumn, false);
}

function startDetectionLoop() {
  if (animationFrameId) {
    cancelAnimationFrame(animationFrameId);
  }

  const loop = () => {
    processFrame();
    animationFrameId = requestAnimationFrame(loop);
  };

  animationFrameId = requestAnimationFrame(loop);
}

async function startCamera() {
  console.log('[Anato3D] Iniciando câmera...');

  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    console.error('[Anato3D] getUserMedia indisponível no navegador.');
    updateStatus(false);
    statusPill.textContent = 'Seu navegador não suporta acesso à câmera.';
    startCameraBtn.disabled = false;
    startCameraBtn.textContent = 'INICIAR CÂMERA';
    return;
  }

  startCameraBtn.disabled = true;
  startCameraBtn.textContent = 'SOLICITANDO PERMISSÃO...';
  statusPill.textContent = 'Solicitando acesso à câmera...';
  statusPill.classList.remove('detected');
  statusPill.classList.add('not-detected');

  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      video: {
        facingMode: 'user'
      },
      audio: false
    });

    console.log('[Anato3D] Stream da câmera obtida.', stream.getVideoTracks().length);

    video.srcObject = stream;
    video.muted = true;
    video.playsInline = true;

    video.onloadedmetadata = async () => {
      console.log('[Anato3D] metadata do vídeo carregada.');
      resizeCanvas();

      try {
        await video.play();
        console.log('[Anato3D] Reprodução do vídeo iniciada.');
      } catch (playError) {
        console.warn('[Anato3D] Não foi possível iniciar a reprodução do vídeo:', playError);
      }

      try {
        await Promise.all([initPoseLandmarker(), initFaceLandmarker()]);
        if (toggleCameraBtn) {
          toggleCameraBtn.classList.remove('hidden');
        }
        startDetectionLoop();
      } catch (poseError) {
        console.error('[Anato3D] Erro ao iniciar a detecção corporal ou facial:', poseError);
        statusPill.textContent = 'Câmera ativada, mas a detecção corporal não pôde iniciar.';
      }
    };

    isCameraActive = true;
    startCameraBtn.textContent = 'CÂMERA ATIVA';
  } catch (error) {
    console.error('[Anato3D] Erro ao acessar a câmera:', error);
    updateStatus(false);
    statusPill.textContent = 'Não foi possível iniciar a câmera. Permita o acesso e tente novamente.';
    startCameraBtn.disabled = false;
    startCameraBtn.textContent = 'INICIAR CÂMERA';
  }
}

startCameraBtn.addEventListener('click', () => {
  startCamera();
});
setupUIListeners();
setupAnatomicalLabels();
setupThreeScene();
setViewMode('head');
updateStatus(false);
