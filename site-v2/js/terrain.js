// Hero background: a procedurally generated, region-blended height field
// drawn as glowing topographic contours — a nod to WorldClaw's H(x).
import * as THREE from "./vendor/three.module.js";

// Keep colors in sRGB end to end so the canvas matches the CSS background.
THREE.ColorManagement.enabled = false;

const NOISE = /* glsl */ `
vec3 permute(vec3 x){return mod(((x*34.0)+1.0)*x,289.0);}
float snoise(vec2 v){
  const vec4 C=vec4(0.211324865405187,0.366025403784439,-0.577350269189626,0.024390243902439);
  vec2 i=floor(v+dot(v,C.yy));
  vec2 x0=v-i+dot(i,C.xx);
  vec2 i1=(x0.x>x0.y)?vec2(1.0,0.0):vec2(0.0,1.0);
  vec4 x12=x0.xyxy+C.xxzz;
  x12.xy-=i1;
  i=mod(i,289.0);
  vec3 p=permute(permute(i.y+vec3(0.0,i1.y,1.0))+i.x+vec3(0.0,i1.x,1.0));
  vec3 m=max(0.5-vec3(dot(x0,x0),dot(x12.xy,x12.xy),dot(x12.zw,x12.zw)),0.0);
  m=m*m; m=m*m;
  vec3 x=2.0*fract(p*C.www)-1.0;
  vec3 h=abs(x)-0.5;
  vec3 ox=floor(x+0.5);
  vec3 a0=x-ox;
  m*=1.79284291400159-0.85373472095314*(a0*a0+h*h);
  vec3 g;
  g.x=a0.x*x0.x+h.x*x0.y;
  g.yz=a0.yz*x12.xz+h.yz*x12.yw;
  return 130.0*dot(m,g);
}
float fbm(vec2 p){
  float a=0.5, s=0.0;
  for(int i=0;i<5;i++){ s+=a*snoise(p); p=p*2.03+vec2(17.1,9.2); a*=0.5; }
  return s;
}
float ridge(vec2 p){
  float a=0.5, s=0.0;
  for(int i=0;i<4;i++){ float n=1.0-abs(snoise(p)); s+=a*n*n; p=p*2.1+vec2(3.7,1.3); a*=0.5; }
  return s;
}
`;

const vertexShader = /* glsl */ `
uniform float uTime;
varying float vH;
varying float vRegion;
varying vec3 vWorld;
${NOISE}
void main(){
  vec3 pos = position;
  vec2 q = vec2(pos.x, pos.z - uTime*1.1);
  // soft region weight — two biomes blended along an irregular boundary
  float region = smoothstep(-0.35, 0.35, snoise(q*0.035 + 4.0));
  float plains = fbm(q*0.07)*1.6;
  float peaks  = ridge(q*0.05)*5.2 - 1.2;
  float h = mix(plains, peaks, region);
  // a central valley keeps the foreground readable
  float valley = smoothstep(1.5, 13.0, abs(pos.x));
  h *= 0.25 + 0.75*valley;
  pos.y = h;
  vH = h; vRegion = region;
  vec4 world = modelMatrix * vec4(pos,1.0);
  vWorld = world.xyz;
  gl_Position = projectionMatrix * viewMatrix * world;
}
`;

const fragmentShader = /* glsl */ `
uniform vec3 uAccent;
uniform vec3 uAccent2;
uniform vec3 uBg;
uniform float uTime;
varying float vH;
varying float vRegion;
varying vec3 vWorld;
void main(){
  // faceted normal for subtle relief lighting
  vec3 n = normalize(cross(dFdx(vWorld), dFdy(vWorld)));
  float light = clamp(dot(n, normalize(vec3(-0.4,0.9,0.3))), 0.0, 1.0);

  // topographic contour lines
  float k = 1.55;
  float hv = vH*k;
  float d = abs(fract(hv-0.5)-0.5)/fwidth(hv);
  float line = 1.0 - min(d, 1.0);
  float major = 1.0 - min(abs(fract(hv/5.0-0.5)-0.5)/fwidth(hv/5.0), 1.0);

  // faint survey grid on the ground plane
  vec2 g = vec2(vWorld.x, vWorld.z + uTime*1.1) * 0.5;
  vec2 gd = abs(fract(g-0.5)-0.5)/fwidth(g);
  float grid = 1.0 - min(min(gd.x, gd.y), 1.0);

  vec3 tint = mix(uAccent2, uAccent, vRegion);
  vec3 col = uBg + vec3(0.018) + tint*0.05*light;
  col += tint * line * (0.5 + 0.5*smoothstep(-1.0, 4.0, vH));
  col += tint * major * 0.7;
  col += vec3(1.0) * grid * 0.035;

  // fog into the page background
  float dist = length(vWorld - cameraPosition);
  float fog = smoothstep(16.0, 58.0, dist);
  col = mix(col, uBg, fog);
  gl_FragColor = vec4(col, 1.0);
}
`;

export function createTerrain(canvas, { reduced = false } = {}) {
  let renderer;
  try {
    renderer = new THREE.WebGLRenderer({ canvas, antialias: true, powerPreference: "high-performance" });
  } catch (e) {
    return null;
  }
  const bg = new THREE.Color("#05060a");
  renderer.setClearColor(bg, 1);

  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(42, 1, 0.1, 200);

  const geo = new THREE.PlaneGeometry(96, 70, 200, 150);
  geo.rotateX(-Math.PI / 2);
  geo.translate(0, 0, -18);

  const uniforms = {
    uTime: { value: 0 },
    uAccent: { value: new THREE.Color("#85dbb1") },
    uAccent2: { value: new THREE.Color("#b2e6e1") },
    uBg: { value: bg },
  };
  const mat = new THREE.ShaderMaterial({ uniforms, vertexShader, fragmentShader, extensions: { derivatives: true } });
  scene.add(new THREE.Mesh(geo, mat));

  const target = { a: new THREE.Color("#85dbb1"), b: new THREE.Color("#b2e6e1") };
  const mouse = { x: 0, y: 0, sx: 0, sy: 0 };
  let lift = 0;
  let running = true;
  let visible = true;
  let last = performance.now();

  function resize() {
    const w = canvas.clientWidth || window.innerWidth;
    const h = canvas.clientHeight || window.innerHeight;
    // keep the drawing buffer around ~1.6M pixels regardless of screen size
    const budget = Math.sqrt(1.6e6 / Math.max(1, w * h));
    renderer.setPixelRatio(Math.max(0.6, Math.min(window.devicePixelRatio || 1, 1.25, budget)));
    renderer.setSize(w, h, false);
    camera.aspect = w / h;
    camera.fov = w < 700 ? 58 : 42;
    camera.updateProjectionMatrix();
  }
  resize();
  window.addEventListener("resize", resize);

  window.addEventListener("pointermove", (e) => {
    mouse.x = (e.clientX / window.innerWidth) * 2 - 1;
    mouse.y = (e.clientY / window.innerHeight) * 2 - 1;
  }, { passive: true });

  new IntersectionObserver(([entry]) => {
    visible = entry.isIntersecting;
    if (visible && running) loop(performance.now());
  }).observe(canvas);

  let raf = 0;
  function frame(now) {
    const dt = Math.min((now - last) / 1000, 0.05);
    last = now;
    if (!reduced) uniforms.uTime.value += dt;
    mouse.sx += (mouse.x - mouse.sx) * 0.04;
    mouse.sy += (mouse.y - mouse.sy) * 0.04;
    uniforms.uAccent.value.lerp(target.a, 0.035);
    uniforms.uAccent2.value.lerp(target.b, 0.035);

    camera.position.set(mouse.sx * 1.6, 6.2 + lift * 9 - mouse.sy * 0.6, 14 - lift * 4);
    camera.lookAt(mouse.sx * 0.6, 0.6 - lift * 2, -10);
    renderer.render(scene, camera);
  }
  function loop(now) {
    cancelAnimationFrame(raf);
    const tick = (t) => {
      if (!visible || !running) return;
      frame(t);
      raf = requestAnimationFrame(tick);
    };
    last = now;
    raf = requestAnimationFrame(tick);
  }
  frame(performance.now());
  loop(performance.now());

  return {
    setAccent(a, b) {
      target.a.set(a);
      target.b.set(b);
    },
    setLift(v) {
      lift = v;
    },
    pause() { running = false; },
    resume() { if (!running) { running = true; loop(performance.now()); } },
  };
}
