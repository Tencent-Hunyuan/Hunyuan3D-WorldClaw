import { initExhibitPlayers, initHomeGallery } from "./home-gallery.js?v=4c0b2d9cf44f";
import { createPointerEffects } from "./pointer-fx.js";
import {
  RIFT_STYLES, SCENES, CHANNELS, TRACKS, BIBTEX, ATTRIBUTIONS,
  sceneVideo, scenePoster, sceneLayout, sceneViews,
} from "./data.js?v=73daa85dc3e6";

/* ───────────────────────── helpers ───────────────────────── */
const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => [...r.querySelectorAll(s)];
const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
const lerp = (a, b, t) => a + (b - a) * t;
const pad = (n) => String(n).padStart(2, "0");
const motionPreference = matchMedia("(prefers-reduced-motion: reduce)");
const reduced = motionPreference.matches;
const finePointer = matchMedia("(hover: hover) and (pointer: fine)").matches;
const gsap = window.gsap;
const ST = window.ScrollTrigger;
const hasGSAP = !!(gsap && ST);
if (hasGSAP) gsap.registerPlugin(ST);

const pointerEffects = createPointerEffects($(".cursor"), particleSprite);

const esc = (s) => s.replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

const ICONS = {
  classic: '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="m12 2 5 7h-3l5 7H5l5-7H7l5-7ZM12 16v5"/></svg>',
  lunar: '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M8 4h8M9 6h6M9 18h6M12 18v4"/><rect x="4.5" y="6" width="15" height="11" rx="5"/><ellipse cx="12" cy="11.5" rx="3.5" ry="5.5"/></svg>',
  halloween: '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M2 8c3 1 5 2 7 5l1-4 2 2 2-2 1 4c2-3 4-4 7-5-1 2-1 4 0 6-3-1-5 0-5 3-2-1-4 0-5 3-1-3-3-4-5-3 0-3-2-4-5-3 1-2 1-4 0-6Z"/></svg>',
  christmas: '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M12 2v20M3.3 7l17.4 10M20.7 7 3.3 17M9 4l3 3 3-3M9 20l3-3 3 3M4 10l4-1-1-4M20 14l-4 1 1 4M7 19l1-4-4-1M17 5l-1 4 4 1"/></svg>',
  arrow: '<svg viewBox="0 0 24 24"><path d="M5 12h14M13 6l6 6-6 6"/></svg>',
};

/* ───────────────────────── scrolling (native) ───────────────────────── */
function scrollToTarget(target) {
  const el = typeof target === "string" ? document.querySelector(target) : target;
  if (!el) return;
  const inset = parseFloat(getComputedStyle(el).scrollMarginTop) || 24;
  const top = el.id === "top" ? 0 : el.getBoundingClientRect().top + window.scrollY - inset;
  window.scrollTo({ top, behavior: reduced ? "auto" : "smooth" });
}
document.addEventListener("click", (e) => {
  if (e.defaultPrevented || e.metaKey || e.ctrlKey || e.shiftKey || e.altKey) return;
  const a = e.target.closest('a[href^="#"]');
  if (!a) return;
  const id = a.getAttribute("href");
  if (id.length < 2) return;
  const el = document.querySelector(id);
  if (!el) return;
  e.preventDefault();
  closeMenu();
  scrollToTarget(el);
  history.replaceState(null, "", id);
});
function lockScroll(lock) {
  document.documentElement.style.overflow = lock ? "hidden" : "";
  overlayOpen = lock;
  syncStyleTimer();
}

/* ───────────────────────── text splitting ───────────────────────── */
function splitWords(root) {
  const walk = (node) => {
    [...node.childNodes].forEach((child) => {
      if (child.nodeType === 3) {
        const parts = child.textContent.split(/(\s+)/);
        const frag = document.createDocumentFragment();
        parts.forEach((p) => {
          if (!p) return;
          if (/^\s+$/.test(p)) { frag.appendChild(document.createTextNode(" ")); return; }
          const mask = document.createElement("span");
          mask.className = "split-mask";
          const w = document.createElement("span");
          w.className = "split-word";
          w.textContent = p;
          mask.appendChild(w);
          frag.appendChild(mask);
        });
        child.replaceWith(frag);
      } else if (child.nodeType === 1 && child.tagName === "EM") {
        const mask = document.createElement("span");
        mask.className = "split-mask";
        child.classList.add("split-word");
        child.replaceWith(mask);
        mask.appendChild(child);
      } else if (child.nodeType === 1) walk(child);
    });
  };
  walk(root);
  return $$(".split-word", root);
}
function splitChars(el) {
  const text = el.textContent;
  el.textContent = "";
  return [...text].map((ch) => {
    const mask = document.createElement("span");
    mask.className = "split-mask";
    const c = document.createElement("span");
    c.className = "split-char";
    c.textContent = ch;
    mask.appendChild(c);
    el.appendChild(mask);
    return c;
  });
}
// gradient-text words inside <em> need their own clip
const emStyle = document.createElement("style");
emStyle.textContent = `.split-mask{padding-right:.08em;margin-right:-.08em}`;
document.head.appendChild(emStyle);

const heroChars = $$("[data-split-chars]").flatMap(splitChars);
const headingWordSets = $$("[data-split-words]").map((el) => ({ el, words: splitWords(el) }));

/* ───────────────────────── hero: Summoner’s Rift ───────────────────────── */
const hero = $("[data-hero]");
const stack = $("[data-world-stack]");
const switchEl = $("[data-style-switch]");
const noteEl = $("[data-style-note]");
const detailButton = $("[data-rift-detail]");
const detailThumb = $("[data-detail-thumb]", detailButton);
const firstStyleImage = $("img.is-active", stack);
const styleImages = new Map([[0, Promise.resolve(firstStyleImage)]]);
const STYLE_MS = 7000;
let styleIndex = 0;
let requestedIndex = 0;
let introDone = false;
let heroVisible = false;
let overlayOpen = false;
let terrain = null;

const indicator = document.createElement("span");
indicator.className = "style-indicator";
indicator.setAttribute("aria-hidden", "true");
indicator.innerHTML = "<i></i>";
switchEl.appendChild(indicator);
// Use the progress bar itself as the clock so pauses preserve the remaining time.
const styleClock = indicator.firstElementChild.animate({
  transform: ["scaleX(0)", "scaleX(1)"],
  // Five soft pulses per style, on the same timeline as the linear fill.
  opacity: Array.from({ length: 11 }, (_, step) => step % 2 ? 1 : 0.42),
}, { duration: STYLE_MS, fill: "forwards" });
styleClock.cancel();
styleClock.onfinish = () => selectStyle((styleIndex + 1) % RIFT_STYLES.length);

const styleButtons = RIFT_STYLES.map((style, index) => {
  const button = document.createElement("button");
  button.type = "button";
  button.className = "style-chip";
  button.dataset.style = style.id;
  button.setAttribute("aria-label", style.name);
  button.innerHTML = `${ICONS[style.id]}<span>${style.shortName || style.name}</span>`;
  button.addEventListener("click", () => selectStyle(index, true));
  switchEl.appendChild(button);
  return button;
});
switchEl.addEventListener("keydown", (event) => {
  const from = styleButtons.indexOf(event.target);
  if (from < 0) return;
  const count = styleButtons.length;
  const keys = { ArrowRight: (from + 1) % count, ArrowLeft: (from + count - 1) % count, Home: 0, End: count - 1 };
  if (!(event.key in keys)) return;
  event.preventDefault();
  const index = keys[event.key];
  styleButtons[index].focus();
  selectStyle(index, true);
});

function styleImage(index) {
  if (!styleImages.has(index)) {
    const style = RIFT_STYLES[index];
    const img = new Image();
    img.alt = "";
    img.decoding = "async";
    img.setAttribute("aria-hidden", "true");
    const loaded = new Promise((resolve, reject) => {
      img.onload = resolve;
      img.onerror = reject;
    });
    const thumb = new Image();
    thumb.src = style.detail.thumbnail;
    img.src = style.image;
    const ready = Promise.all([loaded, thumb.decode?.()]).then(async () => {
      if (img.decode) await img.decode();
      stack.appendChild(img);
      return img;
    }).catch((error) => {
      styleImages.delete(index);
      throw error;
    });
    styleImages.set(index, ready);
  }
  return styleImages.get(index);
}

function renderStyle(index, activeImage) {
  const style = RIFT_STYLES[index];
  styleIndex = index;
  hero.dataset.style = style.id;
  // Wait for the incoming layer to have an initial style before crossfading.
  void activeImage.offsetWidth;
  for (const img of stack.querySelectorAll("img")) {
    const active = img === activeImage;
    img.classList.toggle("is-active", active);
    img.setAttribute("aria-hidden", String(!active));
    img.alt = active ? style.alt : "";
  }
  styleButtons.forEach((button, i) => {
    button.classList.toggle("is-active", i === index);
    button.setAttribute("aria-pressed", String(i === index));
    button.tabIndex = i === index ? 0 : -1;
  });
  indicator.style.setProperty("--i", index);
  noteEl.textContent = style.description;
  detailButton.setAttribute("aria-label", style.detail.label);
  detailThumb.src = style.detail.thumbnail;
  hero.style.setProperty("--accent", style.accent);
  hero.style.setProperty("--accent-2", style.accent2);
  terrain?.setAccent(style.accent, style.accent2);
  particles?.setStyle(style.id);
  pointerEffects.setStyle(style);
}

async function selectStyle(index, manual = false) {
  requestedIndex = index;
  styleClock.cancel();
  if (index === styleIndex) return syncStyleTimer();
  try {
    const image = await styleImage(index);
    if (index !== requestedIndex) return;
    renderStyle(index, image);
  } catch {
    if (index !== requestedIndex) return;
    requestedIndex = styleIndex;
    if (manual) toast(`Couldn’t load ${RIFT_STYLES[index].name}. Select it to retry.`);
  }
  syncStyleTimer();
}

function syncStyleTimer() {
  const paused = !introDone || !heroVisible || document.hidden || overlayOpen || motionPreference.matches
    || requestedIndex !== styleIndex || switchEl.querySelector(":focus-visible")
    || (finePointer && detailButton.matches(":hover"));
  if (paused) {
    if (styleClock.playState === "running") styleClock.pause();
    return;
  }
  if (styleClock.playState === "idle") {
    // Decode ahead of time. A failed preload is retried when the style is selected.
    styleImage((styleIndex + 1) % RIFT_STYLES.length).catch(() => {});
  }
  styleClock.play();
}
switchEl.addEventListener("focusin", syncStyleTimer);
switchEl.addEventListener("focusout", () => queueMicrotask(syncStyleTimer));
detailButton.addEventListener("pointerenter", syncStyleTimer);
detailButton.addEventListener("pointerleave", syncStyleTimer);

$("[data-rift-gallery]").addEventListener("click", (event) => {
  event.currentTarget.focus({ preventScroll: true });
  openLightbox(RIFT_STYLES.map((style) => ({
    type: "image", src: style.image, title: style.name, sub: "Summoner’s Rift",
    caption: style.description, alt: style.alt, rift: true, zoom: true,
  })), styleIndex);
});

detailButton.addEventListener("click", () => {
  const { name, detail } = RIFT_STYLES[styleIndex];
  detailButton.focus({ preventScroll: true });
  openLightbox([{
    type: "image", src: detail.image, title: detail.title, sub: name,
    alt: detail.alt, caption: detail.alt, zoom: true,
  }]);
});

/* Small reusable canvas sprites keep the atmosphere light on mobile. */
function particleSprite(style, tint) {
  const sprite = document.createElement("canvas");
  sprite.width = sprite.height = 48;
  const ctx = sprite.getContext("2d");
  ctx.translate(24, 24);
  const glow = ctx.createRadialGradient(0, 0, 0, 0, 0, 20);
  glow.addColorStop(0, tint + "b0");
  glow.addColorStop(0.35, tint + "65");
  glow.addColorStop(1, tint + "00");
  ctx.fillStyle = glow;
  ctx.fillRect(-20, -20, 40, 40);
  ctx.fillStyle = tint;
  ctx.strokeStyle = tint;
  if (style === "lunar") {
    ctx.fillStyle = "#dc563d";
    ctx.beginPath();
    ctx.ellipse(0, 0, 7.5, 9, 0, 0, 2 * Math.PI);
    ctx.fill();
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.ellipse(0, 0, 3.6, 8.2, 0, 0, 2 * Math.PI);
    ctx.moveTo(0, 8);
    ctx.lineTo(0, 14);
    ctx.stroke();
    ctx.fillStyle = tint;
    ctx.fillRect(-4, -9, 8, 2);
    ctx.fillRect(-4, 7, 8, 2);
  } else if (style === "halloween") {
    ctx.beginPath();
    ctx.moveTo(0, 6);
    ctx.bezierCurveTo(-12, 3, -4, -7, 2, -13);
    ctx.bezierCurveTo(-1, -2, 8, -4, 5, 3);
    ctx.quadraticCurveTo(4, 6, 0, 6);
    ctx.fill();
    ctx.fillStyle = "#fff1cd";
    ctx.beginPath();
    ctx.ellipse(0.5, 2.5, 2, 3.5, 0.3, 0, Math.PI * 2);
    ctx.fill();
  } else if (style === "christmas") {
    ctx.lineWidth = 1.6;
    ctx.lineCap = "round";
    for (let i = 0; i < 6; i++) {
      ctx.beginPath();
      ctx.moveTo(0, 0);
      ctx.lineTo(0, -10);
      ctx.moveTo(-3, -7);
      ctx.lineTo(0, -4);
      ctx.lineTo(3, -7);
      ctx.stroke();
      ctx.rotate(Math.PI / 3);
    }
  } else {
    ctx.fillStyle = "#f4ffcd";
    ctx.beginPath();
    ctx.arc(0, 0, 3.5, 0, 2 * Math.PI);
    ctx.fill();
  }
  return sprite;
}

function createParticles(canvas) {
  const ctx = canvas.getContext("2d");
  if (!ctx) return null;
  const colors = {
    classic: ["#a5f8ab", "#d4eb77"],
    lunar: ["#ffca72", "#ffe298"],
    halloween: ["#bd78ff", "#ff994e"],
    christmas: ["#f3fbff", "#b3e7ff"],
  };
  let style = "classic";
  let sprites = [];
  let particles = [];
  let width = 0, height = 0;
  let frame = 0, last = 0, time = 0;
  const spawn = (initial) => ({
    x: Math.random() * width,
    y: initial ? Math.random() * height : style === "christmas" ? -15 : height + 15,
    phase: Math.random() * 2 * Math.PI,
    speed: 0.55 + Math.random() * 0.9,
    size: (style === "classic" ? 11 : 19) * (0.65 + Math.random() * 0.68),
    sprite: Math.floor(Math.random() * sprites.length),
  });
  function resize() {
    width = canvas.clientWidth;
    height = canvas.clientHeight;
    const dpr = Math.min(window.devicePixelRatio || 1, 1.5);
    canvas.width = Math.round(width * dpr);
    canvas.height = Math.round(height * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    particles = Array.from({ length: clamp(Math.round(width * height / 12500), 12, 40) }, () => spawn(true));
  }
  new ResizeObserver(resize).observe(canvas);
  function draw(now) {
    const dt = Math.min((now - last) / 1000, 0.05);
    last = now;
    time += dt;
    ctx.clearRect(0, 0, width, height);
    for (const p of particles) {
      const phase = time * p.speed + p.phase;
      p.x += (Math.sin(phase * 0.8) * 8 + (style === "christmas" ? 5 : 0)) * dt;
      p.y += (style === "christmas" ? 20 : style === "classic" ? -5 : -13) * p.speed * dt;
      ctx.save();
      ctx.translate(p.x, p.y);
      ctx.rotate(style === "christmas" ? phase * 0.4 : Math.sin(phase) * 0.15);
      ctx.globalAlpha = (style === "classic" ? 0.57 : 0.70) + Math.sin(phase * 1.5) * 0.22;
      ctx.drawImage(sprites[p.sprite], -p.size / 2, -p.size / 2, p.size, p.size);
      ctx.restore();
      if (p.y < -20 || p.y > height + 20 || p.x < -20 || p.x > width + 20) Object.assign(p, spawn(false));
    }
    frame = requestAnimationFrame(draw);
  }
  return {
    setStyle(id) {
      style = id;
      sprites = colors[id].map((color) => particleSprite(id, color));
      resize();
    },
    run(on) {
      if (on && !frame) {
        last = performance.now();
        frame = requestAnimationFrame(draw);
      } else if (!on && frame) {
        cancelAnimationFrame(frame);
        frame = 0;
        ctx.clearRect(0, 0, width, height);
      }
    },
  };
}

const particles = createParticles($("[data-particles]"));
renderStyle(0, firstStyleImage);
function syncHeroMotion() {
  const on = heroVisible && !document.hidden && !motionPreference.matches;
  particles?.run(on);
  if (on) terrain?.resume();
  else terrain?.pause();
  syncStyleTimer();
}
new IntersectionObserver(([entry]) => {
  heroVisible = entry.isIntersecting;
  syncHeroMotion();
}).observe(hero);
document.addEventListener("visibilitychange", syncHeroMotion);
motionPreference.addEventListener("change", syncHeroMotion);

// The image and style picker work independently of the optional WebGL backdrop.
if (!reduced) import("./terrain.js?v=d918da60ac6b")
  .then(({ createTerrain }) => {
    terrain = createTerrain($("[data-terrain]"), { reduced });
    const style = RIFT_STYLES[styleIndex];
    terrain?.setAccent(style.accent, style.accent2);
    syncHeroMotion();
  }).catch(() => {});

// Subtle parallax follows the pointer over the floating map.
const tilt = $("[data-tilt]");
const riftStage = $(".rift-stage");
const tiltState = { x: 0, y: 0, tx: 0, ty: 0 };
if (tilt && finePointer && !reduced) {
  let tiltRunning = false;
  const tiltLoop = () => {
    tiltState.x = lerp(tiltState.x, tiltState.tx, 0.08);
    tiltState.y = lerp(tiltState.y, tiltState.ty, 0.08);
    tilt.style.transform = `rotateX(${(-tiltState.y * 2).toFixed(2)}deg) rotateY(${(tiltState.x * 2).toFixed(2)}deg)`;
    if (Math.abs(tiltState.x - tiltState.tx) + Math.abs(tiltState.y - tiltState.ty) > 0.002) requestAnimationFrame(tiltLoop);
    else tiltRunning = false;
  };
  const kickTilt = () => { if (!tiltRunning) { tiltRunning = true; requestAnimationFrame(tiltLoop); } };
  riftStage.addEventListener("pointermove", (e) => {
    if (motionPreference.matches || !heroVisible) return;
    const r = riftStage.getBoundingClientRect();
    tiltState.tx = ((e.clientX - r.left) / r.width - 0.5) * 2;
    tiltState.ty = ((e.clientY - r.top) / r.height - 0.5) * 2;
    kickTilt();
  }, { passive: true });
  riftStage.addEventListener("pointerleave", () => { tiltState.tx = 0; tiltState.ty = 0; kickTilt(); });
}

/* ───────────────────────── intro ───────────────────────── */
function heroIntro() {
  document.body.classList.add("hero-ready");
  if (!hasGSAP || reduced) return;
  const tl = gsap.timeline({ defaults: { ease: "expo.out" } });
  tl.from(heroChars, { yPercent: 118, rotate: 6, duration: 1.5, stagger: 0.045, clearProps: "transform,translate,rotate,scale" }, 0.05)
    .from("[data-hero-world]", { y: 80, scale: 0.86, opacity: 0, duration: 1.8 }, 0.2)
    .from("[data-hero-in]", { y: 28, opacity: 0, duration: 1.2, stagger: 0.08 }, 0.45)
    .from(".nav", { yPercent: -80, opacity: 0, duration: 1.2, clearProps: "transform,opacity" }, 0.5);
}

requestAnimationFrame(() => {
  introDone = true;
  heroIntro();
  syncStyleTimer();
  if (hasGSAP) ST.refresh();
});

/* ───────────────────────── nav ───────────────────────── */
const nav = $("[data-nav]");
const progress = $("[data-progress]");
const navLinks = $$(".nav-links a[data-section]");
const navPill = $(".nav-pill");
let lastY = 0;
function syncHeroFade() {
  if (motionPreference.matches) {
    hero.style.removeProperty("opacity");
    return;
  }
  const bounds = hero.getBoundingClientRect();
  const visibleFraction = bounds.bottom / Math.min(bounds.height, window.innerHeight);
  // Fade as the last two thirds of the hero scroll out of view.
  const t = clamp((visibleFraction - 0.08) / 0.58, 0, 1);
  hero.style.opacity = t * t * (3 - 2 * t);
}
window.addEventListener("resize", syncHeroFade);
motionPreference.addEventListener("change", syncHeroFade);
syncHeroFade();

function onScroll(y) {
  syncHeroFade();
  const max = document.documentElement.scrollHeight - window.innerHeight;
  nav.classList.toggle("is-scrolled", y > 40);
  const goingDown = y > lastY + 4;
  const goingUp = y < lastY - 4;
  if (goingDown && y > window.innerHeight * 0.9 && !menuOpen) nav.classList.add("is-hidden");
  if (goingUp) nav.classList.remove("is-hidden");
  lastY = y;
  progress.style.transform = `scaleX(${max > 0 ? y / max : 0})`;
  updateActiveSection();
}
let scrollQueued = false;
window.addEventListener("scroll", () => {
  if (scrollQueued) return;
  scrollQueued = true;
  requestAnimationFrame(() => { scrollQueued = false; onScroll(window.scrollY); });
}, { passive: true });

function movePill(a) {
  if (!a) { navPill.style.opacity = "0"; return; }
  const pr = a.parentElement.getBoundingClientRect();
  const r = a.getBoundingClientRect();
  navPill.style.opacity = "1";
  navPill.style.width = r.width + "px";
  navPill.style.transform = `translateX(${r.left - pr.left}px)`;
}
const trackedSections = ["results", "abstract", "method", "conclusion", "citation"].map((id) => document.getElementById(id));
let currentSection = "";
function updateActiveSection() {
  const probe = window.innerHeight * 0.4;
  const hit = trackedSections.find((sec) => { const r = sec.getBoundingClientRect(); return r.top <= probe && r.bottom > probe; });
  const id = hit ? hit.id : "";
  if (id === currentSection) return;
  currentSection = id;
  navLinks.forEach((a) => a.classList.toggle("is-active", a.dataset.section === id));
  movePill(navLinks.find((a) => a.dataset.section === id));
}
window.addEventListener("resize", () => movePill($(".nav-links a.is-active")));

// mobile menu
const burger = $("[data-burger]");
const menu = $("[data-menu]");
let menuOpen = false;
function closeMenu() {
  if (!menuOpen) return;
  menuOpen = false;
  menu.classList.remove("is-open");
  menu.setAttribute("aria-hidden", "true");
  burger.setAttribute("aria-expanded", "false");
  lockScroll(false);
}
burger.addEventListener("click", () => {
  menuOpen = !menuOpen;
  menu.classList.toggle("is-open", menuOpen);
  menu.setAttribute("aria-hidden", menuOpen ? "false" : "true");
  burger.setAttribute("aria-expanded", menuOpen ? "true" : "false");
  lockScroll(menuOpen);
});

/* ───────────────────────── reveal on scroll ───────────────────────── */
const revealObserver = new IntersectionObserver((entries) => {
  entries.forEach((e) => {
    if (!e.isIntersecting) return;
    e.target.classList.add("is-in");
    revealObserver.unobserve(e.target);
  });
}, { rootMargin: "0px 0px -8% 0px", threshold: 0.08 });
function observeReveals(scope = document) {
  $$(".reveal-up:not(.is-in)", scope).forEach((el) => {
    const sibs = [...el.parentElement.children].filter((c) => c.classList.contains("reveal-up"));
    el.style.setProperty("--d", `${Math.min(sibs.indexOf(el), 6) * 0.08}s`);
    revealObserver.observe(el);
  });
}

// headings: words rise out of masks
if (hasGSAP && !reduced) {
  headingWordSets.forEach(({ el, words }) => {
    gsap.from(words, {
      yPercent: 110, rotate: 3, duration: 1.3, ease: "expo.out", stagger: 0.06, clearProps: "transform,translate,rotate,scale",
      scrollTrigger: { trigger: el, start: "top 88%", once: true },
    });
  });
}

/* ───────────────────────── teaser ───────────────────────── */
const teaserFrame = $("[data-teaser-frame]");
const teaserVideo = $("[data-teaser-video]");
const tToggle = $("[data-teaser-toggle]");
const tSeek = $("[data-teaser-seek]");
const tFill = $("[data-teaser-fill]");
const tCur = $("[data-teaser-cur]");
const tDur = $("[data-teaser-dur]");
const tSound = $("[data-teaser-sound]");
const fmt = (s) => (Number.isFinite(s) ? `${Math.floor(s / 60)}:${pad(Math.floor(s % 60))}` : "0:00");
let teaserUserPaused = false;
const syncPlayState = () => {
  const playing = !teaserVideo.paused;
  teaserFrame.classList.toggle("is-playing", playing);
  tToggle.setAttribute("aria-label", playing ? "Pause the full demo" : "Play the full demo");
  pointerEffects.setLabel(teaserFrame, playing ? "Pause" : "Play");
};
teaserVideo.addEventListener("play", syncPlayState);
teaserVideo.addEventListener("pause", syncPlayState);
const syncTeaserDuration = () => { tDur.textContent = fmt(teaserVideo.duration); };
teaserVideo.addEventListener("loadedmetadata", syncTeaserDuration);
if (teaserVideo.readyState >= 1) syncTeaserDuration();
teaserVideo.addEventListener("timeupdate", () => {
  const p = teaserVideo.duration ? teaserVideo.currentTime / teaserVideo.duration : 0;
  tFill.style.transform = `scaleX(${p})`;
  if (document.activeElement !== tSeek) tSeek.value = Math.round(p * 1000);
  tCur.textContent = fmt(teaserVideo.currentTime);
});
tSeek.addEventListener("input", () => {
  if (!teaserVideo.duration) return;
  teaserVideo.currentTime = (tSeek.value / 1000) * teaserVideo.duration;
  tFill.style.transform = `scaleX(${tSeek.value / 1000})`;
});
const toggleTeaser = () => {
  if (teaserVideo.paused) { teaserUserPaused = false; teaserVideo.play().catch(() => {}); }
  else { teaserUserPaused = true; teaserVideo.pause(); }
};
tToggle.addEventListener("click", (e) => { e.stopPropagation(); toggleTeaser(); });
teaserFrame.addEventListener("click", (e) => { if (!e.target.closest(".teaser-controls")) toggleTeaser(); });
tSound.addEventListener("click", (e) => {
  e.stopPropagation();
  teaserVideo.muted = !teaserVideo.muted;
  teaserFrame.classList.toggle("is-unmuted", !teaserVideo.muted);
  tSound.setAttribute("aria-label", teaserVideo.muted ? "Unmute" : "Mute");
});
$("[data-teaser-full]").addEventListener("click", (e) => {
  e.stopPropagation();
  openLightbox([{ type: "video", src: teaserVideo.currentSrc || teaserVideo.src, poster: teaserVideo.poster, title: "WorldClaw 2.0", sub: "Full demo", start: teaserVideo.currentTime, controls: true }], 0);
  teaserVideo.pause();
});
new IntersectionObserver(([e]) => {
  if (e.isIntersecting) {
    if (!teaserUserPaused && !reduced && !navigator.connection?.saveData) teaserVideo.play().catch(() => {});
  } else teaserVideo.pause();
}, { threshold: 0.35 }).observe(teaserFrame);

if (hasGSAP) {
  const mm = gsap.matchMedia();
  mm.add("(min-width: 861px) and (prefers-reduced-motion: no-preference)", () => {
    gsap.set("[data-teaser-pin]", { height: "min(100svh, 56.25vw)" });
    gsap.fromTo(teaserFrame,
      { "--inset-scale": 1, "--cr": "18px", "--co": 0 },
      { "--inset-scale": 0, "--cr": "0px", "--co": 1, ease: "none",
        scrollTrigger: { trigger: "[data-teaser-pin]", start: "center center", end: "+=70%", scrub: true, pin: true } });
  });
}

/* ───────────────────────── results ───────────────────────── */
const results = $("[data-results]");
const rail = $("[data-rail]");
const vScreen = $("[data-viewer-screen]");
const vBase = $("[data-v-base]");
const vTop = $("[data-v-top]");
const vLabel = $("[data-v-label]");
const vScan = $(".viewer-scan");
const channelsEl = $("[data-channels]");
const viewsEl = $("[data-views]");
const promptEl = $("[data-scene-prompt]");
const playbackButton = $("[data-v-play]");
const divider = $("[data-v-handle]");
const layoutImg = $("[data-scene-layout]");
let sceneIndex = 0;
let channelId = "rgb";
let viewerVisible = false;
let playbackWanted = !reduced;
$("[data-scene-total]").textContent = pad(SCENES.length);

const cards = SCENES.map((s, i) => {
  const b = document.createElement("button");
  b.type = "button";
  b.className = "world-card";
  b.setAttribute("role", "option");
  b.id = `result-option-${s.id}`;
  b.tabIndex = -1;
  b.style.setProperty("--c", s.accent);
  b.innerHTML = `
    <div class="world-card-thumb"><img src="${sceneLayout(s)}" alt="" width="300" height="220" loading="lazy" decoding="async" draggable="false"/></div>
    <h3>${s.name}</h3>
    <p>${s.type}</p>
    <span class="world-card-bar"></span>`;
  b.addEventListener("click", () => { if (!railDrag.moved) setScene(i, true); });
  rail.appendChild(b);
  return b;
});

// drag-to-scroll for mouse users
const railDrag = { down: false, x: 0, left: 0, moved: false };
rail.addEventListener("pointerdown", (e) => {
  if (e.pointerType !== "mouse" || e.button !== 0) return;
  railDrag.down = true; railDrag.moved = false; railDrag.x = e.clientX; railDrag.left = rail.scrollLeft;
});
window.addEventListener("pointermove", (e) => {
  if (!railDrag.down) return;
  const dx = e.clientX - railDrag.x;
  if (Math.abs(dx) > 5 && !railDrag.moved) { railDrag.moved = true; rail.classList.add("is-dragging"); }
  if (railDrag.moved) rail.scrollLeft = railDrag.left - dx;
});
window.addEventListener("pointerup", () => {
  if (!railDrag.down) return;
  railDrag.down = false;
  rail.classList.remove("is-dragging");
  setTimeout(() => (railDrag.moved = false), 0);
});
rail.addEventListener("keydown", (e) => {
  if (e.key === "ArrowRight") { e.preventDefault(); setScene((sceneIndex + 1) % SCENES.length, true); }
  if (e.key === "ArrowLeft") { e.preventDefault(); setScene((sceneIndex + SCENES.length - 1) % SCENES.length, true); }
  if (e.key === "Home") { e.preventDefault(); setScene(0, true); }
  if (e.key === "End") { e.preventDefault(); setScene(SCENES.length - 1, true); }
});
$("[data-rail-prev]").addEventListener("click", () => setScene((sceneIndex + SCENES.length - 1) % SCENES.length, true));
$("[data-rail-next]").addEventListener("click", () => setScene((sceneIndex + 1) % SCENES.length, true));

function centerCard(i) {
  const c = cards[i];
  const target = c.offsetLeft - rail.clientWidth / 2 + c.clientWidth / 2;
  rail.scrollTo({ left: target, behavior: reduced ? "auto" : "smooth" });
}

const channelBtns = CHANNELS.map((ch) => {
  const b = document.createElement("button");
  b.type = "button";
  b.className = "channel";
  b.setAttribute("aria-pressed", "false");
  b.innerHTML = `<span class="channel-swatch ${ch.id}"></span><span><b>${ch.label}</b><small>${ch.detail}</small></span>`;
  b.addEventListener("click", () => setChannel(ch.id));
  channelsEl.appendChild(b);
  return b;
});

function playViewer() {
  playbackButton.classList.toggle("is-paused", !playbackWanted);
  playbackButton.setAttribute("aria-label", playbackWanted ? "Pause camera pan" : "Play camera pan");
  if (!viewerVisible || !playbackWanted) {
    vBase.pause();
    vTop.pause();
    return;
  }
  vBase.play().catch(() => {});
  if (channelId !== "rgb") vTop.play().catch(() => {});
}
playbackButton.addEventListener("click", () => {
  playbackWanted = !playbackWanted;
  playViewer();
});
function syncTop() {
  if (channelId === "rgb" || vTop.readyState < 2) return;
  if (!vTop.seeking && Math.abs(vTop.currentTime - vBase.currentTime) > 0.06) vTop.currentTime = vBase.currentTime;
}
vBase.addEventListener("timeupdate", syncTop);
vBase.addEventListener("seeked", syncTop);
vTop.addEventListener("loadeddata", () => { syncTop(); playViewer(); });
vBase.addEventListener("loadeddata", playViewer);

function setChannel(id) {
  channelId = id;
  const s = SCENES[sceneIndex];
  channelBtns.forEach((b, k) => {
    const on = CHANNELS[k].id === id;
    b.classList.toggle("is-active", on);
    b.setAttribute("aria-pressed", String(on));
  });
  const single = id === "rgb";
  vScreen.classList.toggle("is-single", single);
  if (!single) {
    vLabel.textContent = CHANNELS.find((c) => c.id === id).label;
    const src = sceneVideo(s, id);
    if (!vTop.src.endsWith(src)) {
      vTop.preload = viewerVisible ? "auto" : "none";
      vTop.poster = scenePoster(s, id);
      vTop.src = src;
      vTop.load();
    }
  } else {
    vTop.pause();
  }
  pointerEffects.setLabel(vScreen, single ? "" : "Drag");
  playViewer();
}

function openSceneGallery(index) {
  const s = SCENES[sceneIndex];
  const views = sceneViews(s);
  const images = [
    { type: "image", src: sceneLayout(s), title: s.name, sub: "Global view", alt: `Full view of ${s.name}`, zoom: true },
    ...views.map((v) => ({
      type: "image", src: v.src, title: s.name, sub: v.track.label,
      caption: v.label, alt: v.alt, zoom: true,
    })),
  ];
  openLightbox(images, index);
}

function renderViews(s) {
  const views = sceneViews(s);
  viewsEl.innerHTML = TRACKS.map((track) => `
    <section class="views-row" data-track="${track.id}" aria-labelledby="views-${track.id}">
      <div class="views-label"><h4 id="views-${track.id}">${track.label}</h4><span>${track.detail}</span></div>
      ${views.filter((view) => view.track === track).map((view) => `
        <button class="view-tile" type="button" data-view="${views.indexOf(view) + 1}" data-cursor="View" aria-label="Enlarge ${esc(view.alt)}">
          <img src="${view.src}" alt="" width="640" height="480" loading="lazy" decoding="async"/>
          <span>${esc(view.label)}</span>
        </button>`).join("")}
    </section>`).join("");
}

viewsEl.addEventListener("click", (event) => {
  const tile = event.target.closest("[data-view]");
  if (tile) openSceneGallery(Number(tile.dataset.view));
});

function setScene(i, user = false) {
  sceneIndex = i;
  const s = SCENES[i];
  results.style.setProperty("--scene", s.accent);
  cards.forEach((c, k) => { c.classList.toggle("is-active", k === i); c.setAttribute("aria-selected", k === i ? "true" : "false"); });
  rail.setAttribute("aria-activedescendant", cards[i].id);
  if (user) centerCard(i);
  $("[data-scene-index]").textContent = pad(i + 1);
  $("[data-scene-num]").textContent = `${pad(i + 1)} / ${pad(SCENES.length)}`;
  $("[data-scene-type]").textContent = s.type;
  const nameEl = $("[data-scene-name]");
  nameEl.textContent = s.name;
  if (hasGSAP && !reduced && user) gsap.fromTo(nameEl, { y: 18, opacity: 0 }, { y: 0, opacity: 1, duration: 0.8, ease: "expo.out" });
  promptEl.textContent = s.prompt;
  layoutImg.src = sceneLayout(s);
  layoutImg.alt = `Full view of ${s.name}`;
  layoutImg.parentElement.setAttribute("aria-label", `Enlarge the global view of ${s.name}`);

  vBase.poster = scenePoster(s, "rgb");
  vBase.src = sceneVideo(s, "rgb");
  vBase.load();
  vTop.pause();
  vTop.removeAttribute("src");
  vTop.removeAttribute("poster");
  vTop.load();
  setChannel(channelId);
  renderViews(s);

  vScan.classList.remove("is-on");
  void vScan.offsetWidth;
  vScan.classList.add("is-on");
}

// split comparison handle
let split = 50;
const setSplit = (value) => {
  split = clamp(value, 0, 100);
  vScreen.style.setProperty("--split", split + "%");
  divider.setAttribute("aria-valuenow", String(Math.round(split)));
};
const splitFromEvent = (e) => {
  const r = vScreen.getBoundingClientRect();
  setSplit(((e.clientX - r.left) / r.width) * 100);
};
let splitting = false;
vScreen.addEventListener("pointerdown", (e) => {
  if (channelId === "rgb" || e.target.closest("button")) return;
  splitting = true;
  vScreen.setPointerCapture(e.pointerId);
  splitFromEvent(e);
});
vScreen.addEventListener("pointermove", (e) => { if (splitting) splitFromEvent(e); });
vScreen.addEventListener("pointerup", () => (splitting = false));
vScreen.addEventListener("pointercancel", () => (splitting = false));
divider.addEventListener("keydown", (e) => {
  const next = { ArrowLeft: split - 4, ArrowRight: split + 4, Home: 0, End: 100 };
  if (!(e.key in next)) return;
  e.preventDefault();
  setSplit(next[e.key]);
});
new IntersectionObserver(([e]) => {
  viewerVisible = e.isIntersecting;
  playViewer();
}, { threshold: 0.2 }).observe(vScreen);

$("[data-v-expand]").addEventListener("click", () => {
  const s = SCENES[sceneIndex];
  const start = vBase.currentTime;
  openLightbox(CHANNELS.map((ch) => ({ type: "video", src: sceneVideo(s, ch.id), poster: scenePoster(s, ch.id), title: s.name, sub: `${ch.label} channel`, caption: ch.detail, start })),
    CHANNELS.findIndex((c) => c.id === channelId));
});
$("[data-scene-layout-wrap]").addEventListener("click", () => openSceneGallery(0));

setScene(0);

/* ───────────────────────── result galleries ───────────────────────── */
initExhibitPlayers($$(".home-exhibits .home-screen video"));
const homeSection = $("#embodied-ai");
initHomeGallery(homeSection, openLightbox);

/* ───────────────────────── method ───────────────────────── */
const methodFlow = $(".method-flow");
const methodLinks = $$("a.flow-node", methodFlow);
const methodPanels = methodLinks.map((link) => document.getElementById(link.hash.slice(1)));

function selectMethodStep(selected) {
  methodLinks.forEach((link, index) => {
    if (link === selected) link.setAttribute("aria-current", "step");
    else link.removeAttribute("aria-current");
    methodPanels[index].hidden = link !== selected;
  });
}

function restoreMethodStep() {
  const linked = methodLinks.find((link) => link.hash === location.hash);
  selectMethodStep(linked || methodLinks[0]);
  if (linked) {
    methodFlow.scrollLeft += linked.getBoundingClientRect().left - methodFlow.getBoundingClientRect().left - 4;
  }
}

methodFlow.addEventListener("click", (event) => {
  const link = event.target.closest("a.flow-node");
  if (!link || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
  event.preventDefault();
  selectMethodStep(link);
  history.replaceState(null, "", link.hash);
});
methodFlow.closest(".method-layout").classList.add("has-selection");
restoreMethodStep();
window.addEventListener("hashchange", restoreMethodStep);
const initialHash = location.hash;
const linkedStep = methodLinks.some((link) => link.hash === initialHash);
const initialTarget = linkedStep ? methodFlow : [homeSection, $("#home-systems"), $("#robot-decisions"), $("#single-image-scenes"), $("#method")].find((el) => "#" + el.id === initialHash);
if (initialTarget) {
  // Wait for the media and fonts above these sections to settle before aligning deep links.
  window.addEventListener("load", async () => {
    await document.fonts.ready;
    requestAnimationFrame(() => {
      if (location.hash !== initialHash) return;
      if (linkedStep) restoreMethodStep();
      initialTarget.scrollIntoView({ block: "start", behavior: "instant" });
    });
  }, { once: true });
}

/* ───────────────────────── citation ───────────────────────── */
$("[data-bib]").innerHTML = esc(BIBTEX)
  .replace(/^@(\w+)\{([^,]+),/m, '<span class="t-at">@$1</span>{<span class="t-id">$2</span>,')
  .replace(/^(\s+)(\w+)=\{(.*)\}(,?)$/gm, '$1<span class="t-key">$2</span>={<span class="t-val">$3</span>}$4');

const copyBtn = $("[data-copy]");
copyBtn.addEventListener("click", async () => {
  let ok = false;
  try {
    if (navigator.clipboard?.writeText) { await navigator.clipboard.writeText(BIBTEX); ok = true; }
  } catch (e) { /* fall back */ }
  if (!ok) {
    const ta = document.createElement("textarea");
    ta.value = BIBTEX; ta.setAttribute("readonly", ""); ta.style.position = "fixed"; ta.style.opacity = "0";
    document.body.appendChild(ta); ta.select();
    try { ok = document.execCommand("copy"); } catch (e) { ok = false; }
    ta.remove();
  }
  const msg = ok ? "BibTeX entry copied to the clipboard." : "Clipboard access was blocked. Select the text above to copy it.";
  $("[data-copy-status]").textContent = msg;
  toast(ok ? "BibTeX copied ✓" : "Copy blocked — select manually");
  if (ok) {
    copyBtn.classList.add("is-copied");
    $("[data-copy-label]").textContent = "Copied";
    setTimeout(() => { copyBtn.classList.remove("is-copied"); $("[data-copy-label]").textContent = "Copy"; }, 2200);
  }
});

let toastTimer = 0;
function toast(text) {
  const t = $("[data-toast]");
  t.textContent = text;
  t.classList.add("is-on");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => t.classList.remove("is-on"), 2200);
}

/* ───────────────────────── attributions ───────────────────────── */
const attr = $("[data-attr]");
$("[data-attr-list]").innerHTML = ATTRIBUTIONS.map((a) => `<li><a href="${a.url}" target="_blank" rel="noopener noreferrer">${esc(a.title)}</a><span>by ${esc(a.author)}</span></li>`).join("");
let attrReturn = null;
$("[data-attr-open]").addEventListener("click", (e) => {
  attrReturn = e.currentTarget;
  attr.hidden = false;
  lockScroll(true);
  $("[data-attr-close].icon-btn", attr).focus();
});
const closeAttr = () => { attr.hidden = true; lockScroll(false); attrReturn && attrReturn.focus(); };
$$("[data-attr-close]", attr).forEach((b) => b.addEventListener("click", closeAttr));

/* ───────────────────────── lightbox ───────────────────────── */
const lb = $("[data-lightbox]");
const lbStage = $("[data-lb-stage]");
const lbTitle = $("[data-lb-title]");
const lbSub = $("[data-lb-sub]");
const lbCount = $("[data-lb-count]");
const lbCaption = $("[data-lb-caption]");
const lbPrev = $("[data-lb-prev]");
const lbNext = $("[data-lb-next]");
let lbItems = [];
let lbIndex = 0;
let lbReturn = null;

function renderLightbox() {
  const it = lbItems[lbIndex];
  $("video", lbStage)?.pause();
  lbStage.innerHTML = "";
  lbStage.className = "lightbox-stage";
  lbStage.classList.toggle("is-rift", !!it.rift);
  lbStage.classList.toggle("is-zoomable", !!it.zoom);
  if (it.type === "video") {
    const v = document.createElement("video");
    v.src = it.src;
    if (it.poster) v.poster = it.poster;
    v.muted = it.muted ?? true; v.loop = it.loop ?? true; v.playsInline = true; v.autoplay = true; v.controls = true;
    if (it.start) v.addEventListener("loadedmetadata", () => { v.currentTime = it.start; }, { once: true });
    lbStage.appendChild(v);
    v.play().catch(() => {});
  } else {
    const img = document.createElement("img");
    img.src = it.src;
    img.alt = it.alt || it.title || "";
    if (it.zoom) {
      img.addEventListener("click", (e) => {
        const r = img.getBoundingClientRect();
        img.style.transformOrigin = `${((e.clientX - r.left) / r.width) * 100}% ${((e.clientY - r.top) / r.height) * 100}%`;
        lbStage.classList.toggle("is-zoomed");
      });
      img.addEventListener("pointermove", (e) => {
        if (!lbStage.classList.contains("is-zoomed")) return;
        const r = lbStage.getBoundingClientRect();
        img.style.transformOrigin = `${((e.clientX - r.left) / r.width) * 100}% ${((e.clientY - r.top) / r.height) * 100}%`;
      });
    }
    lbStage.appendChild(img);
  }
  lbTitle.textContent = it.title || "";
  lbSub.textContent = it.sub || "";
  lbCaption.textContent = it.caption || "";
  const many = lbItems.length > 1;
  lbCount.textContent = many ? `${pad(lbIndex + 1)} / ${pad(lbItems.length)}` : "";
  lbPrev.hidden = !many;
  lbNext.hidden = !many;
}
function openLightbox(items, index = 0) {
  lbItems = items; lbIndex = index;
  lbReturn = document.activeElement;
  lb.hidden = false;
  lockScroll(true);
  renderLightbox();
  $(".lightbox-head [data-lb-close]", lb).focus();
}
function closeLightbox() {
  $("video", lbStage)?.pause();
  lb.hidden = true;
  lbStage.innerHTML = "";
  lockScroll(false);
  lbReturn && lbReturn.focus && lbReturn.focus();
}
const lbStep = (d) => { if (lbItems.length < 2) return; lbIndex = (lbIndex + d + lbItems.length) % lbItems.length; renderLightbox(); };
$$("[data-lb-close]", lb).forEach((b) => b.addEventListener("click", closeLightbox));
lbPrev.addEventListener("click", () => lbStep(-1));
lbNext.addEventListener("click", () => lbStep(1));
document.addEventListener("keydown", (e) => {
  if (!lb.hidden) {
    if (e.key === "Escape") closeLightbox();
    if (e.key === "ArrowLeft") lbStep(-1);
    if (e.key === "ArrowRight") lbStep(1);
    if (e.key === "Tab") trapFocus(e, lb);
    return;
  }
  if (!attr.hidden) {
    if (e.key === "Escape") closeAttr();
    if (e.key === "Tab") trapFocus(e, attr);
    return;
  }
  if (menuOpen && e.key === "Escape") closeMenu();
});
function trapFocus(e, scope) {
  const f = $$("button:not([hidden]), a[href], video[controls], [tabindex]:not([tabindex='-1'])", scope).filter((el) => el.offsetParent !== null);
  if (!f.length) return;
  const first = f[0], last = f[f.length - 1];
  if (e.shiftKey && document.activeElement === first) { e.preventDefault(); last.focus(); }
  else if (!e.shiftKey && document.activeElement === last) { e.preventDefault(); first.focus(); }
}

/* ───────────────────────── spotlight cards & footer ───────────────────────── */
document.addEventListener("pointermove", (e) => {
  const card = e.target.closest && e.target.closest("[data-spotlight]");
  if (!card) return;
  const r = card.getBoundingClientRect();
  card.style.setProperty("--mx", `${e.clientX - r.left}px`);
  card.style.setProperty("--my", `${e.clientY - r.top}px`);
}, { passive: true });
const footerWord = $("[data-footer-word]");
$(".footer").addEventListener("pointermove", (e) => {
  const r = footerWord.getBoundingClientRect();
  footerWord.style.setProperty("--fx", `${e.clientX - r.left}px`);
  footerWord.style.setProperty("--fy", `${e.clientY - r.top}px`);
}, { passive: true });

if (hasGSAP && !reduced) {
  gsap.from(".footer-word span", { yPercent: 40, opacity: 0, duration: 1.6, ease: "expo.out", scrollTrigger: { trigger: ".footer-word", start: "top 95%", once: true } });
}

/* ───────────────────────── magnetic buttons ───────────────────────── */
if (finePointer && !reduced) {
  $$("[data-magnetic]").forEach((el) => {
    el.addEventListener("pointermove", (e) => {
      const r = el.getBoundingClientRect();
      const x = e.clientX - (r.left + r.width / 2);
      const y = e.clientY - (r.top + r.height / 2);
      el.style.transform = `translate(${x * 0.22}px, ${y * 0.32}px)`;
    });
    el.addEventListener("pointerleave", () => (el.style.transform = ""));
  });
}

/* ───────────────────────── boot ───────────────────────── */
// gradient text only animates while visible
const liveObserver = new IntersectionObserver((entries) => entries.forEach((e) => e.target.classList.toggle("is-live", e.isIntersecting)));
$$(".display em, .hero-tagline em").forEach((el) => liveObserver.observe(el));
observeReveals();
if (hasGSAP) {
  window.addEventListener("load", () => ST.refresh());
  // KaTeX / images can shift layout — refresh once things settle
  setTimeout(() => ST.refresh(), 1500);
}
