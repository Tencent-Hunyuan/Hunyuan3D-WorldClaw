const FRAME_MS = 1000 / 30;
const MAX_MARKS = 32;
const quietSurface = ".lightbox, [data-loupe] .paper-figure-frame, input, textarea, [contenteditable=true], video[controls]";
const brushes = {
  classic:   { size: 22, drift: -12, spread: 36 },
  lunar:     { size: 23, drift: -25, spread: 43 },
  halloween: { size: 26, drift: -19, spread: 37 },
  christmas: { size: 23, drift: 17, spread: 39 },
};

export function createPointerEffects(root, makeSprite) {
  const allowed = matchMedia("(hover: hover) and (pointer: fine) and (prefers-reduced-motion: no-preference)");
  const label = root.querySelector("em");
  const tip = document.createElement("span");
  tip.className = "cursor-tip";
  tip.append(...root.children);
  root.append(tip);
  const labels = new WeakMap();
  const images = new Map();
  const slots = [];
  let next = 0, frame = 0, visible = false;
  let x = 0, y = 0, lastX = 0, lastY = 0, lastTrail = 0;
  let style, activeLabel;

  // Reuse small compositor layers. While the pointer rests there is no frame loop.
  function animateMark(className, startX, startY, size, frames, duration, image) {
    let slot = slots[next];
    if (!slot) {
      const el = document.createElement("span");
      root.insertBefore(el, tip);
      slot = { el, animation: null };
      slots.push(slot);
    }
    next = (next + 1) % MAX_MARKS;
    slot.animation?.cancel();
    const el = slot.el;
    el.className = className;
    el.hidden = false;
    el.style.left = startX + "px";
    el.style.top = startY + "px";
    el.style.width = el.style.height = size + "px";
    el.style.backgroundImage = image || "";
    const animation = el.animate(frames, { duration, easing: `steps(${Math.floor(duration / FRAME_MS)}, end)` });
    slot.animation = animation;
    animation.onfinish = () => {
      if (slot.animation !== animation) return;
      el.hidden = true;
      slot.animation = null;
    };
  }

  function mote(px, py, dx, dy, size, duration, opacity) {
    const angle = (Math.random() - 0.5) * 45;
    const frames = [
      { transform: `translate(-50%, -50%) rotate(${angle}deg)`, opacity },
      { transform: `translate(calc(-50% + ${dx}px), calc(-50% + ${dy}px)) rotate(${angle + 42}deg) scale(.48)`, opacity: 0 },
    ];
    if (!images.has(style.id)) {
      images.set(style.id, [style.accent, style.accent2].map(tint => `url("${makeSprite(style.id, tint).toDataURL()}")`));
    }
    animateMark("cursor-mote", px, py, size, frames, duration, images.get(style.id)[Math.floor(Math.random() * 2)]);
  }

  function pulse(press) {
    const brush = brushes[style.id];
    const reach = brush.spread * (press ? 1 : 0.67);
    animateMark("cursor-wave", x, y, reach * 2, [
      { transform: "translate(-50%, -50%) scale(.26, .15)", opacity: 0.92 },
      { transform: "translate(-50%, -50%) scale(.82, .51)", opacity: 0.45, offset: 0.4 },
      { transform: "translate(-50%, -50%) scale(1.1, .69)", opacity: 0 },
    ], press ? 480 : 380);
    const count = press ? 9 : 4;
    const phase = Math.random() * 2 * Math.PI;
    for (let i = 0; i < count; i++) {
      const angle = phase + i / count * Math.PI * 2;
      const dx = Math.cos(angle) * reach;
      const dy = Math.sin(angle) * reach * 0.7;
      mote(x + dx * 0.22, y + dy * 0.22, dx, dy + brush.drift * 0.45, brush.size, 410 + Math.random() * 180, 1);
    }
  }

  function reset() {
    if (!visible) return;
    visible = false;
    activeLabel = null;
    root.classList.remove("is-visible", "is-hover", "is-label");
    cancelAnimationFrame(frame);
    frame = 0;
    for (const slot of slots) {
      slot.animation?.cancel();
      slot.animation = null;
      slot.el.hidden = true;
    }
  }

  function setTip() {
    tip.style.transform = `translate3d(${x}px, ${y}px, 0)`;
    frame = 0;
  }

  function updateLabel(target) {
    activeLabel = target.closest("[data-cursor]");
    const control = target.closest("a, button, input, [role=option], [tabindex='0']");
    if (activeLabel !== control && target.closest(".teaser-controls, button:not([data-view])")) activeLabel = null;
    const text = activeLabel ? labels.get(activeLabel) ?? activeLabel.dataset.cursor : "";
    label.textContent = text;
    root.classList.toggle("is-label", !!text);
    root.classList.toggle("is-hover", !text && !!control);
  }

  function track(event) {
    if (event.pointerType !== "mouse" || !allowed.matches || document.hidden || event.target.closest(quietSurface)) {
      reset();
      return false;
    }
    x = event.clientX;
    y = event.clientY;
    if (!visible) {
      visible = true;
      root.classList.add("is-visible");
      updateLabel(event.target);
      setTip();
      lastX = x;
      lastY = y;
      lastTrail = performance.now();
      if (event.type !== "pointerdown" && !event.buttons) pulse(false);
    } else if (!frame) {
      frame = requestAnimationFrame(setTip);
    }
    return true;
  }

  document.addEventListener("pointerover", event => {
    // Layout or keyboard navigation can change the hovered element with the mouse at rest.
    if (visible && track(event)) updateLabel(event.target);
  }, { passive: true });
  document.addEventListener("pointermove", event => {
    if (!track(event)) return;
    if (event.buttons) {
      lastX = x;
      lastY = y;
      return;
    }
    const now = performance.now();
    const dx = x - lastX, dy = y - lastY;
    const distance = Math.hypot(dx, dy);
    if (now - lastTrail < FRAME_MS || distance < 12) return;
    // A jump between widely separated mouse samples should leave only a local wake.
    const count = Math.min(3, Math.ceil(distance / 22));
    const length = Math.min(distance, 58);
    const brush = brushes[style.id];
    for (let i = 0; i < count; i++) {
      const back = length * (i + 0.5) / count / distance;
      mote(x - dx * back, y - dy * back, (Math.random() - 0.5) * 11, brush.drift, brush.size, 340 + Math.random() * 130, 0.8);
    }
    lastX = x;
    lastY = y;
    lastTrail = now;
  }, { passive: true });
  document.addEventListener("pointerdown", event => {
    if (track(event) && event.button === 0) pulse(true);
  }, { passive: true });
  document.documentElement.addEventListener("pointerleave", reset);
  document.addEventListener("pointercancel", reset);
  document.addEventListener("keydown", reset);
  document.addEventListener("focusin", event => { if (event.target.closest(quietSurface)) reset(); });
  document.addEventListener("visibilitychange", () => { if (document.hidden) reset(); });
  document.addEventListener("freeze", reset);
  window.addEventListener("blur", reset);
  window.addEventListener("pagehide", reset);
  allowed.addEventListener("change", event => { if (!event.matches) reset(); });

  return {
    setStyle(nextStyle) {
      style = nextStyle;
      root.style.setProperty("--cursor-accent", style.accent);
    },
    setLabel(el, text) {
      labels.set(el, text);
      if (visible && activeLabel === el) updateLabel(el);
    },
  };
}
