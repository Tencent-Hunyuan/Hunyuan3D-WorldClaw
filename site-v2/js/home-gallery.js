import { HOME_OBJECTS } from "./home-objects.js?v=6049e5b70793";

const robotTasks = [
  {
    id: "water-flow", version: "d08cd10fad", name: "The overflowing shower",
    action: "The robot spots water spreading across the tiles. From the doorway it shuts the valve, then follows the dry edge.",
  },
  {
    id: "power-circuit", version: "77528e7abc", name: "Why the desk goes dark",
    action: "The computer and desk lamp share a circuit. When its breaker opens, both lose power and the robot turns to the paper files.",
  },
  {
    id: "air-saute", version: "076e886ff4", name: "Clearing the kitchen air",
    action: "Cooking fumes spread above the pan. The robot shuts off the burner and starts the hood, which draws the fumes into its intake.",
  },
  {
    id: "household-manipulation", version: "ec9ba7a5e0", name: "Through the robot’s eyes",
    action: "The robot returns a book to its shelf and clears a spot for tea. Three views show each grasp alongside its force readings.",
  },
];

const rooms = [
  ["living-room", "Living room", "A shaded lamp lights a cream sofa and a flower-topped coffee table on a woven rug."],
  ["entry-hall", "Entry hall", "Warm light falls across the oak shoe cabinet, hanging coats and striped hall runner."],
  ["dining-nook", "Dining nook", "Four places are set at an oak dining table between two blue evening windows."],
  ["coffee-counter", "Coffee counter", "Under-cabinet lights pick out the espresso machine, tiled backsplash and sink."],
  ["reading-corner", "Reading corner", "A framed photograph and trailing plants share an oak ladder shelf with books."],
  ["primary-bedroom", "Bedroom", "Two bedside lamps light the upholstered headboard, pillows and folded throw."],
];

export function initExhibitPlayers(players) {
  for (const video of players) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "home-start";
    button.setAttribute("aria-label", "Play " + video.getAttribute("aria-label"));
    video.parentElement.append(button);
    video.controls = false;
    button.addEventListener("click", () => {
      video.controls = true;
      button.hidden = true;
      video.focus({ preventScroll: true });
      video.play().catch(() => {});
    });
    video.addEventListener("play", () => {
      if (video.paused) return;
      video.controls = true;
      button.hidden = true;
      for (const other of players) if (other !== video) other.pause();
    });
    video.addEventListener("ended", () => {
      if (!video.ended) return;
      video.load();
      video.controls = false;
      button.hidden = false;
    });
  }
}

export function initHomeGallery(section, openLightbox) {
  initClipBrowser(section.querySelector(".furniture-exhibit"), HOME_OBJECTS, "media/smart-home/objects");
  const responses = section.querySelector(".response-exhibit");
  if (responses.querySelector(".object-nav")) {
    initClipBrowser(responses, robotTasks, "media/smart-home/responses");
  }

  const roomLink = section.querySelector("[data-room-views]");
  roomLink.addEventListener("click", event => {
    if (event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
    event.preventDefault();
    for (const video of section.querySelectorAll("video")) video.pause();
    openLightbox(rooms.map(([id, title, alt]) => ({
      type: "image", src: "media/smart-home/rooms/evening/" + id + ".webp", title, alt, zoom: true,
    })));
  });
}

function initClipBrowser(exhibit, clips, directory) {
  const screen = exhibit.querySelector(".home-screen");
  const player = screen.querySelector("video");
  const start = screen.querySelector(".home-start");
  const track = player.querySelector("track");
  const nav = exhibit.querySelector(".object-nav");
  const [previous, next] = nav.querySelectorAll("button");
  const name = exhibit.querySelector("h4");
  const action = exhibit.querySelector("p");
  const count = nav.querySelector(".object-count");
  const status = exhibit.querySelector('[role="status"]');
  let index = 0;
  count.textContent = "1 / " + clips.length;
  nav.hidden = clips.length < 2;

  function selectClip(nextIndex) {
    nextIndex = (nextIndex + clips.length) % clips.length;
    if (index === nextIndex) return;
    const keepPlaying = !player.paused;
    index = nextIndex;
    const item = clips[index];
    const base = directory + "/" + item.id;
    const revision = item.version ? "?v=" + item.version : "";
    player.pause();
    player.poster = (item.poster ?? base + ".webp") + revision;
    if (track) track.src = base + ".vtt" + revision;
    player.src = (item.src ?? base + ".mp4") + revision;
    player.controls = keepPlaying;
    player.setAttribute("aria-label", item.name + ". " + item.action);
    start.setAttribute("aria-label", "Play " + item.name);
    start.hidden = keepPlaying;
    name.textContent = item.name;
    action.textContent = item.action;
    count.textContent = (index + 1) + " / " + clips.length;
    status.textContent = item.name + ", " + (index + 1) + " of " + clips.length;
    if (keepPlaying) player.play().catch(() => {});
  }

  previous.addEventListener("click", () => selectClip(index - 1));
  next.addEventListener("click", () => selectClip(index + 1));
  screen.tabIndex = 0;
  screen.setAttribute("role", "group");
  screen.setAttribute("aria-label", exhibit.querySelector("h3").textContent + " Use the left and right arrows to browse.");
  exhibit.addEventListener("keydown", event => {
    if (event.target === player || event.altKey || event.ctrlKey || event.metaKey) return;
    const keys = { ArrowRight: index + 1, ArrowLeft: index - 1, Home: 0, End: clips.length - 1 };
    if (!(event.key in keys)) return;
    event.preventDefault();
    selectClip(keys[event.key]);
  });

  let touchStart;
  let lastSwipe = -Infinity;
  screen.addEventListener("pointerdown", () => { lastSwipe = -Infinity; });
  screen.addEventListener("touchstart", event => {
    touchStart = event.touches.length === 1 ? event.touches[0] : null;
  }, { passive: true });
  screen.addEventListener("touchcancel", () => { touchStart = null; });
  screen.addEventListener("touchend", event => {
    if (!touchStart) return;
    const touch = event.changedTouches[0];
    const dx = touch.clientX - touchStart.clientX;
    const dy = touch.clientY - touchStart.clientY;
    touchStart = null;
    if (Math.abs(dx) < 42 || Math.abs(dx) < 1.5 * Math.abs(dy)) return;
    if (event.target === player && player.controls && touch.clientY > screen.getBoundingClientRect().bottom - 55) return;
    lastSwipe = performance.now();
    selectClip(index + (dx < 0 ? 1 : -1));
  }, { passive: true });
  screen.addEventListener("click", event => {
    if (!event.detail || performance.now() - lastSwipe > 350) return;
    lastSwipe = -Infinity;
    event.preventDefault();
    event.stopPropagation();
  }, true);
  let wheelAmount = 0;
  let lastWheel = -Infinity;
  let lastStep = -Infinity;
  screen.addEventListener("wheel", event => {
    if (event.ctrlKey || event.metaKey) return;
    const horizontal = Math.abs(event.deltaX) > Math.abs(event.deltaY);
    const delta = horizontal ? event.deltaX : event.deltaY;
    if (!delta) return;
    // A vertical wheel can leave the gallery at either end. Horizontal gestures wrap around.
    if (!horizontal && ((index === 0 && delta < 0) || (index === clips.length - 1 && delta > 0))) return;
    event.preventDefault();
    const now = performance.now();
    if (now - lastWheel > 200 || Math.sign(delta) !== Math.sign(wheelAmount)) wheelAmount = 0;
    lastWheel = now;
    wheelAmount += delta * (event.deltaMode === 1 ? 16 : event.deltaMode === 2 ? screen.clientWidth : 1);
    if (Math.abs(wheelAmount) < 36 || now - lastStep < 320) return;
    selectClip(index + Math.sign(wheelAmount));
    lastStep = now;
    wheelAmount = 0;
  }, { passive: false });
}
