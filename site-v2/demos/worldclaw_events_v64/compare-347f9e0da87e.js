// Load the source photograph, independent render and short walkthrough only on request.
const dialog = document.getElementById("scene-comparison");
const find = (name) => dialog.querySelector("[data-" + name + "]");
const frame = find("frame"), range = find("range"), photo = find("original");
const shot = find("still"), clip = find("motion"), play = find("play");
const status = find("status"), heading = find("heading");
let loadId = 0;
const split = () => {
  frame.style.setProperty("--split", range.value + "%");
  range.setAttribute("aria-valuetext", range.value + "% photo, " + (100 - range.value) + "% 3D");
  find("left").hidden = range.value < 28;
  find("right").hidden = range.value > 72;
};
range.addEventListener("input", split);
const label = (state) => {
  play.querySelector("span").textContent = state;
  play.dataset.state = state;
};
const reset = () => {
  clip.pause();
  clip.hidden = true;
  shot.hidden = false;
  label("Play walkthrough");
};
find("reset").onclick = () => {
  reset();
  range.value = 50;
  split();
};
play.onclick = async () => {
  if (!clip.paused) return clip.pause();
  const token = loadId;
  if (!clip.hasAttribute("src")) clip.src = clip.dataset.url;
  if (clip.hidden || clip.ended) clip.currentTime = 0;
  if (range.value > 82) { range.value = 50; split(); }
  try {
    await clip.play();
    if (token !== loadId || clip.paused) return;
    clip.hidden = false;
    shot.hidden = true;
    label("Pause");
  } catch (error) {
    if (token !== loadId || error.name === "AbortError") return;
    reset();
    status.textContent = "The walkthrough could not load. Try again.";
  }
};
clip.addEventListener("pause", () => {
  if (!clip.hidden) label(clip.ended ? "Replay" : "Resume");
});
clip.addEventListener("ended", () => label("Replay"));
dialog.addEventListener("close", () => {
  loadId++;
  reset();
  if (clip.hasAttribute("src")) {
    clip.removeAttribute("src");
    clip.load();
  }
  photo.removeAttribute("src");
  shot.removeAttribute("src");
  frame.style.visibility = "hidden";
  document.documentElement.classList.remove("comparing-scene");
});
find("exit").onclick = () => dialog.close();
dialog.addEventListener("click", (e) => {
  if (e.target === dialog) dialog.close();
});
for (const opener of document.querySelectorAll(".photo-open")) {
  if (!dialog.showModal) continue;
  opener.hidden = false;
  opener.onclick = async () => {
    const token = ++loadId;
    document.querySelectorAll(".street-films video").forEach(v => v.pause());
    const source = opener.dataset;
    range.value = 50;
    split();
    play.disabled = true;
    heading.textContent = source.place;
    status.textContent = "Loading comparison…";
    frame.style.visibility = "hidden";
    frame.style.setProperty("--ratio", source.ratio);
    document.documentElement.classList.add("comparing-scene");
    dialog.showModal();
    clip.dataset.url = source.clip;
    photo.src = source.photo;
    shot.src = source.render;
    try {
      await Promise.all([photo.decode(), shot.decode()]);
      if (loadId !== token) return;
      frame.style.visibility = "";
      status.textContent = "Drag the divider to compare the photo and the 3D scene.";
      play.disabled = false;
    } catch {
      if (loadId === token) status.textContent = "Images unavailable. Close and reopen to try again.";
    }
  };
}
