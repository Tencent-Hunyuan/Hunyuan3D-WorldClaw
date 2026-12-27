// Copy and media paths for the WorldClaw project page.
export const RIFT_STYLES = [
  {
    id: "classic",
    name: "Classic",
    image: "assets/rift/classic-lanes.webp",
    detail: {
      image: "assets/rift/classic-detail.webp",
      thumbnail: "assets/rift/classic-detail-thumb.webp",
      title: "Upper-lane watch camp",
      label: "See the watch camp",
      alt: "A blue field tent, supplies and a faction banner beside the upper lane.",
    },
    alt: "A full oblique view of the Rift with two crystal strongholds, roadside camps and an observatory along its three forest lanes.",
    description: "Look for roadside camps, stone ruins and a brass observatory on the middle lane.",
    accent: "#85dbb1",
    accent2: "#b2e6e1",
  },
  {
    id: "lunar",
    name: "Lunar New Year",
    shortName: "Lunar",
    image: "assets/rift/lunar-lanes.webp",
    detail: {
      image: "assets/rift/lunar-detail.webp",
      thumbnail: "assets/rift/lunar-detail-thumb.webp",
      title: "Dragon dance",
      label: "See the dragon dance",
      alt: "A performer guides the gold dragon’s head and long brocade body with a glowing pearl.",
    },
    alt: "An oblique view of the Rift with a dragon dancing along the river, lanterns and gong courts by the roads.",
    description: "Follow the lanterns from the high ground to the dragon dance on the river.",
    accent: "#ffba68",
    accent2: "#fa8375",
  },
  {
    id: "halloween",
    name: "Halloween",
    image: "assets/rift/halloween-lanes.webp",
    detail: {
      image: "assets/rift/halloween-detail.webp",
      thumbnail: "assets/rift/halloween-detail-thumb.webp",
      title: "Witch in flight",
      label: "See the flying witch",
      alt: "A witch and a black cat fly on a broom with a hanging jack-o’-lantern.",
    },
    alt: "An oblique view of the Rift at night with a flying witch, harvest wagons and pumpkin-lit stops along the lanes.",
    description: "A witch flies over harvest wagons, crooked branches and pumpkin-lit waysides.",
    accent: "#c698fb",
    accent2: "#ffad65",
  },
  {
    id: "christmas",
    name: "Christmas",
    image: "assets/rift/christmas-lanes.webp",
    detail: {
      image: "assets/rift/christmas-detail.webp",
      thumbnail: "assets/rift/christmas-detail-thumb.webp",
      title: "Santa’s sleigh",
      label: "See Santa’s sleigh",
      alt: "Santa rides in a red sleigh behind four reindeer above the snowy Rift.",
    },
    alt: "An oblique view of the snowy Rift with Santa’s sleigh above the river and winter lodges beside the lanes.",
    description: "Santa’s reindeer fly above snowbound lodges, belfries and the frozen river.",
    accent: "#a7d9ff",
    accent2: "#d3f2fc",
  },
];

export const SCENES = [
  {
    id: "rift", name: "Summoner’s Rift", type: "Three-lane arena", accent: "#62d394",
    prompt: "Please create a classic Summoner’s Rift scene, with the three lanes (top, middle, and bottom) of both the red and blue teams, the high ground, the defense towers, and the jungle area where monsters reside......",
    oblique: ["River and jungle paths", "Blue stronghold", "Red stronghold", "Forest crossing"],
    walk: ["Stone lane", "Jungle camp", "Golden phoenix", "Red tower"],
  },
  {
    id: "basin", name: "Alpine Lake Basin", type: "Lakeside town", accent: "#89bfde",
    prompt: "Please generate a PUBG-style suburban town in the basin, with a large lake and a bridge spanning it in the center, surrounded by forest, and four main districts filled with buildings......",
    oblique: ["Forested neighborhood", "Residential blocks", "Mountain foothills", "Lake shore"],
    walk: ["Town overlook", "Apple stall", "Residential street", "Factory interior"],
  },
  {
    id: "dust", name: "Dust", type: "Desert stronghold", accent: "#edaf7c",
    prompt: "Please create a realistic CSGO-style desert battlefield located in the Middle East, with sandy, rocky terrain, two team spawn areas, and two main strongholds......",
    oblique: ["Crate courtyard", "Gate approach", "Rooftop passage", "Palm courtyard"],
    walk: ["Courtyard entrance", "Stone gateway", "Market street", "Shaded passage"],
  },
  {
    id: "snowy", name: "Arctic Factions", type: "Polar battlefield", accent: "#9cd5ef",
    prompt: "Please create a Red Alert-style battlefield in a snow-covered landscape, with five armies, each based in a walled compound guarded by plenty of troops. At the center, place a large oil field and mining area......",
    oblique: ["Red outpost", "Hill compound", "Industrial base", "Walled garrison"],
    walk: ["Armored transport", "Radar installation", "Base entrance", "Oil derrick"],
  },
  {
    id: "cambridge", name: "Cambridge", type: "Point-cloud reconstruction", accent: "#a3c98e",
    prompt: "Rebuild Cambridge’s riverbanks, streets and college courts from the reference point cloud. The Cam flows beneath the Bridge of Sighs. King’s College Chapel overlooks its front lawn, and paths cross Midsummer Common to Cutter Ferry Bridge......",
    oblique: ["College rooftops", "Playing fields", "College courts", "Chapel lawn"],
    walk: ["Bridge over the Cam", "Midsummer Common", "King's College Fountain", "Interior"],
  },
  {
    id: "volcano", name: "Volcanic Crater", type: "Demon stronghold", accent: "#ef886a",
    prompt: "Please create a demon’s stronghold on the rim of a volcanic crater. Let glowing lava channels branch across the ash plain between basalt watchtowers, blacksmiths’ forges, and the miners’ ore carts......",
    oblique: ["Basalt watchtowers", "Ash plain", "Fortress walls", "Crater settlement"],
    walk: ["Glowing portal", "Forge yard", "Armored ranks", "Lava-lit road"],
  },
  {
    id: "rainforest", name: "Rainforest Canyon", type: "River villages", accent: "#9ac779",
    prompt: "Please create a rainforest canyon where a river winds below sheer cliffs. Set thatched villages in clearings along the banks, with dugout canoes at a wooden landing and a lookout above the canopy......",
    oblique: ["Forest clearing", "Thatched settlement", "Canyon village", "Riverbank homes"],
    walk: ["Wooden crossing", "Village clearing", "Lookout tower", "Cliffside homes"],
  },
  {
    id: "snowfield", name: "Snowfield Mining Town", type: "Frozen lake", accent: "#c4c5ff",
    prompt: "Please create a snowbound mining town around a frozen lake. Place a striped lighthouse by the shore, a mine headframe at the foot of the hills, and timber houses among snow-covered pines......",
    oblique: ["Lakeside settlement", "Timber houses", "Shoreline paths", "Snow-covered pines"],
    walk: ["Hillside at sunset", "Snowbound rooftops", "Frozen lake", "Town outskirts"],
  },
  {
    id: "island", name: "Pirate Archipelago", type: "Tropical islands", accent: "#6eddd4",
    prompt: "Please create a tropical pirate archipelago inspired by One Piece. Gather sailing ships around the timber docks of a colorful market town, and set a hilltop fortress above the sea lanes between the islands......",
    oblique: ["Harbor and ships", "Island village", "Market town", "Hilltop fortress"],
    walk: ["Market square", "Timber storefronts", "Harbor landing", "Hillside cottages"],
  },
];

export const CHANNELS = [
  { id: "rgb", label: "RGB", detail: "Shaded color" },
  { id: "instance", label: "Instance", detail: "Object masks" },
  { id: "normal", label: "Normal", detail: "Surface directions" },
  { id: "depth", label: "Depth", detail: "Camera distance" },
];

export const TRACKS = [
  { id: "oblique", label: "Oblique views", detail: "Four elevated perspectives" },
  { id: "walk", label: "Walk views", detail: "Inside the scene" },
];

const sceneMedia = (s, file) => `media/results-v2/${s.id}/${file}`;
const panMedia = (s, channel) => `media/results-v2-constant-pan/${s.id}/${channel}`;
export const sceneVideo = (s, channel) => `${panMedia(s, channel)}.mp4`;
export const scenePoster = (s, channel) => `${panMedia(s, channel)}.webp`;
export const sceneLayout = (s) => sceneMedia(s, "overview.webp");
export const sceneViews = (s) => TRACKS.flatMap((track) =>
  s[track.id].map((label, index) => ({
    track, label, shot: index + 1,
    src: sceneMedia(s, `${track.id}-${index + 1}.webp`),
    alt: `${s.name}, ${track.label.toLowerCase()}, ${label.toLowerCase()}`,
  }))
);

export const BIBTEX = `@misc{worldclaw2026projectpage,
  author={{Tencent Hunyuan3D}},
  title={{WorldClaw} 2.0: Agentic Generation of Interactive {3D} Worlds},
  year={2026},
  howpublished={Project page}
}`;

export const ATTRIBUTIONS = [
  { title: "Low Poly Grass Pack", url: "https://skfb.ly/6SGGt", author: "Anskar" },
  { title: "Low Poly Flowers", url: "https://skfb.ly/6WtsA", author: "Anskar" },
  { title: "Reed Plants Pack", url: "https://skfb.ly/ov6zp", author: "Nicholas-3D" },
  { title: "Lilac bush pack (12 vars, LODs, game ready)", url: "https://skfb.ly/pwC67", author: "LOLIPOP" },
  { title: "Realistic Tree", url: "https://skfb.ly/oWWCX", author: "Daniel" },
  { title: "Cattail Plant", url: "https://skfb.ly/6wInZ", author: "SXuno" },
  { title: "Stylized Fence", url: "https://skfb.ly/opGES", author: "Mr. Compotchino" },
  { title: "Deciduous Tree with Leaves (medium-Poly)", url: "https://skfb.ly/p6pYE", author: "Sereib" },
  { title: "Old Wooden Bench", url: "https://skfb.ly/pAqCH", author: "Nikoleta.Zhecheva" },
  { title: "Stylized Wooden Sign", url: "https://skfb.ly/pCXsr", author: "FrieDev" },
  { title: "Wooden Picnic Table - 4096px²", url: "https://skfb.ly/pGztM", author: "Mark Peters" },
  { title: "Stylized Pine Tree Tree", url: "https://skfb.ly/oo89z", author: "Batuhan13" },
];
