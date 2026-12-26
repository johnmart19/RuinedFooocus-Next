import type { DerivedCapabilities } from "@/lib/workspaceCapabilities";

interface Start {
  title: string;
  hint: string;
  /** Prompts to begin with, in English: most models read it best. */
  examples: string[];
}

const IMAGES: Start = {
  title: "Describe your image",
  hint: "Say what is in it, where it is, the light and the style.",
  examples: [
    "Close-up photo of a red fox in fresh snow, soft morning light, blurred forest behind it",
    "Cozy bookshop on a rainy evening, warm light in the windows, reflections on the street, detailed illustration",
    "Girl with silver hair and a blue scarf on a train platform at dusk, anime style, soft light",
  ],
};
const VIDEO: Start = {
  title: "Describe your clip",
  hint: "Say what happens, how it moves and what the camera does.",
  examples: [
    "The camera glides slowly over a misty pine forest at sunrise, light rays between the trees",
    "A paper boat drifts down a small stream after the rain, close-up, gentle ripples in the water",
    "A cat on a windowsill turns its head towards the camera while the curtain moves in the breeze",
  ],
};
const MODEL: Start = {
  title: "Describe your 3D model",
  hint: "Say what it is, its shape and its materials.",
  examples: [
    "Small wooden treasure chest with iron bands and a round lid",
    "Friendly toy robot with a round head, white and orange plastic",
    "Old stone well with a wooden roof and a bucket on a rope",
  ],
};
const SPEECH: Start = {
  title: "Type the words to speak",
  hint: "Write the text just as it should be said.",
  examples: [
    "Welcome aboard. The train to the coast leaves in five minutes from platform two.",
    "Once upon a time, a small lighthouse kept watch over a quiet bay.",
    "Hello, we are not at home right now. Please leave your name and number after the tone.",
  ],
};
const MUSIC: Start = {
  title: "Describe your music",
  hint: "Name the genre, the instruments, the mood and the tempo.",
  examples: [
    "Calm lo-fi hip hop, warm piano, soft drums, 80 bpm",
    "Epic orchestral film music, strings and brass, slow build-up",
    "Upbeat synth pop, driving bass, bright melody, 120 bpm",
  ],
};
const SOUND: Start = {
  title: "Describe your sound",
  hint: "Say what makes it, where it is and how close.",
  examples: [
    "Steady rain on a tin roof, thunder far away",
    "Footsteps on gravel, slowly coming closer",
    "An old wooden door creaks open in a large hall",
  ],
};

/** Pictures 3D models build from well, drawn in Images first (docs/user-guide.md). */
export const PICTURES_FOR_3D = [
  "Adventurer in a plain jacket, trousers and boots, full body, front view, standing straight, arms held slightly away from the body, empty hands, plain white background, soft even light",
  "Toy robot with a round head, full body, front view, plain white background, soft even light",
  "Small wooden treasure chest with iron bands, front view, plain white background, soft even light",
];
/** The same for a model that reads several sides from one picture. */
export const VIEWS_FOR_3D = [
  "The same toy robot four times in a row: front, side in profile, back, other side, full body, plain white background",
];

/** What the empty page says, by what the model makes. */
export function startFor(caps: DerivedCapabilities, audioTask?: string): Start {
  if (caps.workspace === "video") return VIDEO;
  if (caps.workspace === "3d") return MODEL;
  if (caps.workspace !== "audio") return IMAGES;
  if (audioTask === "sfx") return SOUND;
  return !caps.isAudioCpp || audioTask === "music" ? MUSIC : SPEECH;
}
