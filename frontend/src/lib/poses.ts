/** Poses and camera views written into the prompt, for pictures, clips and 3D models.
 *
 * Most 3D models start from a picture made on the Images page, so their poses are there too.
 * Plain descriptions work with every model, unlike a pose picture, which needs a ControlNet.
 * The words are RF's own. Each pose and view was drawn with Anima; its picture lies in public/poses. */
export type PoseWorkspace = "images" | "video" | "3d";

export interface Pose {
  label: string;
  text: string;
}

interface PoseGroup {
  title: string;
  /** Without it, the group is for every page. */
  only?: PoseWorkspace[];
  poses: Pose[];
}

const pose = (label: string, text: string): Pose => ({ label, text });

export const VIEWS: Pose[] = [
  pose("From the front", "seen straight from the front"),
  pose("Three-quarter view", "three-quarter view, body turned slightly to the side"),
  pose("From the side", "profile view from the side, only one eye visible"),
  pose("From behind", "seen from behind, back to the viewer"),
  pose("From above", "high angle view, seen from above"),
  pose("From below", "low angle view, seen from below"),
];

export const POSE_GROUPS: PoseGroup[] = [
  {
    title: "Movement",
    only: ["video"],
    poses: [
      pose(
        "Walks toward the camera",
        "walks slowly toward the camera with a steady, natural stride",
      ),
      pose(
        "Turns around",
        "stands with the back to the camera, then turns around and looks into the camera",
      ),
      pose("Waves", "raises one hand and waves at the camera, smiling"),
      pose("Sits down", "walks to a chair and sits down on it"),
      pose("Starts to run", "stands still, then starts to run and leaves the frame"),
      pose("Spins around", "spins around once on the spot, hair and clothes swinging"),
    ],
  },
  {
    title: "Standing",
    poses: [
      pose("Relaxed", "standing relaxed, weight on one leg, arms hanging loosely, full body"),
      pose("Hands on hips", "standing with both hands on the hips, feet apart, full body"),
      pose("Arms crossed", "standing upright with both arms folded across the chest, confident"),
      pose("Hands in pockets", "standing with both hands in the pockets, shoulders relaxed"),
      pose(
        "Leaning on a wall",
        "leaning with the back against a brick wall, arms folded, one foot resting on the wall, full body",
      ),
      pose("Walking", "walking, one leg stepping forward, arms swinging naturally, full body"),
      pose(
        "Looking over the shoulder",
        "seen from behind, turning the head to look back over the shoulder at the viewer",
      ),
      pose("Arms raised", "standing with both arms raised high above the head, full body"),
    ],
  },
  {
    title: "Sitting and kneeling",
    poses: [
      pose(
        "On a chair",
        "sitting upright on a chair, both feet on the floor, hands resting on the thighs, full body",
      ),
      pose(
        "Cross-legged",
        "sitting cross-legged on the floor, back straight, hands on the knees, full body",
      ),
      pose(
        "On steps",
        "sitting on stone steps, leaning forward, forearms resting on the knees, full body",
      ),
      pose(
        "Hugging the knees",
        "sitting on the ground, knees pulled up to the chest, both arms wrapped around the legs, full body",
      ),
      pose(
        "At a table",
        "sitting behind a table, the tabletop in front, both forearms resting on it",
      ),
      pose(
        "On one knee",
        "kneeling on one knee like a knight, the other knee raised in front with the foot flat on the ground, one arm resting on it, full body",
      ),
      pose(
        "Crouching",
        "crouching low, both feet on the ground, one hand touching the ground, full body",
      ),
    ],
  },
  {
    title: "Lying down",
    poses: [
      pose(
        "On the back",
        "lying on the back on the ground, one arm behind the head, looking up, seen from above, full body",
      ),
      pose(
        "On the side",
        "lying on the side on the ground, legs stretched out, propped up on one elbow, head resting in the hand, full body",
      ),
      pose(
        "On the stomach",
        "lying on the stomach, propped up on both elbows, chin resting in the hands",
      ),
    ],
  },
  {
    title: "Action and fighting",
    poses: [
      pose(
        "Sprinting",
        "running fast, body leaning forward, one knee high, arms pumping, full body",
      ),
      pose(
        "Jumping",
        "jumping high in the air, both feet off the ground, knees bent, arms spread, full body",
      ),
      pose(
        "Punch",
        "throwing a punch toward the viewer, fist in the foreground, other fist guarding the chin",
      ),
      pose(
        "High kick",
        "standing on one leg, the other leg stretched out in a high side kick, fists raised, full body",
      ),
      pose(
        "Sword stance",
        "fighting stance, knees bent, holding a long straight sword upright in front of the body with both hands on the hilt, full body",
      ),
      pose(
        "Drawing a bow",
        "archer aiming a large wooden longbow, one arm holding the bow, the other hand pulling the string with an arrow back to the cheek",
      ),
      pose(
        "Casting magic",
        "one arm stretched forward with an open palm, glowing magic swirling around the hand, clothes blowing",
      ),
      pose(
        "Dancing",
        "dancing, one arm raised, the other out to the side, one foot lifted, clothes in motion, full body",
      ),
      pose(
        "Flying",
        "flying horizontally through the sky like a superhero, one fist stretched forward, legs stretched out behind, full body",
      ),
    ],
  },
  {
    title: "Upper body and hands",
    poses: [
      pose("Waving", "upper body, smiling and waving with one raised open hand"),
      pose(
        "Pointing at you",
        "upper body, pointing at the viewer with the index finger of one outstretched arm",
      ),
      pose("Thumbs up", "upper body, giving a thumbs up with one hand"),
      pose(
        "Chin on hand",
        "upper body, sitting behind a table, elbow on the tabletop, chin resting on one hand, thoughtful look",
      ),
      pose(
        "Hand in the hair",
        "upper body, running one hand through the hair, head slightly tilted",
      ),
    ],
  },
  {
    title: "Two people",
    poses: [
      pose("Side by side", "two people standing side by side, shoulders touching, full body"),
      pose("Hug", "two people hugging each other tightly, arms around each other"),
      pose("Holding hands", "two people walking next to each other and holding hands, full body"),
      pose("Back to back", "two people standing back to back, arms crossed, full body"),
      pose("High five", "two people facing each other, giving a high five, palms touching"),
      pose(
        "Face to face",
        "two people standing face to face, looking into each other's eyes, in profile",
      ),
    ],
  },
  {
    title: "For a 3D figure",
    only: ["images", "3d"],
    poses: [
      pose(
        "T-pose",
        "standing in a T-pose, legs straight, both arms stretched out level to the sides, palms down, full body",
      ),
      pose(
        "A-pose",
        "standing in an A-pose, legs slightly apart, both straight arms held well away from the body, open hands at hip height, full body",
      ),
    ],
  },
];

/** The example picture of a pose or view, drawn with its own words. */
export const posePicture = (one: Pose) =>
  `/poses/${one.label.toLowerCase().replace(/[^a-z0-9]+/g, "-")}.webp`;

export const posesFor = (workspace: string): PoseGroup[] =>
  POSE_GROUPS.filter((group) => !group.only || group.only.some((page) => page === workspace));

const ALL_POSES = POSE_GROUPS.flatMap((group) => group.poses);

/** The pose or view of ``choices`` that the prompt has, or null. */
const chosenIn = (prompt: string, choices: Pose[]): Pose | null =>
  choices
    .filter((one) => prompt.includes(one.text))
    .sort((a, b) => b.text.length - a.text.length)[0] ?? null;

export const chosenPose = (prompt: string) => chosenIn(prompt, ALL_POSES);
export const chosenView = (prompt: string) => {
  // A pose can name a view itself ("seen from behind, ..."): only the rest counts.
  const own = chosenPose(prompt);
  return chosenIn(own ? prompt.replace(own.text, "") : prompt, VIEWS);
};

/** The prompt with ``next`` instead of ``old``; the same one again takes it out. */
export function swapPose(prompt: string, old: Pose | null, next: Pose): string {
  const remove = old?.text === next.text;
  if (old && !remove) {
    const at = prompt.lastIndexOf(old.text);
    return prompt.slice(0, at) + next.text + prompt.slice(at + old.text.length);
  }
  if (old) {
    const at = prompt.lastIndexOf(old.text);
    const before = prompt.slice(0, at).replace(/[ \t]*,?[ \t]*$/, "");
    const after = prompt.slice(at + old.text.length).replace(/^[ \t]*,?[ \t]*/, "");
    return before && after && !/^[.\n]/.test(after) ? `${before}, ${after}` : before + after;
  }
  const kept = prompt.replace(/[\s,]+$/, "");
  return kept ? `${kept}${/[.!?]$/.test(kept) ? " " : ", "}${next.text}` : next.text;
}
