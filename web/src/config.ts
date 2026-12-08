// Settings for the demo. Change MODEL_ID if your model lives somewhere else on the Hugging Face Hub.
export const MODEL_ID = "Aro231/emotion-in-dialogue";
export const GITHUB_URL = "https://github.com/dioarooj/emotion-in-dialogue";

// The seven labels the model can predict, with a colour and emoji for each.
export const EMOTIONS: Record<string, { emoji: string; color: string }> = {
  neutral: { emoji: "😐", color: "#8a8f9c" },
  joy: { emoji: "😄", color: "#e0a100" },
  surprise: { emoji: "😮", color: "#d9480f" },
  sadness: { emoji: "😢", color: "#3b6fd6" },
  anger: { emoji: "😠", color: "#d6336c" },
  fear: { emoji: "😨", color: "#7048e8" },
  disgust: { emoji: "🤢", color: "#2f9e44" },
};

// Ready-made examples. `previous` is what the other person said just before.
export const EXAMPLES = [
  { previous: "I failed my driving test again.", utterance: "Oh no, I'm so sorry to hear that." },
  { previous: "", utterance: "You did WHAT with my car?!" },
  { previous: "Guess who got the job?", utterance: "No way! That's amazing!" },
  { previous: "The results come out tomorrow.", utterance: "I'm terrified of what they'll say." },
  { previous: "Did you try the fish they served?", utterance: "Ugh, it smelled awful. I couldn't eat it." },
];
