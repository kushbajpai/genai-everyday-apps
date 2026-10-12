// Branding and product configuration. Change these to rebrand the app.
(function () {
  const LS = (globalThis.LS = globalThis.LS || {});
  LS.config = {
    productName: "LittleSteps",
    productSubtitle: "Your Parenting Mentor",
    tagline: "Small daily actions. Strong foundations for life.",
    region: "IN",
    emergency: [
      { label: "Emergency (police, fire, ambulance)", number: "112" },
      { label: "Child helpline (CHILDLINE)", number: "1098" },
      { label: "Tele-MANAS mental health support", number: "14416" },
    ],
    languages: ["English", "Hindi", "Hinglish", "Marathi", "Tamil", "Telugu", "Bengali", "Kannada", "Gujarati", "Malayalam", "Punjabi"],
    schoolStages: ["Not in school yet", "Playgroup", "Nursery", "LKG / Pre-K", "UKG / KG", "Grade 1", "Grade 2", "Grade 3"],
    interests: ["animals", "vehicles", "stories", "numbers", "music", "art", "sports", "nature", "cooking", "building", "pretend", "science"],
    durations: [5, 10, 15, 30],
    maxCoachTurns: 16,
  };
})();
