// Habits, plan goals, coach scenarios, offline coach answers and parent resources.
(function () {
  const LS = (globalThis.LS = globalThis.LS || {});

  // Day-of-week themes for Today's Tip (0 = Sunday).
  LS.DAILY_THEMES = [
    { category: "mindfulness", label: "Calm Sunday" },
    { category: "cognitive", label: "Thinking Monday" },
    { category: "language", label: "Talking Tuesday" },
    { category: "emotional", label: "Feelings Wednesday" },
    { category: "physical", label: "Moving Thursday" },
    { category: "creativity", label: "Creative Friday" },
    { category: "realworld", label: "Real-World Saturday" },
  ];

  LS.DEFAULT_HABITS = [
    { id: "brush", name: "Brush teeth", when: "Morning & night", steps: ["Toothpaste on brush", "Top teeth", "Bottom teeth", "Spit and rinse"], on: true },
    { id: "handwash", name: "Wash hands before meals", when: "Before meals", steps: ["Wet hands", "Soap and scrub 20 seconds", "Rinse", "Dry"], on: true },
    { id: "tidy", name: "Tidy toys", when: "Evening", steps: ["Song or timer on", "Toys go to their homes", "Look at the tidy space"], on: true },
    { id: "water", name: "Drink water", when: "Through the day", steps: ["Morning line", "Afternoon line", "Evening line"], on: true },
    { id: "dress", name: "Dress by myself", when: "Morning", steps: ["Clothes laid out", "Put on each piece", "Check tag at back"], on: false },
    { id: "bedtime", name: "Bedtime routine", when: "Night", steps: ["Bath or wash", "Pyjamas", "Brush", "Story", "Cuddle and lights off"], on: true },
    { id: "greet", name: "Greet family and visitors", when: "Any time", steps: ["Look up", "Say hello, namaste or wave"], on: false },
    { id: "helper", name: "Family helper job", when: "Daily", steps: ["Do the job", "Say 'done!'"], on: false },
  ];

  LS.PLAN_GOALS = [
    { id: "communication", name: "Improve communication", tags: ["vocabulary", "conversation", "storytelling", "communication", "speaking", "listening"], categories: ["language"] },
    { id: "confidence", name: "Build confidence", tags: ["confidence", "courage", "shyness", "speaking", "show-and-tell", "resilience", "greetings", "frustration-tolerance"], categories: ["emotional", "social"] },
    { id: "problem-solving", name: "Encourage problem-solving", tags: ["problem-solving", "flexible-thinking", "planning", "experiment", "invention"], categories: ["cognitive", "creativity"] },
    { id: "bedtime", name: "Establish a bedtime routine", tags: ["bedtime", "sleep", "relaxation", "calm"], categories: ["habits", "mindfulness"] },
    { id: "screen", name: "Ease screen-time transitions", tags: ["screen-transitions", "patience", "self-control", "emotional-regulation", "independent-play"], categories: ["emotional", "habits"] },
    { id: "fine-motor", name: "Improve fine motor skills", tags: ["fine-motor", "pincer-grip", "writing-readiness"], categories: ["physical"] },
    { id: "emotions", name: "Develop emotional vocabulary", tags: ["emotional-vocabulary", "naming-emotions", "empathy", "emotional-regulation"], categories: ["emotional"] },
    { id: "independent-play", name: "Encourage independent play", tags: ["independent-play", "imagination", "pretend-play", "art", "construction"], categories: ["creativity"] },
  ];

  LS.COACH_SCENARIOS = [
    { label: "Tantrums", prompt: "My child has big tantrums when they don't get what they want. What can I do in the moment and afterwards?" },
    { label: "Screen time", prompt: "Turning off the TV or phone always ends in crying. How can I make screen-time endings easier?" },
    { label: "Bedtime", prompt: "Bedtime takes over an hour and my child keeps getting up. How do I build a calmer routine?" },
    { label: "Picky eating", prompt: "My child refuses vegetables and most new foods. How do I handle meals without fights?" },
    { label: "Hitting", prompt: "My child hits or bites when frustrated, especially with other children. What should I do?" },
    { label: "Sharing", prompt: "My child won't share toys with friends or cousins. How much should I expect at this age?" },
    { label: "School drop-off", prompt: "My child cries and clings at school drop-off. How can I help with separation?" },
    { label: "Shyness", prompt: "My child is very shy with relatives and won't greet anyone. How do I build confidence without forcing?" },
    { label: "Not listening", prompt: "My child ignores instructions and says no to everything. How do I get cooperation without shouting?" },
    { label: "Siblings", prompt: "My children fight constantly. How do I handle sibling conflict fairly?" },
    { label: "School readiness", prompt: "What skills actually matter for school readiness, and how can I support them at home?" },
    { label: "Independence", prompt: "How can I encourage my child to do more things by themselves?" },
  ];

  // Curated answers used when the AI coach is unavailable. Matched by keywords.
  LS.COACH_FALLBACKS = [
    { keys: ["tantrum", "meltdown", "crying fit", "screams"], title: "Tantrums and meltdowns", body:
`### What may be happening
Between 2 and 5, children feel big emotions before they have the brain skills to manage them. Tantrums are common, especially when tired, hungry, or facing a "no".

### What to do right now
- Stay calm and close. Keep your voice low and your words few.
- Keep everyone safe; move breakable or dangerous things away.
- Don't try to reason during the peak. Wait for the storm to pass.

### Words you can use
- "You're really upset. I'm right here."
- "You wanted the biscuit. The answer is still no. You can be angry."
- "When you're ready, we can have a hug."

### What to avoid
- Giving in to stop the tantrum (it teaches tantrums work).
- Shouting, threatening, hitting or shaming.

### A 7-day plan
1. Note triggers: time of day, hunger, tiredness, transitions.
2. Practise Flower and Candle Breathing when calm, every day.
3. Set up a calm-down corner together.
4. Give warnings before transitions ("Two more minutes").
5. Offer small choices during the day.
6. After a tantrum, reconnect and name the feeling.
7. Review what helped and keep it.

### When to seek more support
Talk to your paediatrician if tantrums are very frequent (several a day), last over 25 minutes regularly, involve hurting themselves, or if you feel overwhelmed.` },
    { keys: ["screen", "tv", "phone", "tablet", "youtube", "mobile"], title: "Screen-time transitions", body:
`### What may be happening
Screens are designed to hold attention, so stopping is genuinely hard for young children. Many guidelines suggest limiting screen time for 2 to 5 year olds to about one hour a day of good-quality content, watched together where possible.

### What to do right now
- Give a warning: "Two more minutes, then TV goes to sleep."
- Use a visual timer or "one more episode" rule decided in advance.
- Have the next activity ready and inviting.

### Words you can use
- "It's hard to stop when it's fun. Let's turn it off together."
- "You can choose: you press off or I press off."

### What to avoid
- Ending screens suddenly without warning.
- Using screens as the only way to calm down.

### A 7-day plan
1. Decide a daily screen routine as a family.
2. Use the same warning words every time.
3. Plan a 'what comes next' activity your child enjoys.
4. Practise The Waiting Game for patience.
5. Keep screens out of meals and the hour before bed.
6. Watch together and talk about what you see.
7. Notice and praise smooth transitions.

### When to seek more support
If screen limits lead to extreme distress that affects sleep, eating or daily life, discuss it with your paediatrician.` },
    { keys: ["sleep", "bedtime", "night", "wake up", "nap"], title: "Sleep and bedtime", body:
`### What may be happening
Children aged 3 to 5 generally need about 10 to 13 hours of sleep in 24 hours, including naps. Inconsistent routines, screens, and late dinners can make settling harder.

### What to do right now
- Keep a predictable 20 to 30 minute routine: bath, pyjamas, brush, story, cuddle.
- Keep lights dim and screens off for the last hour.
- Return your child to bed calmly and briefly if they get up.

### Words you can use
- "Our bedtime cards say story next, then lights off."
- "I'll check on you in five minutes."

### What to avoid
- Long negotiations at bedtime.
- Screens as a sleep aid.

### A 7-day plan
1. Fix a bedtime and wake time (even on weekends).
2. Make Bedtime Routine Cards together.
3. Add Body Scan Starfish or Balloon Belly Breaths.
4. Move dinner earlier if possible.
5. Use a 'check-in' promise instead of staying until asleep.
6. Keep the room cool, dark and quiet.
7. Review what helped.

### When to seek more support
See a doctor if your child snores loudly most nights, stops breathing in sleep, is very sleepy during the day, or has frequent night terrors.` },
    { keys: ["eat", "food", "vegetable", "picky", "meal", "fussy"], title: "Picky eating", body:
`### What may be happening
Being cautious about new foods is very common in preschoolers. Most children need many calm exposures before accepting a new food.

### What to do right now
- You decide what and when to serve. Your child decides whether and how much to eat.
- Serve a small amount of a new food next to a familiar one.
- Eat together and enjoy the food yourself.

### Words you can use
- "You don't have to eat it. You can just smell it or touch it."
- "Is it crunchy or soft?"

### What to avoid
- Forcing, bribing with sweets, or making separate meals every time.
- Labelling your child "a bad eater".

### A 7-day plan
1. Offer meals and snacks at regular times.
2. Cook together: Little Chef: Fruit Chaat.
3. Try the Mindful Snack activity.
4. Put one familiar food on every plate.
5. Offer the same new food several times in small amounts.
6. Keep meals screen-free and relaxed.
7. Notice tiny steps (touching, licking) as progress.

### When to seek more support
Talk to your paediatrician if your child is losing weight, gagging or choking often, eats very few foods, or meals cause severe distress.` },
    { keys: ["hit", "bite", "biting", "hitting", "push", "aggress", "kick"], title: "Hitting and biting", body:
`### What may be happening
Young children often hit or bite when frustrated, overwhelmed or unable to find words. It's common and can be taught away with calm, consistent responses.

### What to do right now
- Step in quickly and calmly. Gently block or move your child.
- Attend to the hurt child first.
- Say a short, firm rule.

### Words you can use
- "I won't let you hit. Hitting hurts."
- "You were angry because he took your car. You can say 'Stop! Mine!'"

### What to avoid
- Hitting or biting back "to show how it feels".
- Long lectures or shaming.

### A 7-day plan
1. Note when it happens (tired? crowded? toy conflicts?).
2. Teach the Turtle Technique when calm.
3. Practise words like "Stop" and "My turn" with puppets.
4. Stay closer during known triggers.
5. Praise gentle hands.
6. Read a story about feelings.
7. Review progress.

### When to seek more support
If aggression is frequent, severe, increasing, or causes injuries, consult your paediatrician or a child psychologist.` },
    { keys: ["share", "sharing", "won't share", "toys"], title: "Sharing", body:
`### What may be happening
True sharing develops slowly. Many 3 year olds are still learning that others have wants too. Turn-taking is a more realistic first goal than giving things up.

### What to do right now
- Use turns with a timer rather than forcing immediate sharing.
- Let your child put away 1 or 2 special toys before friends visit.

### Words you can use
- "You can have it for 3 minutes, then it's Riya's turn."
- "When you're done, please give it to your cousin."

### What to avoid
- Snatching toys away to 'make' them share.
- Calling your child selfish.

### A 7-day plan
1. Play Turn-Taking Ball Roll.
2. Use 'my turn / your turn' language daily.
3. Try Puppet Problem-Solving.
4. Model sharing your things.
5. Notice and praise turns.
6. Plan playdates with enough toys.
7. Review.

### When to seek more support
Sharing difficulties alone usually aren't a concern. Seek advice if your child has ongoing difficulty with any social interaction.` },
    { keys: ["separation", "drop-off", "drop off", "clingy", "school cry", "leave"], title: "Separation anxiety", body:
`### What may be happening
Separation worries are a normal part of development, especially with a new school or caregiver. Most children settle with predictable goodbyes.

### What to do right now
- Keep goodbyes short, warm and consistent.
- Always say goodbye; don't sneak away.
- Tell your child when you'll return in terms they understand ("after lunch").

### Words you can use
- "I love you. I'll be back after snack time. Teacher will look after you."
- "It's okay to miss me. I always come back."

### What to avoid
- Long, drawn-out goodbyes or coming back repeatedly.
- Dismissing feelings ("Don't be a baby").

### A 7-day plan
1. Create a goodbye ritual (special handshake).
2. Read stories about school.
3. Practise short separations at home.
4. Use the Brave Steps Ladder.
5. Give a small comfort item if school allows.
6. Talk with the teacher about how your child settles.
7. Celebrate brave mornings.

### When to seek more support
If distress is severe, lasts beyond several weeks, or affects sleep and eating, consult your paediatrician or a child psychologist.` },
    { keys: ["shy", "confidence", "greet", "won't talk", "quiet"], title: "Shyness and confidence", body:
`### What may be happening
Some children are naturally slow to warm up. That's a temperament, not a problem. Confidence grows when children feel safe and are not pushed.

### What to do right now
- Give warm-up time in new situations.
- Let a wave or smile count as a greeting.
- Don't label them as "shy" in front of others.

### Words you can use
- "You can say hello when you're ready."
- "You looked at Aunty and smiled. That was friendly."

### What to avoid
- Forcing hugs, greetings or performances.
- Comparing with siblings or cousins.

### A 7-day plan
1. Practise greetings with toys.
2. Do a Mini Show-and-Tell at home.
3. Try the Brave Steps Ladder.
4. Arrange one small, familiar playdate.
5. Praise effort, not outcome.
6. Give your child small responsibilities.
7. Review.

### When to seek more support
Seek advice if your child does not speak at all in some settings over weeks, or if shyness strongly limits daily life.` },
  ];

  LS.COACH_GENERIC_FALLBACK = {
    title: "General guidance",
    body:
`### A calm approach that works for most challenges
- **Connect before correcting.** Get down to your child's eye level and name their feeling.
- **Keep instructions short.** One step at a time, said once, calmly.
- **Offer limited choices.** "Shoes or socks first?"
- **Give warnings before transitions.** "Two more minutes, then bath."
- **Notice the good.** Describe what your child did well.
- **Stay consistent.** Same response, same words, every time.

### What to avoid
Shouting, threats, physical punishment, shaming or comparing with other children.

### When to seek more support
If you're worried about your child's development, behaviour or wellbeing, talk to your paediatrician. You know your child best.`,
  };

  LS.RESOURCES = [
    { id: "positive-discipline", title: "Positive discipline in 5 ideas", body: [
      "Connection first: a child who feels understood is more likely to cooperate.",
      "Be kind and firm at the same time: 'I know you want to stay. It's time to go.'",
      "Use natural and related consequences, not punishment: if paint goes on the wall, we clean it together.",
      "Teach the skill you want to see, when everyone is calm.",
      "Repair after conflict: apologise to your child when you get it wrong. It teaches them how.",
    ]},
    { id: "screen-guidance", title: "Screen time for young children", body: [
      "The World Health Organization recommends no sedentary screen time for under-2s and no more than 1 hour a day for 2 to 4 year olds. Less is better.",
      "Co-watch and talk about what you see.",
      "Keep screens out of meals and the hour before bed.",
      "Avoid fast-paced content and autoplay where possible.",
    ]},
    { id: "sleep-guidance", title: "How much sleep do children need?", body: [
      "Ages 1 to 2: about 11 to 14 hours in 24 hours (including naps).",
      "Ages 3 to 5: about 10 to 13 hours.",
      "Ages 6 to 12: about 9 to 12 hours.",
      "A consistent bedtime routine helps more than any single trick.",
    ]},
    { id: "milestones", title: "Every child develops at their own pace", body: [
      "Milestones are ranges, not deadlines. Children often race ahead in one area and take their time in another.",
      "Talk to your paediatrician if your child loses skills they had before (for example, stops speaking words they used), doesn't respond to their name, or if you have a persistent worry.",
      "In India, early intervention is available through government District Early Intervention Centres (DEICs) under the RBSK programme, and through paediatricians and developmental specialists.",
      "Trust your instincts. Asking early is never wrong.",
    ]},
    { id: "body-safety", title: "Body safety basics", body: [
      "Teach correct names for body parts.",
      "Explain that private parts are private, and no one should touch them except to keep them clean or healthy, with a parent present.",
      "Teach 'No secrets about touching'—surprises are okay, secrets that feel bad are not.",
      "Name trusted adults your child can tell anything to.",
    ]},
    { id: "parent-wellbeing", title: "Looking after yourself", body: [
      "Parenting is hard work. Feeling tired, frustrated or overwhelmed is common.",
      "Short breaks, sleep, and support from family or friends matter.",
      "If you feel persistently low, anxious, or worried you might hurt yourself or your child, please reach out: Tele-MANAS 14416 offers free mental health support in India, 24 hours a day.",
    ]},
  ];
})();
