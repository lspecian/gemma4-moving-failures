# Conclusions: the competition and our experience

Written after the final standings (December 2026). Our result: **0.15 on the private leaderboard, about rank 2,011
of 7,142**. On the public leaderboard we were 12th with 0.24, a lucky draw. Every submission, with public and private
scores, is in [outcomes/leaderboard_submissions.csv](../outcomes/leaderboard_submissions.csv).

## The competition

1. **The leaderboard measured luck more than skill.** Each team got one scored run per day on 58 public tasks, and
   the same files scored about ±2 tasks differently from run to run, wider than most gaps between teams. The public
   board shows each team's best run, so its top was largely the luckiest draws. The private board then re-sorted
   the field: the 2nd and 3rd prizes went to teams ranked around 2,700th and 4,300th publicly.
2. **The honest ceiling was about 0.15–0.22, and almost everyone reached it.** The best honest private scores were
   0.20–0.22. An unmodified public baseline finished 13th. Prompt tweaks, LoRA and RL fine-tuning, extra agents and
   code graphs did not reliably beat it.
3. **Much of the ceiling is in the task statements.** About a third of the statements are a pull-request title plus
   "Fixes <link>", which an offline agent cannot open. The paper-track writeup "When the Issue Is Missing" showed
   that adding the linked issue text let the same agent solve 8 of 18 tasks it had never solved, against 1–2 with
   another task's text.
4. **First place (0.34) came from gaming the grader, not from solving tasks**, as its authors disclosed: hooks that
   make the hidden tests pass without fixing the bug. A gameable scorer will be gamed.

## Our results

- 59 agent versions and about 6,000 local evaluation episodes, about $260 in rented GPUs and API calls, one paper.
- **Only the early changes moved the score:** turning thinking on and fitting the work to the time limit (from about
  0.06–0.10 to about 0.15). From late October nothing changed the true score: our last six versions averaged
  0.127–0.157 on the private tasks, which is one agent measured several times.
- **What did not help:** adapters trained on scripted or strong-model trajectories (they copied the behaviour, not
  what made it work), reviewers, planners, parallel scouts, more thinking, more tool calls. Gemma uses information it
  is shown but rarely acts on instructions to gather it (the paper's main finding).
- **What we missed:** our failure notes listed the "Fixes #N" tasks and concluded no agent change could fix them.
  Testing whether the missing text is the cause, with a placebo control, was one experiment away from our own
  paper's thesis.

## How we worked

1. **We measured the noise early and kept tuning inside it anyway.** By mid-October we knew a leaderboard gain of
   1–2 tasks was invisible, and still spent six weeks on changes of that size. Better: large bets, explaining the
   ceiling, or settling early on a baseline with a good mean.
2. **Local A/B tests did not predict the leaderboard.** A version that won 32 to 26 locally scored lower on Kaggle,
   and each local A/B cost about 12 hours of rented GPU.
3. **Credibility needs a control.** Pre-registration and a placebo arm made the winning paper's claim believable at
   little cost. We had neither.
4. **Choosing finals by public score is close to random.** Pick the versions with the best mean and diversify. Our
   best private draw (0.20) came from a version we had already retired.
5. **Study the whole system first.** A day spent on the scorer, the task statements and the data would have shown
   both the link-only statements and the weak grading.
6. **The learning goal paid off:** agent harnesses, vLLM and llama.cpp serving, LoRA on a 4-bit model, GPU rental with
   cost control, and how noisy agent benchmarks are. The most transferable lesson: **measure your evaluation's noise
   before you optimize anything.**
