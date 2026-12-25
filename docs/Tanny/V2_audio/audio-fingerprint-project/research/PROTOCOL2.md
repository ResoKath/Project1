# Round 2 plan, final version (2026-12-25). Written before any holdout recording was built or scored

The first draft of the same day named the loss `order` and the normal-law threshold as the main rule. Development data changed both. What changed and why is listed at the end.

## Main system (fixed)
- **Model:** `net.py`, 18,722 parameters. It slides along frequency and time.
- **Our loss (`npc`):** raise the decision statistic on true airings, subject to a limit on wrong clips. The worst wrong scores, searched over other songs, 9 pitches and all start times, may not exceed what luck gives under the normal law. The price of breaking the limit is set by dual ascent.
- **Search:** `final6.py`, uses the decision statistic itself. 17 speeds x 9 pitches.
- **Decision (`self`):** the recording is its own null. A line is fitted to its scores of rank 41-400 against normal quantiles and carried on to 0.1 expected false hits. Never below the formula threshold 6.09. No labels are used and nothing is tuned.
- **Training repeats:** 3 (seeds 0, 1, 2), 900 steps each, same pairs. Results are averaged over repeats.

## Compared with (all on the same recordings)
| Name | What it is | Threshold |
|---|---|---|
| `white` | same method, no training | `self` |
| `trip`, `nce` | same network and data, triplet or InfoNCE loss, 3 repeats | `self` |
| any network + `formula` | normal law alone, 6.09 | formula |
| any network + `sim`, `tnorm` | similarity with one threshold, as neural fingerprints do | frozen on dev at 5% and at 1% false share, separately for 6 s and 3 s |
| `audfprint` | the real landmark program (Shazam type) at the better of densities 70 and 200 on dev | frozen on dev in the same way |
| `audfprint+` | the same program, density 200, with every clip also stored at our 17 speeds and 9 pitches | frozen on dev in the same way |

## Holdout, used once
- 1,115 songs and 40 LibriSpeech test-clean speakers never used before. 5 song sets x 10 conditions x 6 s and 3 s = 100 recordings of 30 minutes, 40 clips each, 20 of them aired once.
- Recordings of one song set share their songs, so the independent sample size is 5.

## Reported
Mean recall, SD over the 10 conditions, worst condition, false hits per recording, false share, median [Q1-Q3] over song sets, and each training repeat.

Also reported: promised against measured false hits of the `self` rule at 0.1, 0.3, 1, 3 and 10 per recording, for every network. The main result stays at 0.1.

## Questions, decided in advance
1. Does `npc` + `self` have higher recall than `trip` + `self` and `nce` + `self`? If not, the report says so.
2. Does `npc` + `self` keep its promise of about 0.1 false hits per recording?
3. How many false hits does each loss give with the formula alone?
4. Is `npc` + `self` better than `audfprint` and than similarity with a tuned threshold, at a comparable false share?
5. Does the `self` rule stay at or below its promise at every level, for every network?

## Known before the holdout
- On 60 dev recordings (repeat 0) triplet with similarity, t-norm over 39 other clips and a tuned threshold gives 0.978 at 3 s against 0.973 for `npc` + `self`. That is a tie, so no claim of higher recall than the best tuned baseline is expected.
- On the same recordings the `self` rule stayed below its promise at all five levels.
- On dev the formula alone gives 3 to 4 false hits per recording with `npc` at 3 s, not 0.1.
- On 6 hard dev recordings `trip` + `self` was close to `npc` + `self` (0.942 against 0.950), so question 1 may well end in a tie.
- The `self` rule was thought up after seeing false hits on 2 dev recordings.

## Changes from the first draft
- `order` (no limit on wrong clips) gave hundreds of false hits per recording, so the limit was added.
- The search used plain similarity and lost true airings, so it now uses the decision statistic.
- That made the false hits of the formula visible, so the `self` rule was added.

- `audfprint+` was added after the holdout recordings had started to be scored but before any holdout result was read. On dev the plain program found nothing after a speed and pitch change, so the comparison would have been unfair to it. Density 200 beat 70 on dev (recall 0.430 against 0.292 at 6 s, 0.342 against 0.262 at 3 s, at 1% false share).

## Not done
- The 2025 pretrained conformer could not be run here.
- No real livestream recordings.
