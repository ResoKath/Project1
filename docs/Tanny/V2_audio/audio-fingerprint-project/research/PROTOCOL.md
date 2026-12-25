# Locked before any test recording was scored (2026-12-25)

- **Task:** find when known spots air in a 30-minute recording. 40 spots in the catalogue, 20 air once, 20 never air.
- **Primary method:** `order` in `final.py`, block 4 frames (0.26 s), context 8 s. Chosen on dev only.
- **Main comparison:** t-norm with the other 39 spots (`tnorm39`), the strongest known technique on dev, and plain `dense`.
- **Conditions:** 10 (`exp2.HARD`) x spot length 3 s and 6 s x 5 test seeds. Extra stress: `cut`, `cut+talk10`, `sib`.
- **Data:** dev and test share no track, no dataset folder and no speaker.
- **Threshold:** one number per method: the lowest value with at most 5% false hits pooled over all 10 dev conditions and both lengths (dev seeds 0-2). Then frozen.
- **Reported:** recall and false share at that frozen threshold; mean, SD across the 10 conditions, worst condition; median [Q1-Q3] over seeds.
- **A win** means higher mean recall AND lower SD at a false share of at most 5-10% on test. If t-norm is as good, say so.
