# Physics-Grounded Injury Prediction: A Sim-to-Real Pipeline for MLB UCL Injury Forecasting

**Author:** Carlos Vega
**Status:** Draft v0.2
**Last updated:** 2026-07-21

## 1. Motivation

Most injury prediction models in professional sports are trained on the small pool of real, documented injuries — which means they're data-starved by construction. Rare mechanisms, edge-case body compositions, and unusual load histories are underrepresented or missing. This is the same "data availability gap" that plagues surgical robotics (not enough labeled surgical procedures to train on), rare-disease diagnostics (not enough imaging), and sim-to-real robotics broadly.

This project tests a physics-first alternative: use a musculoskeletal physics simulator to generate a large synthetic cohort of pitcher-scenarios spanning body types, mechanics, and cumulative workloads. Label each synthetic scenario using biomechanics thresholds from published literature. Train a classifier on the synthetic data using only observable features. Validate against real MLB pitchers with documented UCL reconstruction (Tommy John) surgeries.

The paradigm — physics engine as ground-truth generator, LLM/ML models trained on the synthetic output, real-world validation — is the same paradigm used in modern sim-to-real robotics and by companies like Mantis Biotech. UCL injury prediction is chosen as the demonstration vertical because it has (a) exceptionally clean public ground truth (Statcast + Roegele Tommy John database), (b) a well-characterized mechanistic literature (peak elbow varus torque + cumulative load), and (c) a canonical repeated motion that constrains the simulation problem.

## 2. Hypothesis

A classifier trained exclusively on physics-simulated synthetic pitcher data — with no real injury data in the training set — can predict UCL injury risk in real MLB pitchers at a rate meaningfully better than baseline, using only features observable via Statcast.

## 3. Non-Goals

- Building a production injury-prediction service for MLB teams.
- Novel biomechanics research. The biomechanics literature is well-established; the contribution here is the pipeline, not the physics.
- Beating existing sabermetric TJ prediction models on absolute accuracy. The claim is about the paradigm, not the leaderboard.

## 4. Architecture

Five layers, executed sequentially. The dividing line between physics-internal and externally-observable quantities is the central design constraint and appears explicitly at the boundary between Layers 3 and 4.

**Layer 1 — Ingestion.** Pull real pitcher data from Statcast via pybaseball. Pull documented TJ surgery events from the Roegele database. Normalize into a per-pitcher timeline: date, pitch metrics, cumulative load, outcome label (surgery date or no-surgery).

**Layer 2 — Physics simulation.** A parametric upper-body arm model in MuJoCo (or, as fallback, OpenSim). The model exposes tunable parameters for arm segment lengths and masses, muscle-tendon properties (flexor-pronator strength, UCL stiffness), and joint ranges (shoulder external rotation). One canonical pitching motion is driven through the model, decomposed into the standard six phases.

**Layer 3 — Synthetic cohort generation.** For each synthetic pitcher, sample body parameters and a synthetic training-load history (pitches per outing, days rest, seasonal cumulative count). Run the simulation. Record two disjoint sets of quantities:

- *Internal (physics-only):* peak elbow varus torque, cumulative UCL loading, tendon strain rate. These are ground-truth quantities computed by the simulator and are never shown to the classifier as features.
- *External (observable):* release velocity, extension, arm slot, ground-referenced pitch metrics, pitch count, days rest, cumulative season count. These are the features the classifier will see.

Each synthetic pitcher-scenario is labeled with an injury risk score derived from the internal quantities via biomechanics-literature thresholds (Fleisig, Andrews, ASMI group).

**Layer 4 — Classifier training.** XGBoost (v1), possibly a small PyTorch MLP later. Input: external features only. Output: injury risk. Trained purely on synthetic data.

**Layer 5 — Real-world validation.** Run the trained classifier on real MLB pitchers. Compare predicted risk against actual documented TJ surgeries. Success = model flags known TJ cases at elevated risk in the months preceding surgery.

## 5. Tech Stack

| Layer | Tool | Rationale |
|---|---|---|
| Language | Python 3.11 | Standard for both biomech and ML |
| Physics engine | MuJoCo (primary) / OpenSim (fallback) | MuJoCo is faster, more programmable, and directly transferable to robotics work. OpenSim has more turnkey biomech models. |
| Real data | pybaseball, Roegele TJ database | Public, well-maintained |
| Data manipulation | Pandas, NumPy | Standard |
| ML | XGBoost (v1), scikit-learn | Fast, interpretable, appropriate for tabular |
| Visualization | Matplotlib, Plotly | Standard |
| Demo (optional) | FastAPI backend + React frontend | Leverages existing strengths |
| Packaging | Docker + uv | Reproducibility |
| Repo | GitHub, public | Portfolio artifact |

## 6. Phased Plan

Each phase has a deliverable and a bailout point. Bailout point means: if you stop here, do you still have something shippable? The answer must be yes.

**Phase 0 — Environment & scoping (Week 1)**
- Deliverable: local MuJoCo install, one canned humanoid model loading and rendering. pybaseball pulling one pitcher's season. Roegele database ingested to CSV.
- Bailout: Not yet — nothing to show.

**Phase 1 — Real data pipeline (Week 2)**
- Deliverable: script that produces a per-pitcher timeline with pitch metrics, cumulative load, and TJ surgery label. Exploratory notebook with basic distributions.
- Bailout: A clean public repo of "MLB TJ dataset preparation" is itself a small portfolio piece.

**Phase 2 — Physics model of the pitching arm (Weeks 3–4)**
- Deliverable: parametric upper-body arm in MuJoCo executing one pitching motion. Computes peak elbow varus torque during arm cocking. Matplotlib plot of the torque curve over one pitch.
- Bailout: A working biomechanical simulation of a pitching arm with a computed torque trace is a strong portfolio piece in isolation.

**Phase 3 — Synthetic cohort generation (Weeks 5–6)**
- Deliverable: script that varies body parameters + load histories, runs the simulation N times, outputs a CSV of (external features, internal quantities) rows. Aim for 5,000–20,000 synthetic pitcher-scenarios.
- Bailout: The synthetic dataset itself is publishable — release it on HuggingFace with a small paper-style README explaining the paradigm.

**Phase 4 — Labeling & classifier (Week 7)**
- Deliverable: labeling function grounded in published thresholds. XGBoost trained on external features → risk score. Standard train/val split on synthetic data. Feature importance plot.
- Bailout: Now you have a model. Even without real-world validation, this is a complete end-to-end demonstration.

**Phase 5 — Real-world validation (Weeks 8–9)**
- Deliverable: run classifier on real pitchers, produce a validation report. For a small held-out set of pitchers who had TJ surgery, plot predicted risk over their careers with the surgery date marked. Aggregate metrics: does the model flag known cases at elevated risk before surgery? By how many months?
- Bailout: This is the "does it actually work" moment. If validation is weak, that's still an interesting result to write up honestly.

**Phase 6 — Demo & writeup (Week 10)**
- Deliverable: minimal FastAPI + React demo where a pitcher's Statcast row is input and a risk score + torque-curve visualization comes out. Blog post framing the project as a sim-to-real synthetic data pipeline (not "baseball injury AI"). 60-second Loom.
- Bailout: This is the polish week. Skipping it means the project exists but isn't cold-email-ready.

Total: 10 weeks of evenings and weekends. Realistic budget for someone new to MuJoCo. Halve if you already know the tools; add 2–3 weeks if MuJoCo turns out to be harder than expected.

## 7. Fallback Tiers

If the full plan proves too heavy, three defensible stopping points:

- **Tier 1 — Analytical fallback (2–3 weeks):** Replace MuJoCo with a closed-form spring-mass-damper model of the pitching arm. Compute elbow varus torque analytically from arm segment dynamics. Everything else is identical. Loses "I ran a real physics simulator" credibility but keeps the paradigm intact.
- **Tier 2 — Synthetic-only (5–6 weeks):** MuJoCo + synthetic cohort + classifier trained and evaluated on synthetic data only. Skip real-world validation. Weaker but complete.
- **Tier 3 — Full pipeline (8–10 weeks):** All six phases. Cold-email-ready.

## 8. Success Criteria

**Technical:**
- Synthetic-trained classifier achieves AUC > 0.65 on real MLB pitcher validation (baseline being random ~0.5). Not "beats SOTA," but "meaningfully better than chance using zero real training labels."
- Model flags at least 50% of validation-set TJ cases at elevated risk in the 12 months preceding surgery.

**Portfolio:**
- Public GitHub repo with clean README, architecture diagram, reproduction instructions.
- Blog post positioning the work as sim-to-real / physics-grounded synthetic data.
- Live demo URL.
- 60-second video walkthrough.

**Personal:**
- End with a clear yes/no on whether physics-simulation + ML is a direction to keep pursuing.
- Comfortable enough with MuJoCo to use it in a robotics context afterward.

## 9. Framing for External Communication

The project is presented as a sim-to-real synthetic data pipeline, with UCL injury prediction as the demonstration vertical. This framing matters because:

- It positions the work adjacent to robotics (surgical robotics, manipulation, autonomous vehicles) rather than pigeonholing it as "sports analytics."
- It aligns with Mantis Biotech's actual paradigm (physics engine + LLM + synthetic data) rather than a surface-level "I predicted injuries" pitch.
- It broadens the target set of hiring companies from "sports biomech" to "any team doing sim-to-real or physics-grounded ML."

The one-sentence pitch:

> "I built a pipeline that uses a musculoskeletal physics engine to generate synthetic pitcher-scenarios across a distribution of anthropometrics and workloads, labels each scenario with mechanism-grounded injury risk from published biomechanics thresholds, trains a classifier on the synthetic data using only Statcast-observable features, and validates it against documented Tommy John surgeries — demonstrating that physics-generated synthetic data can produce injury predictors that transfer to real athletes without training on any real injury labels."

## 10. Open Questions

Things I'll need to answer during Phase 0–2:

- Which MuJoCo body model to start from — is there a public upper-body pitching model, or do I need to build one from published segment parameters?
- What's the right level of simulation fidelity? Full musculoskeletal with muscle activations, or rigid-body dynamics with joint torque inputs?
- How much of the "one canonical pitching motion" needs to be data-driven vs. parameterized? Is there public mocap of pitching I can seed with?
- What's the smallest set of internal quantities that reliably distinguishes high-risk from low-risk scenarios per the literature?
- **What does "mechanics" mean in the synthetic cohort?** Section 1 claims the cohort spans "body types, mechanics, and cumulative workloads," but Layer 2 specifies a single canonical motion and Layer 3 only samples body params + load history — no explicit mechanics/technique parameters (arm slot angle, stride length, hip-shoulder separation timing). Decide during Phase 2: is mechanics variation (a) an explicitly sampled set of technique parameters perturbing the canonical motion template, or (b) just an emergent side effect of different body proportions moving through one fixed trajectory, in which case Section 1's wording should be corrected? This matters because technique (not just anthropometrics) is independently implicated in the UCL literature.
- **How is "elevated risk" defined for the Section 8 success criteria?** As written, "flags ≥50% of TJ cases at elevated risk" has no paired false-positive/specificity constraint, so it's satisfiable by flagging everyone. Decide during/after Phase 4, once the shape of the synthetic risk-score distribution is visible: define "elevated" as a fixed percentile band (e.g., top quartile of predicted risk among active pitchers) or a calibrated absolute threshold, and report precision/false-positive rate alongside any recall number in Phase 5.
- **How are "no-surgery" pitchers labeled in the Layer 5 validation cohort, and what's the exposure to survivorship bias?** A pitcher without a recorded TJ surgery may simply not have gotten there yet (right-censoring), not a true negative. Separately, pitchers who accumulate long, high-workload careers are pre-selected for durability (mechanics, genetics, or luck), so cumulative workload as a feature may partly reflect "survived long enough to pitch a lot" rather than "load caused risk." Statcast's 2015 start date also caps how much pre-surgery pitch-tracking history is available for older documented TJ cases. Address during Phase 1 (cohort construction rules) and Phase 5 (name the bias explicitly in the validation writeup, don't just report aggregate metrics).
- **No physics-model calibration/sanity-check step exists.** Layer 2 treats simulator output as ground truth for labeling thousands of synthetic scenarios, but nothing checks simulated peak elbow varus torque against published measured values (e.g., Fleisig et al. report roughly 60–70 N·m in real pitchers) before trusting it. Add a calibration checkpoint at the end of Phase 2 before scaling into Phase 3's cohort generation.
- **Risk score vs. classifier output type is ambiguous.** Layer 3 labels each synthetic scenario with an "injury risk score" (reads as continuous), Layer 4 trains XGBoost with "Output: injury risk," and Section 8 evaluates with AUC (which requires a binary ground-truth label). Somewhere a continuous risk score has to collapse into a binary train/eval label, and that conversion — and its threshold — isn't specified. Resolve during Phase 4 when the labeling function is actually built.
- **Muscle-tendon property sampling ranges are unspecified.** Layer 2 lists flexor-pronator strength and UCL stiffness as tunable parameters, and Layer 3 says to "sample body parameters," but no distribution/range is given. Unlike segment lengths and masses (which have published anthropometric tables to sample from), individual UCL stiffness variation across a population isn't well-characterized in the literature — this could be a real bottleneck in Phase 2/3, not just a detail to fill in later.
- **No planned fallback if the synthetic-to-real gap is large in Phase 5.** Section 2's hypothesis requires zero real injury data in training, and Layer 4 trains purely on synthetic data — worth being explicit that there's no "add a little real data" escape hatch planned if Phase 5 AUC comes in low, since that would break the core claim being tested. Confirm this is intentional (not just unstated) when Phase 5 results are in hand.
- **Per-pitch vs. per-outing simulation granularity for cumulative internal quantities is unspecified.** "Cumulative UCL loading" and "tendon strain rate" (Layer 3) imply aggregation over a synthetic pitcher's whole sampled workload history — but it's not specified whether the simulator is literally re-run once per pitch across a full synthetic season (expensive), or run once for a representative pitch and then combined analytically with the sampled workload (cheaper, but requires justifying the analytical combination). This directly affects Phase 2/3 compute budget and needs to be settled once Phase 2's canonical-motion sim is working.
- **Feature parity between Layer 1 (real) and Layer 3 (synthetic) isn't guaranteed.** Layer 3 names specific external features (release velocity, extension, arm slot, days rest, cumulative season count), but Layer 1 only describes "pitch metrics, cumulative load" generically. For the classifier to transfer, every synthetic external feature needs a literal, matching Statcast-derived field computed the same way in both pipelines — "arm slot" in particular isn't a native Statcast column and would need to be derived from release-position fields consistently on both sides. Nail down the exact feature list and derivation logic once Layer 1's real pipeline (Phase 1) and Layer 3's synthetic output (Phase 3) both exist, and diff them explicitly.
- **No estimate yet of how many validation-set TJ cases will actually have usable data.** Roegele's TJ database goes back decades, but Statcast pitch-tracking only starts in 2015, and Section 8's "flags ≥50% of TJ cases" criterion is statistically meaningless if that N turns out to be very small. Get a quick count during Phase 1 of how many documented TJ pitchers have at least one full season of pre-surgery Statcast data, to know what precision the Phase 5 validation numbers can actually support.

## 11. Decision Points

- At the end of Phase 2, evaluate: is MuJoCo tractable in the time I have? If no, drop to Tier 1 fallback.
- At the end of Phase 4, evaluate: is the synthetic dataset producing meaningful signal at all (do internal quantities correlate with plausible external features)? If not, something is wrong upstream — pause and diagnose before running validation.
- At the end of Phase 5, evaluate: worth the polish week? If the validation result is genuinely interesting (either strong signal or an interesting negative result), yes. If it's mid, ship what you have and move on.
