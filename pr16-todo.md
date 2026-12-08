# PR #16 todo (as of 2026-12-04)

Remaining work on https://github.com/mlcast-community/mlcast/pull/16, in the agreed order. This PR
does step 1 of @sidekock's sequencing (plus quick fixes and the dataset rework); steps 2–5 are
follow-up PRs. Details and commit history: `ldcast-refactor-plan.md`, section 10.

## 0. Verify that the latent diffusion model works
Tests prove the implementation is correct; only a real training and evaluation run shows that it
is good.

Every step also produces a plot or animation that shows what the model is doing, so a passing
check can be inspected by eye:
- [x] **0.0 Plot output for tests:** a pytest option / fixture (e.g. `--plot-dir DIR`, or the
  `MLCAST_TEST_PLOT_DIR` environment variable) that tests use to write figures (PNG) and
  animations (GIF via matplotlib's `PillowWriter`). Without it, plotting is skipped, so CI stays
  fast; CI can optionally run once with it and upload the directory as an artifact.

### 0.1 Fast unit tests (CPU, run in CI), in `tests/models/test_diffusion.py`
- [x] **0.1.1 Oracle denoiser:** a denoiser that returns the true added noise must make
  `DiffusionSampler` recover the clean latent from the last diffusion step (checks schedule,
  `q_sample` and the reverse step).
  *Plot:* animation of the reverse chain from pure noise to the clean latent, next to the target;
  error vs diffusion step.
- [ ] **0.1.2 Analytic Gaussian:** with data ~ N(mu, sigma^2) and the closed-form optimal noise
  predictor, samples have mean mu and variance sigma^2 (checks the stochastic part of sampling).
  *Plot:* histogram of the samples against the target density; sample mean and variance vs
  diffusion step.
- [ ] **0.1.3 `q_sample` statistics:** for unit-variance input, the variance at each step matches
  the schedule, and the last step is close to N(0, 1) for the configured number of steps.
  *Plot:* signal and noise weights (sqrt(alpha_bar_k), sqrt(1 - alpha_bar_k)) vs step for 100 and
  1000 steps, empirical vs theoretical variance, and a strip of one field noised at selected
  steps.

### 0.2 Slow tests on synthetic data (mark `slow`, loose thresholds)
- [ ] **0.2.1 Overfit one batch:** loss close to 0 and near-perfect samples.
  *Plot:* loss curve; target vs sampled forecast.
- [ ] **0.2.2 Moving blob:** future = past shifted by a known velocity; samples move the blob
  correctly (the conditioning is used).
  *Plot:* animation of input frames followed by target frames and several sampled ensemble
  members side by side.
- [ ] **0.2.3 Two outcomes:** the blob moves left or right with 50% each; samples cover both modes
  rather than a blurred average.
  *Plot:* grid of samples; histogram of the blob's displacement across samples (should be
  bimodal).
- [ ] **0.2.4 Shuffled-history control:** shuffling input histories within a batch must clearly
  raise the loss.
  *Plot:* loss with true vs shuffled histories; samples for the same target with the true and a
  wrong history.

### 0.3 Training diagnostics (code in the task modules, values from real runs)
- [ ] **0.3.1 Latent scale:** log latent mean and std from the autoencoder; check whether the
  latents need a scale factor to be roughly unit variance before diffusion.
  *Plot:* histogram of latent values per channel, logged to the experiment logger.
- [ ] **0.3.2 Loss per diffusion step:** log the diffusion loss binned by diffusion step index.
  *Plot:* loss vs diffusion step, one line per epoch, logged to the experiment logger.

### 0.4 Real-data evaluation (outside the test suite)
- [ ] **0.4.1 Baselines:** compare against persistence, ConvGRU and pysteps (extrapolation, STEPS)
  with CRPS, rank histograms and spread-skill, FSS/CSI at several thresholds, and power spectra
  (`mlcast-verification-tools`).
  *Plot:* each metric vs lead time per model; rank histograms; power spectra; animations of a few
  cases showing observations, ensemble members and baselines side by side.
- [ ] **0.4.2 LDCast reference:** compare with the LDCast reference run (`ldcast-dmi`,
  `ldcast-planning/compare_ldcast_histories.py`).
  *Plot:* training curves overlaid; the same case forecast by both models.

## 1. Reply-only answers to Simon's threads (no code)
- [ ] `modules/forecasting.py:587`: noise and diffusion-step sampling already moved out of the
  loss into the training step (`31805be`).
- [ ] `data/forecasting.py:102`: the mask is valid only where every input and target step is
  finite, so scores are restricted to the radar domain.
- [ ] `sequence.py:110` and `:401`: default of `deterministic` vs global `seed_everything`.
- [ ] `sequence.py:382`: fixed-constant normalisation (ask @franchg); document it.

## 2. Architecture fixes (step 1a)
- [ ] `BaseDenoiser` ABC with `forward(noisy, diffusion_step_index, context)`; `DenoiserUNet` as
  one implementation (`net.py:22`, `denoiser.py:55`). Reply on both threads.
- [x] Sampler: `DiffusionSampler` replaced by `DDIMSampler` (`eta`, `n_sampling_steps`) behind a
  `BaseDiffusionSampler` interface; the task module takes a `sampler` factory; the latent diffusion
  config samples deterministically over 50 of 1000 steps. A `diffusers` scheduler can later be
  wrapped as another `BaseDiffusionSampler` (follow-up PR).
- [ ] Noise schedule type configurable: ours is linear in beta (DDPM); LDCast / CompVis latent
  diffusion use linear in sqrt(beta) (`scaled_linear` in diffusers). Needed to match LDCast (0.4.2).
- [ ] Possibly: a `generator` argument on `sample()` for reproducible individual forecasts without
  the global seed.
- [ ] Decide: diffusers-compatible scheduler interface (`add_noise`, `set_timesteps`, `step`,
  `prediction_type`; moves `q_sample` and the reverse step out of the net and sampler) in this PR
  or a follow-up.
- [ ] Decide: note in the plan that the conditioner contract (context on input steps, one
  resolution) should be revisited, e.g. LDCast-style context on forecast steps at several
  resolutions.

## 3. Multi-stage training config (step 1b, @gdepaepe's proposal)
- [ ] `MultiStageExperiment` base; `LatentDiffusionTrainingExperiment` with named stages
  (`autoencoder_stage`, `diffusion_stage`) (`convgru.py:1`, `latent_diffusion.py:150`).
- [ ] Drop the stage-1-only `trainer` property (`latent_diffusion.py:47`).
- [ ] Consistency checks loop over stages (`consistency_checks.py:121`).
- [ ] Fiddlers per stage: `toggle_masking` must not touch the reconstruction stage
  (`fiddlers.py:158`); the channel fiddler also sets output channels (`fiddlers.py:138`).
- [ ] Decide: running a single stage from the CLI here, or in step 2 with checkpoints.

## 4. Config reorganisation (step 1c)
- [ ] ConvGRU subpackage (config, consistency checks, fiddlers) and a latent diffusion subpackage.
- [ ] Decide: where shared code goes (`Experiment`, `MultiStageExperiment`, orchestrator, YAML
  loader, generic fiddlers).
- [ ] Update imports, `config:<name>` names, diagram scripts and pre-commit hooks, README,
  CHANGELOG/UPGRADING.

## 5. Dataset rework (step 1d)
- [ ] One dataset base class that fixes the split; subclasses return a sequence or a
  `(past, future)` pair (`datamodules.py:1`).
- [ ] Leakage: explicit gap between splits, and the same guarantee for
  `SourceDataRandomSequenceDataset` (`latent_diffusion.py:89`).
- [ ] Settle whether a reconstruction sample is exactly one sequence (`reconstruction.py:43`),
  then reply on the thread.

## 6. Wrap-up
- [ ] Remaining reply-only items from others: latent-space task module beyond diffusion
  (@martinbo-meteo); HF `diffusers` for architectures and pretrained models.
- [ ] Check the README's training section, which points to `DiffusionLoss` in
  `models/diffusion/loss.py`.
- [ ] CHANGELOG entry, push, reply to and resolve threads, re-request review from @sidekock.
