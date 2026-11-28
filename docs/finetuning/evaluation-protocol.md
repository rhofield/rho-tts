# Locked Breeze evaluation

Before training, set the primary benefit, minimum worthwhile improvement, regression margins, listener and text coverage, and inference seeds. These values illustrate the JSON format. Calibrate them on development data.

```json
{
  "primary": "adherence",
  "improvement": 0.25,
  "wer_margin": 0.02,
  "naturalness_margin": 0.25,
  "adherence_margin": 0.1,
  "minimum_similarity": 0.75,
  "minimum_listeners": 3,
  "minimum_texts": 10,
  "seeds": [1701, 1702]
}
```

Primary options are blinded instruction adherence (1–5 points), stability (reduction in within-text similarity variance across styles and seeds), and resemblance (increase in mean similarity to an independent real recording). Resemblance requires an extra JSON field named holdout containing the path to consented, previously unused real speech. For a minimum of ten test texts, plan at least fifty distinct utterances. The default pilot has three test texts.

Keep the final text and direction pairs outside development and checkpoint selection. The planner assigns texts before rendering, removes near-duplicate texts and reserves different instruction wording for the final split. The final schedule uses every planned test item, including directions whose teacher rendition failed review. Training selects by minimum validation loss. Final evaluation locks the selected checkpoints, checks the worker's actual base revision, adapter weights and adapter manifest for each new recording, and reuses completed matched outputs only under the same lock.

Run `rho-tts finetune evaluate "$JOB"`. Give each listener only the resulting pack directory. Each listener should use a distinct identifier, rate every listed clip from 1 to 5 for adherence to the displayed instruction and naturalness, and return their own copy of ratings.csv. Keep the private key and model-labelled outputs away from listeners. Higher ratings indicate closer adherence and more natural delivery.

Run `rho-tts finetune score "$JOB" listener1.csv listener2.csv listener3.csv` after ratings are final. The scorer uses matched texts, seeds and ratings from complete listeners. It uses 1,000 paired bootstrap resamples of texts and listeners, with two-sided 95% percentile intervals. Bounds apply individually to each metric and are exploratory on tiny panels. Promotion requires the lower bounds to clear the primary threshold, the WER, neutral-naturalness and adherence margins, and the per-style identity floors. An upper bound below a required threshold or a silent or clipped recording from the experimental adapter fails the comparison. Insufficient coverage, an unusable recording from the base or control model, or an unresolved boundary is inconclusive. Both outcomes block registration. Scoring is final for the job.
