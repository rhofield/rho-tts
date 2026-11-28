# Run a Breeze research job

Use the local **Voice fine-tuning** Studio tab or the rho-tts finetune CLI. Install this checkout in the orchestration environment with `python -m pip install -e '.[finetuning,ui]'`. The worker uses its isolated Breeze and validation dependencies. Use a separate Python 3.11 Linux environment on the training machine. Keep private recordings, classifiers, consent records and checkpoints outside Git.

## First GPU run

Use a 24 GB+ CUDA host for initial feasibility. Create separate train and validation JSONL files containing one consented short WAV each, with rows of the form `{"audio":"/absolute/path.wav","text":"Exact words."}`. Use distinct transcripts. The smoke stops after one update, resumes from that checkpoint, verifies the adapter in a fresh process, merges it, and synthesises a third utterance. BASE_SNAPSHOT is the Hugging Face snapshot directory named for the pinned revision in the [compatibility note](breeze-compatibility.md).

```bash
git clone https://github.com/instavar/breeze-tts2-finetuning "$TRAINER"
git -C "$TRAINER" checkout 7d87c54fbf346cfe31d9786aad5a2918e08f1c7d
python3.11 -m venv "$TRAIN_ENV"
"$TRAIN_ENV/bin/pip" install -r "$TRAINER/requirements.txt" torchcodec
rho-tts finetune spike --trainer "$TRAINER" --python "$TRAIN_ENV/bin/python" \
  --model "$BASE_SNAPSHOT" --train-manifest "$TRAIN_JSONL" --validation-manifest "$VAL_JSONL" \
  --output "$NEW_SMOKE_DIR" --consent-record "$CONSENT_RECORD" --unseen-text "$NEW_SENTENCE"
```

## Generate and freeze

Use Voices to import the reference and its checked transcript. Select a trusted classifier calibrated for that speaker and record the applicable research permission. Calibrate speaker and accent limits on a small development job. Vary teacher CFG and seed across development jobs and listen before fixing the study settings. The default pilot provides 15 distinct utterances. For larger duration targets, pass a file of new utterances with --texts and set --minutes. The matched preset renders all six deliveries per sentence. The balanced preset retains a matched training sentence and uses neutral plus a rotating delivery for other training texts.

```bash
rho-tts finetune plan --voice "$VOICE_ID" --consent-record "$CONSENT_RECORD" \
  --classifier "$CLASSIFIER" --min-similarity "$SIMILARITY" --accent-threshold "$DRIFT" \
  --cfg-scale 4 --seed 42 --expression-preset matched
rho-tts finetune generate "$JOB"
rho-tts finetune review "$JOB"
rho-tts finetune review "$JOB" --sample "$SAMPLE" --decision accept --note "Checked against the exact direction"
rho-tts finetune freeze "$JOB"
```

JOB is the ID printed by plan. Review each eligible retained WAV for exact words, delivery, clicks, noise, truncation and unintended pauses. Reject mismatches explicitly. Eligible clips without a decision block freezing. Failed validator dependencies stop generation so the operator can fix the installation and resume. Failed measured checks allow up to three seeded attempts. Completed candidate directories survive cancellation and restart. All attempts stay in the local job. The portable training bundle contains selected evidence and rejection decisions.

When Studio applies noise cleanup or loudness leveling, it checks the processed WAV again for signal quality, transcript accuracy, speaker similarity and accent drift. If a check fails, adjust the processing options and retry. The bundle records the checks and hashes for both the reviewed original and the processed WAV.

## Train locally or remotely

Freeze the [evaluation protocol](evaluation-protocol.md) before comparative training. B and C receive the same reference, target recordings and optimisation settings. B receives a fixed neutral direction during training. C uses the recorded teacher instruction. The paired probe fits two reviewed renditions of one text, reports correct/swapped likelihood gaps for the base and adapted model, and blocks C if the registered gap is missed.

```bash
rho-tts finetune protocol "$JOB" protocol.json
rho-tts finetune train "$JOB" --trainer "$TRAINER" --python "$TRAIN_ENV/bin/python" \
  --model "$BASE_SNAPSHOT" --steps 100 --save-every 10
```

For remote training, export to a new private directory and transfer it over an encrypted connection to the authorised host. The export includes the conditioning recording and transcript. The independent evaluation recording stays local.

```bash
rho-tts finetune export "$JOB" "$EXPORT"
# On the training host, after transfer
rho-tts finetune train-bundle "$EXPORT/dataset" "$EXPORT/runs" --trainer "$TRAINER" \
  --python "$TRAIN_ENV/bin/python" --model "$BASE_SNAPSHOT"
```

Return runs/inputs.json and the two runs/{B,C}/model/ directories to the same relative locations in the local job. Retain trainer receipts and checkpoints on the authorised host for reproducibility. Remove temporary cloud copies according to the speaker's retention agreement.

Use `rho-tts finetune cancel "$JOB"` to request cancellation and rerun the same stage to resume. For standalone remote training, interrupt the process and rerun with the same paths, dataset and settings. Training resumes from the latest complete checkpoint and archives interrupted checkpoint writes. Use a new run directory when changing configuration.

## Register and roll back

After blinded scoring passes, approve the checkpoint in the UI or run `rho-tts finetune register "$JOB" --approve`. Registration starts a fresh Breeze worker and checks the loaded adapter at CFG 1 and 4. Generate lists the resulting model with its source voice. Select the original Breeze model to roll back. For Python generation, pass the registered directory as adapter_path along with the original reference, transcript and requested instruction to the Breeze factory.
