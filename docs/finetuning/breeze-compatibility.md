# Breeze compatibility

The implementation targets rho-tts 6b7e6b9b1d8b45844e0379cfd465acd7c4e54144, the inference checkout ca632ce6c4d05f7985da4eab29b1a5d445b43f7b, weights ee9fc7cf3ea481e1b1cb3a0aef13038efbb68fb5 and Instavar trainer 7d87c54fbf346cfe31d9786aad5a2918e08f1c7d. The trainer vendors a different inference revision (d76819fa). Model identity and worker-side reload checks are required across that boundary.

BreezeTTS._build_request normally reads the instruction from the constructor. Its ref_edit_tata template encodes reference transcript, reference codec frames with EOS, then instruction delimiters and target text. Standard CFG uses the clone-only negative branch. The optional dual-guidance path has separate plain, reference and instruction branches. Keep these templates and CFG in upstream inference.

BaseTTS normally levels each generated segment before validation and writes attempt evidence per segment. The research worker captures one provider return directly and scores the persisted mono float WAV. Each candidate has one exact transcript, one instruction and one attempt seed.

Instavar training.real_data drops extra fields. training.supervised_example assumes a single audio EOS. models.breeze expands labels at *every* codec placeholder and EOS. The trainer patch preserves reference embeddings while masking all their expanded codebook and EOS targets. The ordinary trainer remains available for the feasibility run. training.real_lora writes optimizer, scheduler, RNG and adapter receipts and requires a clean checkout. Resume uses the existing compatible run configuration. training.select_checkpoint selects by validation loss.

The model licence covers research derivatives and requires explicit speaker permission. Store audio and consent outside Git. [Pinned model licence](https://huggingface.co/BreezeBlue/Breeze-TTS-2/blob/ee9fc7cf3ea481e1b1cb3a0aef13038efbb68fb5/LICENSE)

The available GPU is a 12 GB RTX 3060. A 24 GB+ training run, model-quality results, and local adapted inference remain empirical gates.
