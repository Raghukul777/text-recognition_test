# Important points and why they are used (src Python files)

This note explains the main ideas in each Python file under `src/` and the reason each major part exists.

## 1) `src/main.py`

- **Single entry point with modes (`train`, `validate`, `infer`)**  
  Reason: one script can handle full model lifecycle without separate programs.

- **`FilePaths` class for shared paths**  
  Reason: avoids hardcoded path strings scattered everywhere and keeps outputs consistent.

- **Fixed input height (`32`) and controlled width (`128` word mode, `256` line mode)**  
  Reason: neural networks need consistent tensor shapes for stable training; line mode needs more width.

- **Training summary JSON (`summary.json`)**  
  Reason: stores train loss, CER, and word accuracy history for tracking progress and debugging.

- **Early stopping logic (`no_improvement_since`)**  
  Reason: prevents overtraining and saves compute when validation error stops improving.

- **Validation with CER and word accuracy**  
  Reason: CER gives character-level quality; word accuracy gives strict whole-word correctness.

- **`editdistance` package for CER**  
  Reason: standard Levenshtein distance is a robust way to measure recognition errors.

- **Decoder choice via CLI (`bestpath`, `beamsearch`, `wordbeamsearch`)**  
  Reason: enables speed vs accuracy tradeoff without code changes.

- **Save `charList.txt` and `corpus.txt` during training**  
  Reason: inference and language-aware decoding must use exactly the same character/corpus setup.

## 2) `src/model.py`

- **TensorFlow v1 graph mode (`disable_eager_execution`)**  
  Reason: this project is built around TF1 placeholders/sessions and CTC decoding APIs.

- **Pipeline: CNN -> BiLSTM RNN -> CTC**  
  Reason: CNN extracts visual features, BiLSTM models sequence context, CTC aligns variable-length text without frame-level labels.

- **`is_train` placeholder + batch norm update ops**  
  Reason: batch normalization behaves differently in train/infer; update ops must run during training.

- **Input placeholder shape `(None, None, None)`**  
  Reason: supports variable batch size and variable image widths.

- **Multiple CTC decoders**  
  Reason:
  - BestPath: fastest baseline.
  - BeamSearch: better sequence decoding quality.
  - WordBeamSearch: adds dictionary/corpus constraints for language-consistent output.

- **Sparse ground-truth labels (`to_sparse`)**  
  Reason: CTC loss expects sparse labels for variable-length sequences.

- **Sequence length as width/4**  
  Reason: CNN pooling downsamples time dimension, so CTC must get reduced sequence length.

- **Optional probability calculation (`exp(-ctc_loss)`)**  
  Reason: gives confidence-like scores for recognized text.

- **Checkpoint restore/save behavior (`must_restore`)**  
  Reason: ensures inference does not silently run with untrained weights.

## 3) `src/preprocessor.py`

- **Input validation assertions**  
  Reason: blocks invalid option combinations early (for example dynamic width with augmentation).

- **`_truncate_label` for CTC compatibility**  
  Reason: very long labels (especially repeated chars) can cause impossible alignments and unstable gradients.

- **Data augmentation (blur, dilate, erode, contrast/noise/invert, affine)**  
  Reason: improves robustness to handwriting and scanning variations.

- **Line-mode synthesis (`_simulate_text_line`)**  
  Reason: creates line-like training samples from word images to train line reading.

- **Dynamic width + optional padding**  
  Reason: keeps aspect ratio during inference and avoids over-squashing text.

- **Width aligned to multiple of 4**  
  Reason: matches model downsampling structure, avoiding shape mismatches.

- **Transpose + normalization to around [-0.5, 0.5]**  
  Reason: puts image in expected time-major orientation and value range for stable network behavior.

## 4) `src/dataloader_iam.py`

- **IAM-specific parser for `gt/words.txt`**  
  Reason: converts IAM metadata into direct image path + ground-truth text samples.

- **Ignore known broken IAM samples**  
  Reason: prevents training/validation crashes from corrupted images.

- **Automatic character set extraction (`char_list`)**  
  Reason: model output classes must match all characters present in data.

- **Train/validation split (default 95/5)**  
  Reason: keeps a held-out set for objective evaluation during training.

- **Different batching rule for train vs validation**  
  Reason:
  - train uses full batches for consistent optimization behavior.
  - validation allows smaller final batch so all samples are evaluated.

- **Optional LMDB backend (`fast=True`)**  
  Reason: reading many tiny image files is slow; LMDB gives much faster random access.

## 5) `src/create_lmdb.py`

- **One-time conversion of PNG dataset to LMDB**  
  Reason: speeds up future data loading significantly.

- **Store grayscale image arrays (pickled) keyed by file basename**  
  Reason: compact format and quick retrieval path compatible with the data loader.

- **Large `map_size` (2GB)**  
  Reason: reserves enough LMDB space for IAM images.

## Practical takeaway

- The project is designed around **sequence recognition with CTC**, where image width maps to time steps.
- Preprocessing and shape handling are tightly coupled to the model architecture (especially the /4 time downsampling).
- Training quality depends heavily on:
  1. good augmentation,
  2. correct label-length handling for CTC,
  3. a reliable decoder choice for your use case.
- For speed on IAM, LMDB is an important optimization.