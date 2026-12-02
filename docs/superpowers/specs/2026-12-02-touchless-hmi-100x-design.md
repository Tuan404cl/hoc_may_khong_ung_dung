# Design Spec: Touchless HMI Virtual Mouse & 5-Model ML System (100x Upgrade)

**Date:** 2026-12-02  
**Project:** Real-Time Hand Gesture Recognition for Touchless Computer Interaction (VNU-UET HMI)  
**Architecture Chosen:** Approach A — Modular + Single-Source-of-Truth Builders

## 1. Fixed Course Constraints
- Preserve 100% of VNU-UET HMI course requirements (`yeu_cau_can_dat_duoc.jpg`):
  - 6-step engineering workflow.
  - 10 orthogonal natural hand pose classes (`POSE_CLASSES` 0..9).
  - 5 independent ML model modules (`knn`, `dt`, `nb`, `lr`, `svm`).
  - Full metrics (`Accuracy`, `Precision`, `Recall`, `F1`, `Confusion Matrix`) + deep data, model, evaluation, and error explanations.
  - All 4 deliverables: Source code + guide, Experimental report, Presentation slides, Demo/video.
- Zero new external dependencies beyond existing installed packages.
- Keep all existing CLI entrypoints backward-compatible.

## 2. Four Upgrade Pillars
1. **Zero-Leakage Dataset & 66-D Rotation/Mirror-Invariant Features (`src/features.py`, `src/download_dataset.py`, `src/collect_data.py`):**
   - Gram-Schmidt anatomical palm basis $(\mathbf{u}, \mathbf{v})$ for $\pm 35^\circ$ wrist-tilt and left/right mirror invariance.
   - 66 features: 40 palm-frame coords (`LM1..LM20`), 5 binary finger states, 10 joint flexion cosines ($\cos\theta$), 11 normalized geometric distances & pinch ratios.
   - 6,000 samples across 50 strictly disjoint `skeleton_group_id`s to eliminate skeleton leakage.
   - Guided webcam calibration wizard (`--burst`, `--retrain`).
2. **Paper-Grade ML Evaluation & Real Error Diagnostics (`src/models/*`, `src/analysis.py`, `src/evaluate_all.py`):**
   - `StratifiedGroupKFold` (5-fold CV `mean ± std`) + unseen-group 20% test split + calibrated `SVC(probability=True)`.
   - Hyperparameter curves, 3-tier Feature Ablation (`40D -> 56D -> 66D`), Permutation & Gini Feature Importance, 2D PCA/t-SNE, Misclassified Skeleton Gallery, Pareto Accuracy-vs-Latency + McNemar's test, and One-Euro vs EMA benchmark.
3. **Upgraded Real-Time HMI Control (`src/smoothing.py`, `src/controller.py`, `src/virtual_mouse.py`):**
   - `OneEuroCursorSmoother` default + toggleable paper EMA ($\alpha=8$).
   - Active ROI box (`14%` margins), `palm_ref`-normalized swipe/scroll/zoom thresholds, ML Confidence Gating (`0.60`), Pinch-Anchor Lock, Hand-Loss Grace Period (`0.15s`), `time.monotonic`, and lazy OS backend initialization when switching out of `--dry-run`.
4. **High-Impact Floating UI & Single-Source-of-Truth Deliverables (`src/floating_ui.py`, `src/demo_recorder.py`, `src/build_deliverables.py`):**
   - 5-Model Live Arena, circular Hold Progress Ring, Active ROI overlay, 4-tab UI including ISO 9241-9 Fitts's Law Sandbox, `REC` MP4 recorder, and Mini-HUD mode.
   - Automated `demo_hud_preview.png`, `demo_showcase.mp4`, `demo_showcase.gif`, and synchronized `.md`, `.docx`, `.pptx` (with Speaker Notes), and `QNA_BAO_VE.md`.
