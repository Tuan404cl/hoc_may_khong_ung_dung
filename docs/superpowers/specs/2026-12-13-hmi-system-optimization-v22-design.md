# Touchless HMI System Optimization v2.2 — Short Design Spec

## 1. Intent & Measured Bottlenecks
Keep the validated 11-class, 66-D feature pipeline and 5 trained ML models unchanged while eliminating the primary remaining real-world UX and false-trigger bottlenecks:
1. **`OPEN_PALM_POSE` (ID 7) false positives:** Accounted for 62% of HaGRIDv2 `no_gesture` false detections (`47/76` on LR), 41% of IPN Hand `D0X` active frames (`2,248/5,484`), and 37% of LR holdout errors (`18/49`).
2. **Multi-finger swipe recoil:** Retracting the hand after a 3/4/5-finger swipe (`> 0.4s`) re-anchored `motion_start_pos` and fired an unintended opposite-direction command.
3. **Coarse 2-finger scroll & cursor latency:** Discrete `15px`/`18px` scroll steps and PyAutoGUI cursor movement added unnecessary frame jitter/latency; MediaPipe `INTER_NEAREST` resize degraded small-hand landmark quality, and always running 5-model Live Arena added avoidable CPU work.
4. **Volatile settings:** `HMI Settings` changes were lost on exit.

## 2. Non-Goals
- No changes to the 11 `POSE_CLASSES`, 66-D feature extraction, or retraining of the 5 ML models.

## 3. Approaches Considered & Chosen Design
- **Rejected:** Retraining / changing the 11-class schema or replacing all multi-finger repeats with 1-shot locks (would break repeated Volume/Brightness/Alt+Tab steps).
- **Chosen (Balanced v2.2):**
  1. **Multitasking Confidence Gate (`0.75` for classes `4..8`, keeping `0.60` for core mouse `0..3`)** + **`OPEN_PALM` Geometric Guard** (`mean(f_ext) > 0.30` and `>= 4` fingers with `f_ext > 0.10`).
  2. **Directional Anti-Recoil (`0.90s`):** Allow repeated swipes in the same direction, while suppressing the exact opposite direction for `0.90s` after a swipe triggers (`RECOIL_LOCKED`).
  3. **Smooth Proportional Scroll & Win32 Cursor:** Small deadzone (`4.0px * scale_factor`), fractional accumulator, axis lock (`v`/`h`), configurable sensitivity (`1.0–5.0`), and `user32.SetCursorPos` on Windows (PyAutoGUI fallback).
  4. **Camera & UI FPS:** Windows `CAP_DSHOW` camera open (default fallback), `cv2.INTER_LINEAR` MediaPipe downscale, and `Live Arena` toggle on UI.
  5. **Settings Persistence:** `data/user_settings.json` auto-load/save (CLI flags override when explicitly passed), expanded `HMI Settings` tab + `Reset Defaults` + `PALM-GUARD`/`RECOIL-LOCK` HUD badges.

## 4. Verification Criteria
- Full `pytest tests/ -v` passes 100%, including new tests for `user_settings`, `OPEN_PALM` guard, Multitasking Confidence Gate, Directional Anti-Recoil, Smooth Scroll, and HUD badges.
- Zero-shot `eval_real_world_benchmark --no-download --stage all` confirms reduced IPN `D0X` FPR without degrading `Semantic+Ctrl` accuracy (`<= 3%` drop tolerance).
- Regenerated demo showcase and Word/PPTX/Markdown/QNA deliverables sync cleanly.
