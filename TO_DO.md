# ASL Project — Progress and Next Steps

**Current state.** The local SignAI app can record or upload one ASL sign, compare it with templates for 16 signs, and show the result in English, French, or Arabic. It can read the result aloud when the browser has a matching local voice. A real upload and a simulated webcam recording were verified. The rejection cutoff and physical-device checks are still pending.

## Recognition commits

- **`a062fb8` — Normalization and DTW.** Kept 21 wrist-centered landmarks for hand shape and added a 22nd point per hand for wrist position in shared coordinates. Regenerated 64 normalized arrays. Added Dynamic Time Warping (DTW) to match clips recorded at different speeds, with a leave-one-clip-out evaluation command.
- **`a01247a` — Tracking and recognition.** Improved MediaPipe hand tracking, corrected the coordinate scale for each video’s aspect ratio, and tuned DTW to emphasize fingertip spacing while still using wrist motion. Added landmark overlays for diagnosis. Rebuilt `processed/` and `normalized/` from the existing 64 videos in `data/`. Accuracy on those clips improved from 22/64 to 52/64 after tuning. The separate footage check scored 24/32. `stop` (0/4) and `yes` (1/4) remain weak on the project clips.

## SignAI integration

The SignAI integration adapts the React camera UI and FastAPI structure from the supplied `signai` folder. The API uses this project’s MediaPipe model, normalization functions, and ASL templates. `api/translation.py` maps the predicted label to the selected language. The browser handles speech playback.

```text
Build templates
  data/ → build_landmarks.py → processed/ → normalize_landmarks.py → normalized/

Recognize a clip
  CameraPreview.jsx or upload → main.jsx → api/main.py
    → build_landmarks.py → normalize_landmarks.py
    → recognize_dtw.py (reads normalized/)
    → api/translation.py → main.jsx → display or speech
```

## What’s left

1. [ ] Test camera recording, upload, and speech on a physical device. Check permission denial and unavailable voices.
2. [ ] Review the `stop` and `yes` overlays. Collect more examples of those signs from different signers.
3. [ ] Collect other signs, ordinary gestures, and empty frames for `unknown` testing.
4. [ ] Split recordings into templates, validation, and final test sets. Keep signers separate across splits where possible.
5. [ ] Extract and normalize the new clips. Restart the API after updating the template library.
6. [ ] Set `ASL_MAX_DISTANCE` using validation clips. Measure known-sign accuracy and how often unfamiliar signs are accepted on the final test set.
7. [ ] Run the Python tests and frontend build after the remaining changes. Record final results in [README.md](README.md).
