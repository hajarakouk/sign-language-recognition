# ASL Mini Project

SignAI recognizes one of the 16 ASL signs in the project’s template library. Use the ownership areas below when dividing work among contributors.

## Frontend and camera

| File | Responsibility |
| --- | --- |
| `frontend/index.html` | HTML entry point and React mount element. |
| `frontend/src/main.jsx` | App UI, API health check, video upload, and English prediction display. Sends both uploaded and recorded clips to `/predict`. |
| `frontend/src/CameraPreview.jsx` | Camera permission, preview, recording controls, time limit, and stream cleanup. Passes the finished video file to `main.jsx`. |
| `frontend/src/ResultAudio.jsx` | Playback of bundled ElevenLabs MP3s and the play/pause control below the result. |
| `frontend/src/audio/` | English audio clips named after the ASL template labels. |
| `frontend/src/styles.css` | Layout, mobile styling, camera preview, and focus states. |
| `frontend/package.json`, `frontend/package-lock.json` | Frontend commands, dependencies, and locked versions. |

## API and localization

| File | Responsibility |
| --- | --- |
| `api/main.py` | FastAPI entry point. Validates video uploads, loads the reference templates, runs the shared pipeline, and returns the label, localized text, and DTW distance. |
| `api/translation.py` | English, French, and Arabic display text for the ASL labels. |
| `api/__init__.py` | Python package marker for the API. |
| `requirements.txt` | Python dependencies for the recognition pipeline, API, and API tests. |

## Recognition and data

| File or folder | Responsibility |
| --- | --- |
| `pipeline/build_landmarks.py` | Opens videos, configures MediaPipe, tracks left and right hands, and extracts 21 landmarks per hand per frame. |
| `pipeline/normalize_landmarks.py` | Corrects for video aspect ratio, centers and scales hand shape, and preserves wrist position. Converts raw arrays from `(frames, 2, 21, 3)` to `(frames, 2, 22, 3)`. |
| `pipeline/recognize_dtw.py` | Prepares the features, compares clips across different signing speeds, picks the closest template, and runs offline evaluation. |
| `pipeline/overlay_landmarks.py` | Draws raw landmarks on the original video for tracking diagnostics. |
| `hand_landmarker.task` | Local MediaPipe model shared by the dataset builder and API. |
| `data/<sign>/` | Original labeled videos. The folder name is the sign label. |
| `processed/<sign>/` | Raw landmark arrays generated from `data/`. |
| `normalized/<sign>/` | Normalized reference arrays loaded by the DTW recognizer. |

## Tests and documentation

| File | Responsibility |
| --- | --- |
| `tests/test_build_landmarks.py` | Handedness and tracking continuity. |
| `tests/test_normalize_landmarks.py` | Output shape, wrist motion, missing landmarks, and aspect correction. |
| `tests/test_recognize_dtw.py` | DTW alignment, missing detections, rejection, and holdout behavior. |
| `tests/test_signai_api.py` | Video upload through the real pipeline, translation, invalid uploads, and no-hand handling. |
| `README.md` | Setup, launch commands, workflows, and evaluation results. |
| `DATA_SOURCES.md` | External recording sources and attribution. |
| `TO_DO.md` | Remaining project work. |
| `.gitignore` | Local environments and generated build files excluded from Git. |

## Handoffs

- **Build templates.** `data/` → `build_landmarks.py` → `processed/` → `normalize_landmarks.py` → `normalized/`.
- **Recognize a new clip.** `CameraPreview.jsx` or file upload → `main.jsx` → `POST /predict` → extraction → normalization → DTW → translation → browser display and speech.
- Keep the API and dataset builder on the same extraction and normalization functions. Preserve `NaN` for missing hands in the landmark arrays. Regenerate affected templates when extraction or normalization changes and restart the API to reload them.
- Keep `/predict` and the frontend in sync. The request uses multipart `video` and optional `output_language`. The response contains `label`, `text`, `output_language`, and `distance`. A distance can be `null` when no match can be scored.

## Verification

Run `python -m unittest discover -s tests` for Python changes and `npm --prefix frontend run build` for frontend changes. Run `python -m pipeline.recognize_dtw evaluate` when changing recognition behavior.
