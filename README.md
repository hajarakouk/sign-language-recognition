# ASL Mini Project

## 1. Project goal

SignAI recognizes one of 16 American Sign Language (ASL) signs from the project’s template library. The browser displays the result in English and can play a bundled recording of the word.

The user will:

1. Click **Turn on camera and record**, or click **Browse files** to choose a short video.
2. If recording, perform one sign, then click **Stop and analyze** or wait for the eight-second limit.
3. Read the prediction and use **Play audio** under the result to hear it.

The project runs locally on the computer. It does not need a paid API, an LLM, or RAG.

## 2. Required tools

The project uses Python and these libraries:

- **OpenCV** opens videos, reads their frames, and accesses the camera.
- **MediaPipe** finds 21 landmark points on each hand in every frame.
- **NumPy** stores the hand movements in `.npy` files.
- **FastAPI** exposes the existing ASL pipeline to the React frontend.
- **Bundled audio clips** let the browser play each recognized sign offline.

MediaPipe uses the included `hand_landmarker.task` model locally. It is not a web API.

## 3. Install the tools

Open a terminal inside this project folder. Run these commands one at a time:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## 4. Build the video dataset — expanded

The project contains 64 short videos for the following sixteen ASL signs:

- Hello
- Morning
- Night
- Bye
- Fine
- Thank you
- Yes
- No
- Please
- Sorry
- Help
- Stop
- Eat
- Drink
- Water
- Bathroom

Each sign has its own folder inside `data/`, and each folder contains four example videos.

Their source files, attribution, and the dataset's declared MIT license are
documented in [`DATA_SOURCES.md`](DATA_SOURCES.md).

## 5. Extract hand landmarks — complete

The existing script is:

```text
pipeline/build_landmarks.py
```

Run it with:

```bash
python pipeline/build_landmarks.py
```

This script:

1. Opens every video with OpenCV.
2. Reads the video frame by frame.
3. Sends each frame to MediaPipe.
4. Tracks hands across frames, using wrist position and handedness confidence to keep the left and right slots consistent.
5. Saves one landmark sequence as a `.npy` file for each video.

All 64 videos were processed successfully. Their NumPy files are stored in the matching folders inside `processed/`.

The main project folders are:

```text
data/       Original videos, organized by sign
processed/  NumPy landmark files created from the videos
pipeline/   Python scripts that process and recognize signs
```

## 6. Normalize the landmarks — complete

Run the normalization script from the project root.

```bash
python pipeline/normalize_landmarks.py
```

The script reads `.npy` files from `processed/` and mirrors the folder structure in `normalized/`. Each output has shape `(frames, 2, 22, 3)` with left and right hand slots. The first 21 points describe hand shape relative to each wrist and are scaled by that hand's median palm length. The last point records wrist position using a shared origin and scale for the clip. This preserves wrist movement and lets the recognizer recover the offset between the hands by subtracting their wrist positions. Missing hand slots contain `NaN`.

The default dataset uses source video dimensions in `data/` to put the x and y coordinates in the same units. For a custom dataset, pass `--videos PATH` with its source videos and the same label folders and filenames.

To inspect detections in a clip, draw the raw landmarks on the original video.

```bash
python -m pipeline.overlay_landmarks data/hello/clip_01.mp4 processed/hello/clip_01.npy hello-overlay.mp4
```

## 7. Recognize a word with DTW

**Dynamic Time Warping (DTW)** aligns clips recorded at different speeds. The recognizer mirrors clips to a common dominant-hand orientation, then scores fingertip spacing, hand shape, and wrist motion. It fills detection gaps up to three frames and limits how far apart two moments in the recordings can be aligned.

```bash
python -m pipeline.recognize_dtw predict normalized/hello/clip_01.npy
python -m pipeline.recognize_dtw evaluate
python -m pipeline.recognize_dtw evaluate --queries PATH_TO_NORMALIZED_HOLDOUT
```

Prediction excludes the input clip itself if it is in the template library. Evaluation holds out each clip in turn and reports overall accuracy, per-sign accuracy, and the most frequent confusions. Use `--dataset PATH` before the subcommand to select another template directory.

After tuning on this dataset, leave-one-clip-out accuracy rose from 22/64 (34.4%) to 52/64 (81.25%). `Hello` improved from 0/4 to 3/4, with zero `hello` → `no` errors. `Stop` remains at 0/4 and `yes` at 1/4. These figures measure the same 64 clips used to choose the settings.

On a separate 32-clip sample from WLASL, with two clips per sign and visually apparent duplicate recordings excluded, the tuned recognizer scored 24/32 (75%). The original DTW scoring got 11/32 on the same video tracking output without aspect correction. Some signers may appear in both collections. [WLASL dataset card](https://huggingface.co/datasets/Voxel51/WLASL)

Frames without any detections are skipped. During alignment, a hand detected in only one frame incurs a penalty, and a hand missing in both frames is ignored. A lower score means a closer match. Prediction returns `unknown` when there is no comparable template or when the closest score exceeds the optional `--max-distance` cutoff. The cutoff has no default and needs calibration with recordings of signs outside the template library.

## 8. Run SignAI

Start the local API from the project root with the Python environment activated.

```bash
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

In a second terminal, use Node.js 20.19+ or 22.12+ to start the frontend.

```bash
npm --prefix frontend ci
npm --prefix frontend run dev -- --host 127.0.0.1
```

Open `http://localhost:5173` or `http://127.0.0.1:5173`. Browser recordings stop after 8 seconds. Uploaded videos must be 12 MB or smaller and contain at most 360 frames. Clips are sent to the configured API for processing and its temporary working copy is removed after each request. A test clip is available at `data/hello/clip_02.mp4`.

The frontend uses `http://localhost:8000` by default. Set `VITE_API_URL` in `frontend/.env.local` to change it, and set `ALLOWED_ORIGINS` on the API if using a different frontend origin. The API exposes `GET /health` and `POST /predict`. Submit the clip in the multipart field `video` with an optional `output_language` of `en`, `fr`, or `ar`. The response includes the template label, localized text, and DTW distance. Restart the API after changing templates on disk.

`ASL_MAX_DISTANCE` optionally configures the same rejection threshold as the CLI. It is unset by default while cutoff calibration is pending. Clips with no detected hands return `unknown`.

## 9. Listen to the result

Use the audio control below the result to play, pause, or resume a recognized sign. Audio by [ElevenLabs](https://elevenlabs.io/), generated with its Text to Speech API for this non-commercial project. The MP3s are bundled in `frontend/src/audio/` and play offline. To add a spoken label, save its English clip as `<label>.mp3` in that folder and rebuild the frontend.

## 10. Full app flow

```text
Camera recording or file upload
    -> MediaPipe landmarks
    -> normalization
    -> DTW comparison
    -> recognized word
    -> English text and audio playback
```

## Current status

- Video dataset: 64 clips across 16 classes
- Landmark extraction script: complete
- NumPy landmark dataset: complete for all 16 classes
- Normalization script and dataset: complete
- DTW recognition and offline evaluation: implemented
- Camera recording and video upload: implemented in the SignAI frontend
- Audio output: bundled for all 16 English sign labels
