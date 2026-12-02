# ASL Mini Project

## 1. Project goal

The final app will turn a short ASL sign into spoken audio.

The user will:

1. Open the laptop camera.
2. Click **Record** and perform one sign.
3. Click **Stop**.
4. Wait while the app recognizes the sign as a word.
5. Hear that word through the laptop speakers.

The project runs locally on the computer. It does not need a paid API, an LLM, or RAG.

## 2. Required tools

The project uses Python and these libraries:

- **OpenCV** opens videos, reads their frames, and accesses the camera.
- **MediaPipe** finds 21 landmark points on each hand in every frame.
- **NumPy** stores the hand movements in `.npy` files.
- **pyttsx3** turns the recognized word into speech through the laptop speakers. It works offline and does not need an API key.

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
4. Collects the x, y, and z coordinates of the hand landmarks in the correct order.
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

## 7. Recognize a word with DTW

**Dynamic Time Warping (DTW)** aligns clips recorded at different speeds. The recognizer compares wrist-centered hand shape and wrist motion and picks the sign of the closest template.

```bash
python -m pipeline.recognize_dtw predict normalized/hello/clip_01.npy
python -m pipeline.recognize_dtw evaluate
```

Prediction excludes the input clip itself if it is in the template library. Evaluation holds out each clip in turn and reports overall accuracy, per-sign accuracy, and the most frequent confusions. Use `--dataset PATH` before the subcommand to select another template directory.

The baseline correctly recognized 22 of the 64 held-out clips (34.4%). The most frequent confusion was `hello` predicted as `no` in three clips.

Frames without any detections are skipped. During alignment, a hand detected in only one frame incurs a penalty, and a hand missing in both frames is ignored. A lower score means a closer match. Prediction returns `unknown` when there is no comparable template or when the closest score exceeds the optional `--max-distance` cutoff. The cutoff has no default and needs calibration with recordings of signs outside the template library.

## 8. Record a sign with the camera — not built yet

We need to write the camera app.

The app will:

1. Show the laptop camera.
2. Start recording when the user clicks **Record**.
3. Stop recording when the user clicks **Stop**.
4. Use OpenCV and MediaPipe to convert the recording into landmarks.
5. Normalize those landmarks with the same normalization code used for the dataset.
6. Send the result to the DTW recognition script.
7. Display the recognized word.

## 9. Turn the word into audio — not built yet

We need to add a small text-to-speech step with `pyttsx3`.

The code will:

1. Receive the recognized word from the DTW script.
2. Send the word to `pyttsx3`.
3. Speak the word through the laptop speakers.

This step is free, works locally, and does not require ElevenLabs or another online provider.

## 10. Full app flow

```text
Camera recording
    -> MediaPipe landmarks
    -> normalization
    -> DTW comparison
    -> recognized word
    -> pyttsx3 audio
```

## Current status

- Video dataset: 64 clips across 16 classes
- Landmark extraction script: complete
- NumPy landmark dataset: complete for all 16 classes
- Normalization script and dataset: complete
- DTW recognition and offline evaluation: implemented
- Camera recording app: not built yet
- Audio output: not built yet
