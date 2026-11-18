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

## 6. Normalize the landmarks — next step

We need to write a normalization script.

The same sign can appear in different places or sizes. A hand near the camera looks larger than a hand far from the camera. This should not change the recognized word.

The script will:

1. Load every saved `.npy` landmark sequence.
2. Move the landmarks so the wrist becomes the common starting point.
3. Scale the hand to a similar size.
4. Save the normalized sequences.
5. Apply exactly the same calculation to every new camera recording.

This makes the program compare the hand shape and movement instead of its screen position or camera distance.

## 7. Recognize a word with DTW — not built yet

We need to write a recognition script that uses **Dynamic Time Warping (DTW)**.

Two people can perform the same sign at different speeds, so their videos may contain different numbers of frames. DTW lines up the similar parts of both movements before comparing them.

The script will:

1. Receive the normalized landmarks from a new recording.
2. Compare them with every normalized example in the dataset.
3. Calculate a DTW distance score for every comparison.
4. Select the word with the lowest acceptable score.
5. Return `unknown` if every score is too high.

A lower DTW score means the two movements are more similar.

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
- Normalization script: not built yet; this is the next step
- DTW recognition script: not built yet
- Camera recording app: not built yet
- Audio output: not built yet
