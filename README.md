# ASL Mini Project

## Step 1: The goal

This school project will recognize a few American Sign Language signs from short videos.

Everything runs on the computer. The project does not use a paid API, an LLM, or RAG.

## Step 2: The tools

We use Python and three main libraries:

- **OpenCV** opens each video and reads its frames in order.
- **MediaPipe** finds the hands and 21 landmark points on each hand.
- **NumPy** saves the landmark sequences as `.npy` files.

MediaPipe runs locally with the included `hand_landmarker.task` model. It is not a web API.

## Step 3: Install the tools

Open a terminal inside this project folder. Run these commands one at a time:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Step 4: Prepare the videos

We collected 32 short videos for eight signs:

- Hello
- Morning
- Night
- Bye
- Fine
- Thank you
- Yes
- No

Each sign has its own folder. Each folder contains four example videos.

## Step 5: Extract the hand landmarks

Run this command:

```bash
python build_landmarks.py
```

The script does this for every video:

1. Open the video with OpenCV.
2. Read the video frame by frame.
3. Send each frame to MediaPipe.
4. Find the wrist, fingers, and hand joints.
5. Save the x, y, and z position of every landmark in the correct frame order.

## Step 6: Save the NumPy dataset

The script saves one `.npy` file for every video. The files are placed inside:

```text
processed/hello/
processed/morning/
processed/night/
processed/bye/
processed/fine/
processed/thank_you/
processed/yes/
processed/no/
```

All 32 videos were processed successfully. These NumPy files are now the reference movements for the project.

## Step 7: Normalize the landmarks

Normalization is the next step.

The same hand can look large near the camera and small far from the camera. It can also appear in a different part of the screen.

Normalization moves the virtual wrist to the same starting point and scales the hands to a similar size. This helps the program compare the sign instead of comparing camera position or distance.

We must use the same normalization code for the saved references and every new camera input.

## Step 8: Compare movements with DTW

DTW means Dynamic Time Warping.

Two people can perform the same sign at different speeds. One version may have 40 frames and another may have 60 frames.

DTW lines up the similar parts of both movements. It then returns a distance score. A small score means the movements are similar.

DTW recognition has not been added yet. It is the next coding phase after normalization.

## Step 9: Recognize a new sign

The final recognition flow will be:

1. Record a short sign with the camera or upload a video.
2. Use OpenCV and MediaPipe to create a new landmark sequence.
3. Normalize the new sequence.
4. Use DTW to compare it with every saved reference.
5. Show the word with the smallest acceptable score.
6. Show `unknown` when no score is good enough.

## Current status

- Video collection: complete
- Landmark extraction: complete
- NumPy dataset: complete
- Normalization: next step
- DTW recognition: after normalization
- Camera interface: final step
