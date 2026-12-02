# TO DO

1. [ ] Review misclassified clips, starting with `hello` → `no`, and flag clips with incorrect handedness or frequent missed detections.
2. [ ] Fix any landmark extraction issues found and re-record unusable clips.
3. [ ] Collect more examples of the 16 signs across different signers, speeds, and lighting conditions.
4. [ ] Collect out-of-vocabulary signs and non-sign recordings for `unknown` testing.
5. [ ] Split the recordings into templates, a validation set, and a final test set. Keep signers separate where possible.
6. [ ] Extract and normalize landmarks for the new or updated clips.
7. [ ] Tune DTW hand-shape and wrist-motion weights and the missing-hand penalty on the validation set. Review per-sign accuracy and common confusions.
8. [ ] Calibrate the `unknown` cutoff with known and out-of-vocabulary validation clips. Measure known-sign accuracy and false accepts on the final test set.
9. [ ] Build the camera preview with **Record** and **Stop** controls.
10. [ ] Connect captured frames to MediaPipe extraction, normalization, and DTW using the calibrated cutoff.
11. [ ] Display the predicted sign or `unknown`. Handle unavailable cameras, empty recordings, and missing detections.
12. [ ] Add offline text-to-speech with `pyttsx3` for accepted predictions.
13. [ ] Test the full camera-to-audio flow with known signs, out-of-vocabulary signs, and no hands in frame.
14. [ ] Update the README with setup, launch, and demo instructions.
