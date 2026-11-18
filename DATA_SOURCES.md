# Data sources and licenses

## American Sign Language Dataset

The clips in `data/please`, `data/sorry`, `data/help`, `data/stop`,
`data/eat`, `data/drink`, `data/water`, and `data/bathroom` were selected
from the Hugging Face dataset
[ZahidYasinMittha/American-Sign-Language-Dataset](https://huggingface.co/datasets/ZahidYasinMittha/American-Sign-Language-Dataset).

The dataset card declares the dataset under the **MIT License**. The dataset
is credited there as: “American Sign Language Dataset, collected and
preprocessed by Zahid Yasin Mittha, 2025.”

Only the individual source MP4 files listed below were downloaded, using the
dataset's `resolve/main` URLs. The complete dataset was not downloaded or
cloned.

| Local folder | Source files, in `clip_01.mp4` through `clip_04.mp4` order |
| --- | --- |
| `please` | `part_10/please.mp4`, `part_10/please_10.mp4`, `part_10/please_video_2.mp4`, `part_10/please_video_7.mp4` |
| `sorry` | `part_10/sorry.mp4`, `part_10/sorry_10.mp4`, `part_10/sorry_11.mp4`, `part_10/sorry_9.mp4` |
| `help` | `part_8/help.mp4`, `part_8/help_7.mp4`, `part_8/help_video_13.mp4`, `part_8/help_video_26.mp4` |
| `stop` | `part_11/stop.mp4`, `part_11/stop_1.mp4`, `part_11/stop_video_10.mp4`, `part_11/stop_video_15.mp4` |
| `eat` | `part_8/eat_20241119_172641.mp4`, `part_8/eat_20241119_172641_30.mp4`, `part_8/eat_20241119_172641_59.mp4`, `part_8/eat_20241119_173205.mp4` |
| `drink` | `part_8/drink_20241119_172640.mp4`, `part_8/drink_20241119_172640_30.mp4`, `part_8/drink_20241119_172640_69.mp4`, `part_8/drink_20241119_173205.mp4` |
| `water` | `part_11/water.mp4`, `part_11/water_10.mp4`, `part_11/water_14.mp4`, `part_11/water_17.mp4` |
| `bathroom` | `part_7/bathroom_1.mp4`, `part_7/bathroom_2.mp4`, `part_7/bathroom_video_7.mp4`, `part_7/bathroom_video_21.mp4` |

Some source videos were trimmed with FFmpeg to keep the complete visible sign
while limiting the local training clip to approximately two to three seconds.
Landmark files for these eight classes are stored in the matching folders under
`processed/`.
