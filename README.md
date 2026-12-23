# Site safety vision

Finds workers in construction and warehouse images, decides for each one whether a helmet and a vest are worn, and follows them through video. RT-DETRv2 fine-tuned on 700 images reaches mAP50 0.807 on 200 test images.

![Test images with one verdict per worker](results/hero.jpg)

Four test images, picked to show different scenes. They include a mistake: in the first one, the hose of the concrete pump is taken for a worker without a vest.

## Results

200 test images, scored once with settings chosen on separate development images.

| Detection | mAP50 | mAP50-95 | small objects | large objects |
|---|---|---|---|---|
| RT-DETRv2, ResNet-18, 640 px | 0.807 | 0.593 | 0.164 | 0.756 |

What a safety manager would care about is the alarm per worker, not the box score:

| Alarm | Precision | Recall | Correct | False | Missed |
|---|---|---|---|---|---|
| Helmet missing | 0.83 | 0.79 | 139 | 28 | 38 |
| Vest missing | 0.88 | 0.77 | 99 | 14 | 29 |

So roughly one missing item in five is not reported, and about one alarm in seven is false. This is a helper for a person who watches the site, not a replacement.

![Training curve and AP per class](results/charts.png)

- **Missing gear is harder than worn gear.** "Helmet" reaches AP 0.73 and "no helmet" 0.44. A bare head is a small target without a typical colour.
- **"No goggles" does not work** (AP 0.15), so goggles are not part of the alarm.
- **Small objects are the weak point** (0.164), which matters for cameras mounted high up.
- One forward pass takes 36 ms on a Tesla T4, about 28 images per second.

### Two checks

**A helmet in the hand is not worn.** Looking at the test images showed a worker who carried a helmet and was reported as "ok". A helmet now counts only if its centre is in the top 40% of the person box. This changed one alarm out of 177, so the scores are practically the same (recall 0.780 before, 0.785 after). The rule was added after seeing a test image, so it is a correction and not an independent result.

**Repeated images.** Near-duplicates between training and test images would inflate the scores. Comparing 24 x 24 grey thumbnails finds one test image with a correlation above 0.9 to a training image. Without it, mAP50 is 0.806 instead of 0.807.

## Video

![Workers followed through a concrete pour](results/video/concrete-pour.webp)

The detector runs on every frame, a tracker gives each worker a number, and the verdict is a vote over recent frames, so one bad frame does not raise an alarm.

| Clip | Frames | Tracks | Verdict changes, frame by frame | After voting |
|---|---|---|---|---|
| Concrete pour (above) | 350 | 19 | 19 | 1 |
| [Tram track](results/video/tram-track.webp) | 500 | 58 | 150 | 13 |

Fewer changes means steadier, not more correct: these clips have no labels. Mistakes that are visible in them:

- **Track numbers are not people.** When the camera moves or someone is hidden, the same worker gets a new number. 58 tracks are far more than the workers in the tram clip.
- In the concrete clip, a worker in a dark jacket is accepted as wearing a vest.
- Distant workers are missed until the camera comes closer.

Clips, cut and with boxes added: [Colomiers building site](https://commons.wikimedia.org/wiki/File:Chantier_-ID_Cin%C3%A9-10_Novembre_2020-Colomiers.webm) by Damien-VICART, [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/), and [tram track works](https://commons.wikimedia.org/wiki/File:Rekonstrukce_smy%C4%8Dky_Florenc%2C_p%C5%99en%C3%A1%C5%A1en%C3%AD_koleje.webm) by ŠJů, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## How it works

**Detector.** RT-DETRv2 with a ResNet-18 backbone (20.1 M parameters), pretrained on COCO, with a new head for 12 classes. Training: 80 epochs, AdamW (1e-4, backbone 1e-5), one-cycle schedule, averaged weights, random zoom crops because many workers are tiny, flips and brightness changes. 47 minutes on one T4. The epoch and the score threshold (0.4) were chosen on 100 development images taken out of the training part; the published validation images are the test set.

**From boxes to a verdict** (`sitesafety/compliance.py`). Each helmet or vest box goes to the person who contains it best, and to the smaller person on a tie. Every worker ends up with one of three verdicts: gear ok, something missing, or not fully visible. The third one matters: gear that cannot be seen is not reported as missing.

**Tracking** (`sitesafety/tracking.py`). Boxes are matched to predicted positions with the Hungarian algorithm in two passes, confident detections first and weak ones second, as in ByteTrack. The verdict of a worker is the majority over the last 45 frames.

## Data

[Construction-PPE](https://docs.ultralytics.com/datasets/detect/construction-ppe/), CC BY 4.0: 1,000 images, 12 classes. Its documentation says that it combines collected and **generated** images and that part of the annotation was automatic. Results on real cameras may therefore differ.

## Run

```
pip install -r requirements.txt
python train.py --epochs 80      # downloads the data (648 MB); needs a GPU
python check.py                  # carried helmets and repeated images
python visualise.py              # example images and charts
python hero.py                   # overview picture
python video.py clip.mp4 --name clip
pytest
```

The trained weights are not in this repository. `train.py` creates them in `weights/`, and the other scripts need them.

## Limitations

- One training run with one seed, so there is no estimate of the variation between runs.
- 200 test images from the same source as the training images. No test on a camera from a real site.
- Videos have no labels, so tracking is shown but not scored.
- The dataset does not say which vests are high-visibility vests. A dark vest can be accepted.
- Filming people at work needs a legal basis and their information. The code stores no faces or identities; track numbers exist only within one clip.

## References

- W. Lv et al., "RT-DETRv2: Improved Baseline with Bag-of-Freebies for Real-Time Detection Transformer", 2024.
- Y. Zhang et al., "ByteTrack: Multi-Object Tracking by Associating Every Detection Box", ECCV 2022.
