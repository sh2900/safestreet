# Road damage model (YOLOv8)

Run these from the repository root.

## Install

```
pip install flask flask-cors opencv-python ultralytics
```

Training needs a GPU, and a PyTorch build with CUDA support.

## Train

1. Download `RDD2022_India.zip` from https://github.com/sekilab/RoadDamageDetector and check its license terms.
2. Train:

```
python model/train.py path/to/RDD2022_India.zip
```

This saves `model/best.pt` and prints precision, recall and mAP50 on test photos that were not used in training. If some photos are nearly identical (frames from one drive), the score will be somewhat better than on new roads, so also try your own photos.

Commit `model/best.pt` or back it up.

## Run

```
python model/app.py
```

Without `model/best.pt` the server starts, but every analysis request returns an error (503).

The current `best.pt` is a YOLOv8 nano model trained for 50 epochs on oversampled RDD data (15 July 2025). Its last-epoch validation scores were precision 0.55, recall 0.36, mAP50 0.37, so it misses a lot of damage. It answers with RDD codes, which `app.py` translates to the four class names.

## Severity

The dataset has no severity labels. `app.py` derives severity from the size of the detected box.
