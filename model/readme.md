# Road damage model (YOLOv8)

Run these from the repository root.

## Install

```
pip install flask flask-cors opencv-python ultralytics
```

Training needs a GPU, and a PyTorch build with CUDA support.

## Train in Google Colab (no local GPU needed)

Open `model/train_colab.ipynb` in https://colab.research.google.com, choose a T4 GPU runtime and Run all. It trains from the `yolo_dataset` folder in Google Drive, or from the public RDD2022 data, and compares the result with the current model.

## Train on your own GPU

1. Get the RDD2022 India data (CC BY-SA 4.0). The direct `RDD2022_India.zip` link on https://github.com/sekilab/RoadDamageDetector refused access on 21 December 2026. The full archive on Figshare contains it as `RDD2022/India.zip`: https://doi.org/10.6084/m9.figshare.21431547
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

The current `best.pt` is a YOLOv8 small model trained with `train_colab.ipynb` (`DATA_SOURCE = "rdd2022"`) on 11,042 RDD2022 photos from India, China (motorbike) and the Czech Republic. Training stopped at epoch 62 of 100 (December 2026).

On 244 India test photos kept out of training it scored precision 0.68, recall 0.45, mAP50 0.51. The previous nano model scored 0.47, 0.39 and 0.35 on the same photos. It still misses more than half of the damage, especially longitudinal cracks.

## Severity

The dataset has no severity labels. `app.py` derives severity from the size of the detected box.
