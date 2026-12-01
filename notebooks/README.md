# SSFA training and inference notebooks

Run the notebooks in order to extract neuron masks and activity traces from single-photon recordings. If you already have background-rejected videos, start with the segmentation notebook.

| Notebook | Input | Output |
| --- | --- | --- |
| [01 Background rejection](01_background_rejection.ipynb) | Raw single-photon TIFF videos | Background-rejected videos in `BG_output/res_videos/rmbg/` |
| [02 Neuron segmentation](02_segmentation.ipynb) | Background-rejected TIFF videos | Neuron masks in `FINAL_output/seg/` and activity traces in `FINAL_output/sig/` |

## Set up a run

1. Select the **Python (ssfa)** kernel. Start a fresh kernel for each notebook because the two stages import modules with the same names. Restart the kernel after changing `GPU`.
2. In **Path settings**, set `REPO_DIR` to your SSFA checkout and choose a separate `OUTPUT_DIR` for each stage. Use a volume with enough space for training patches and full-length videos.
3. Supply one TIFF per recording with a unique numeric filename, such as `1.tiff` or `2.tif`. The notebooks expect arrays in `(frames, height, width)` order with the original uint16 intensity scale. The input preparation cell creates symbolic links to the TIFFs.
4. In **Training and inference parameters**, set `TRAIN_VIDEOS` to choose the training recordings. The default, `None`, uses all recordings. An integer `N` uses the first `N` recordings in numeric order and puts patches from the remaining recordings in `val/`.

## 01 Background rejection

The example reads the `6_widefield_ras` recordings from `REPO_DIR/data/6_widefield_ras/wd/`. With `DOWNLOAD_DATA=True`, the data cell downloads the single-photon videos from Dropbox and skips a completed download when its manifest matches the files on disk. To use existing videos, set `DATA_DIR` to their directory and `DOWNLOAD_DATA=False`.

Run the cells in order to prepare the input links, crop patches, train the background model, and run inference with the final checkpoint. The postprocessing cell prints the directory to use as `DATA_DIR` in notebook 02. The final viewer compares the raw and background-rejected videos.

```text
OUTPUT_DIR/
├── input/                          # Links to the raw recordings
├── patches_bg/{train,val}/
└── BG_output/
    ├── checkpoint.pth              # Final weights
    ├── checkpoint0049.pth          # Epoch 50 with the default settings
    ├── log/
    ├── vis_train/
    └── res_videos/
        ├── bg/                     # Predicted background
        ├── rmbg_wo_postprocessing/  # Background-rejected videos before postprocessing
        └── rmbg/                   # Input to notebook 02
```

## 02 Neuron segmentation

Set `DATA_DIR` to the `rmbg/` directory printed by notebook 01, or to your own background-rejected recordings. Set `RAW_DIR` to the corresponding raw videos for the side-by-side viewer. Adjust `GSIZE` and `FPS` for your dataset.

1. Prepare the input links and crop the training patches. With the default settings, each recording must have at least 128 frames and a spatial size of at least 138 × 138 pixels. The cropper excludes a five-pixel border on each spatial edge and skips patches with too little signal.
2. Train the segmentation model from scratch, then run inference on all input recordings using the final `checkpoint.pth`.
3. Run postprocessing to extract masks and activity traces.
4. Open the prediction viewer and select a recording and a neuron to inspect its mask and activity trace. The notebook also includes viewers for training samples and for comparing raw and background-rejected videos.

```text
OUTPUT_DIR/
├── input/                          # Links to the background-rejected recordings
├── patches_seg/{train,val}/
├── SEG_output/
│   ├── checkpoint.pth              # Final weights
│   ├── checkpoint0009.pth          # Epoch 10 with the default settings
│   ├── log/                        # TensorBoard logs
│   └── vis_train/
├── inference/{enc_feats,latent}/
└── FINAL_output/
    ├── seg/                        # Neuron masks, one TIFF file per recording
    └── sig/                        # Activity traces in the MAT variable temporal_sig
```

## Training and inference defaults

Patch sizes and strides are listed in `(frames, height, width)` order. Both models train from scratch in FP32 with seed `42` and use Adam with betas `(0.5, 0.999)`. StepLR multiplies the learning rate by `0.9` every 10 epochs.

| Setting | Background rejection | Neuron segmentation |
| --- | --- | --- |
| Epochs | 50 | 10 |
| Learning rate | `1e-4` | `2e-5` |
| Training batch size | 16 | 16 |
| Data loader workers | 8 | 0 |
| Loss weights | L1 = 1, L2 = 1 | L1 = 1, L2 = 0, sparsity = 10 |
| Input preprocessing | `WO_MEAN=True` | `WO_MIN=True`, `NORMALIZE_FACTOR=1` |
| Training patches per recording | 150 | 150 |
| Training patch size | `(64, 128, 128)` | `(128, 128, 128)` |
| Inference batch size | 1 | 4 |
| Inference patch size | `(128, 128, 128)` | `(128, 128, 128)` |
| Inference stride | `(96, 96, 96)` | `(96, 96, 96)` |
| Grid size (`GSIZE`) | 8 | 8 |

Segmentation uses `FPS=15`, `EXT_RATE=292.3`, a latent patch size of `(128, 32, 32)`, and a latent stride of `(96, 24, 24)`. Setting `NUM_WORKERS=0` keeps data loading in the notebook process and avoids concurrent writes to temporary files. Both notebooks switch their working directory to `OUTPUT_DIR`, where the loaders write `mean_*.npy` for background rejection and `min_*.npy` for segmentation.

## Reusing patches and checkpoints

Skip the cropping cell if a complete patch set already exists for the same recordings and crop settings. If the final checkpoint also matches the configured number of epochs, run the setup and input preparation cells, then continue directly with inference and postprocessing.

Use a new `OUTPUT_DIR` when changing the dataset or crop settings, or when starting another training run. The training cell stops if it finds existing checkpoints. Rerunning inference or postprocessing writes over output files with the same names.
