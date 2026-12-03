# SSFA Fiji plugin

SSFA runs in Fiji through [DeepImageJ](https://deepimagej.github.io/) as two models: background removal (`rmbg_demo_plugin`) and segmentation (`segmentation_demo_plugin`). No Python is needed.

**Download: [SSFA Fiji plugin on Dropbox](https://www.dropbox.com/scl/fo/zlwisxisfwa467n25rjcu/AI9AD8xn7Kbu4GUO0y-AXls?rlkey=8zjmjoq6ug8iamqnj9d1mtpja&dl=0)**

| File | Contents |
|---|---|
| `preinstalled/deepimagej-windows-cpu.zip` | Ready-to-run Fiji for Windows, CPU |
| `preinstalled/deepimagej-windows-gpu.zip` | Ready-to-run Fiji for Windows, NVIDIA GPU |
| `preinstalled/deepimagej-linux-cpu.zip` | Ready-to-run Fiji for Linux, CPU |
| `models/` | The two SSFA models, to add to your own Fiji |
| `Installation_Tutorial.pdf`, `GPU_Upgrade_Tutorial.pdf` | Illustrated tutorials |

The preinstalled packages contain Fiji, DeepImageJ, the PyTorch engine and both SSFA models, and run right after extraction.

## Quick start

**Windows.** Install the [Visual C++ Redistributable (x64)](https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist) and, for GPU, an NVIDIA driver. Extract the ZIP into a new folder and start Fiji with `Fiji.app/Start-CPU.cmd` or `Fiji.app/Start-GPU.cmd`.

**Linux.**

```bash
cd Fiji.app
chmod +x ImageJ-linux64 *.sh
./start-cpu.sh
```

Then follow [Run SSFA](#run-ssfa).

## Run SSFA

1. Open a single-channel TIFF movie (**File > Open**), at least 128 × 128 pixels and 128 frames. To try it out, use `Fiji.app/models/rmbg_demo_plugin/sample_input_0.tiff`.
2. Open **Plugins > DeepImageJ > DeepImageJ Run**.

   ![DeepImageJ Run menu](figures/07_run_menu.png)

   Wait until initialisation finishes and both models appear in the list.

   <img src="figures/08_initializing.png" width="45%"> <img src="figures/09_models_listed.png" width="45%">

3. **Background removal.** Select `rmbg_demo_plugin`, keep the default settings and click **OK**. The output **RMBG** is the background-removed movie.

   ![Run background removal](figures/10_run_rmbg.png)

4. **Segmentation.** With the RMBG window selected, run DeepImageJ Run again with `segmentation_demo_plugin`. The output **FINAL** holds one neuron mask per plane.

   ![Run segmentation](figures/11_run_seg.png)

5. Save the results with **File > Save As > Tiff**.

   ![Input, RMBG and FINAL](figures/12_results.png)

   Top: input, RMBG and one FINAL mask (plane 16 of 19 neurons). Bottom: their standard-deviation projections.

## Install into your own Fiji

Use Fiji [20240418-1417](https://downloads.imagej.net/fiji/archive/20240418-1417/); the plugin files are in the Dropbox folders `fiji-package/`, `DeepimageJ/` and `models/`.

1. Copy `DeepImageJ_-3.0.3.jar` into `Fiji.app/plugins/`.

   <img src="figures/01_copy_plugin_jar.png" width="60%"> <img src="figures/02_plugins_folder.png" width="37%">

2. Extract `dependencies_3.zip` and copy its JARs into `Fiji.app/jars/`.

   <img src="figures/03_dependencies.png" width="50%">

3. Install both models with **Plugins > DeepImageJ > DeepImageJ Install Model** → **Private Model** → **From ZIP file**, once for `rmbg_demo_plugin.zip` and once for `segmentation_demo_plugin.zip`.

   <img src="figures/04_install_model_menu.png" width="50%">

   <img src="figures/05_install_rmbg.png" width="45%"> <img src="figures/06_install_seg.png" width="45%">

4. Restart Fiji. On first use DeepImageJ downloads its engines, so keep an internet connection. Then follow [Run SSFA](#run-ssfa).

## GPU

On Windows, use `deepimagej-windows-gpu.zip`; it includes CUDA 11.7 and cuDNN 8.5.0, so only the NVIDIA driver is needed. On Linux, install CUDA 11.7 and cuDNN 8, set their paths in `Fiji.app/gpu-paths.conf` and start with `./start-gpu-after-setup.sh`. See `GPU_Upgrade_Tutorial.pdf` for details.

## Tested versions

| Component | Version |
|---|---|
| Fiji | 20240418-1417 (ImageJ 1.54f), bundled Java 8u322 |
| DeepImageJ | 3.0.3 (JDLL 0.3.10, JNA 5.13.0) |
| Engine | PyTorch 1.13.1 |
| GPU runtime | CUDA 11.7, cuDNN 8.5.0 |
| Tested on | Windows (CPU; NVIDIA RTX 4050 Laptop GPU, driver 595.95), Ubuntu 24.04 (CPU) |

## Troubleshooting

| Problem | Solution |
|---|---|
| Model list is empty | Wait for initialisation and restart Fiji. Check that each `rdf.yaml` is directly in `Fiji.app/models/<model>/`. |
| JNA error | Use the pinned Fiji; do not mix files from different Fiji installations. |
| Missing DLL (Windows) | Install the Visual C++ Redistributable (x64) and start Fiji with the supplied `.cmd` launcher. |
| GPU not used | Start with `Start-GPU.cmd`, or on Linux check the paths in `gpu-paths.conf`. |
| Out of memory | Close other images and try the 128-frame example first. |
| FINAL has fewer planes than the movie | Expected: FINAL has one plane per neuron. |

For more detail, see the [tutorials](https://www.dropbox.com/scl/fo/zlwisxisfwa467n25rjcu/AI9AD8xn7Kbu4GUO0y-AXls?rlkey=8zjmjoq6ug8iamqnj9d1mtpja&dl=0) and the DeepImageJ wiki on [installation](https://github.com/deepimagej/deepimagej-plugin/wiki/Installation-requirements) and [GPU](https://github.com/deepimagej/deepimagej-plugin/wiki/GPU-connection).
