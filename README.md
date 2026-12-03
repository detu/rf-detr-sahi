# rf-detr-sahi (MNN)

**RF-DETR** (from [LibreYOLO](https://github.com/LibreYOLO/libreyolo)) inference on large images with the **SAHI**
method (Slicing Aided Hyper Inference), running on [MNN](https://github.com/alibaba/MNN) with a **CUDA** or
**Vulkan** backend (one per build), or on the CPU.

This is the `mnn` branch. The `sahi` branch runs the same method on
[rf-detr.cpp](https://github.com/mudler/rf-detr.cpp) (ggml, `.gguf` models); `main` uses YoloXProcessor-style tiling.
The program layout, inputs and outputs follow [YOLOv9-E2E-SAHI](https://github.com/detu/YOLOv9-E2E-SAHI) and the
`mnn` branch of [yolov9-sahi](https://github.com/detu/yolov9-sahi/tree/mnn).

You only need the model's **.onnx** file. On first use it is converted to MNN's format (`model.mnn`, next to the
`.onnx`) by MNN's own converter, which is built together with the program. A `.mnn` made by LibreYOLO's own MNN
export works too.

## How it works

1. **Slicing** – the image is cut into overlapping square slices of the model's input size (384 for RF-DETR n, 512 s,
   576 m, 704 l; 20 % overlap; the last slice in each row/column is moved back so it ends at the image border). With
   `--full`, the whole image is added as one more region so large objects are found too.
2. **Preprocessing** – as LibreYOLO / RF-DETR: each region is resized straight to the input size (no letterbox;
   bilinear like OpenCV `INTER_LINEAR`, no antialiasing), RGB, scaled to 0–1 and normalized with the ImageNet
   mean/std.
3. **Inference** – regions are run in batches (`--batch`, default 8) on the selected MNN backend.
4. **NMS-free selection** – per region, as LibreYOLO's RF-DETR post-processing: sigmoid of the class logits, the top
   `--max-det` (default 300) scores over all query × class pairs, kept if above `--conf`. RF-DETR predicts one box per
   object, so there is no NMS. COCO checkpoints have a 91-wide head indexed by COCO category id; those ids are mapped
   to the 80 COCO classes (unused ids dropped), as LibreYOLO does.
5. **Merging across slices** – as in the SAHI library: greedy non-maximum *merging* (NMM) with the IOS metric
   (intersection over the smaller box), so an object cut by a slice edge becomes one box again. `--merge nms` and
   `--match iou` give plain NMS instead (what the `sahi` branch does). `--merge none` keeps every slice's detections
   as they are.

Preprocessing and decoding are parallelised with OpenMP; the next image is decoded and the previous result is drawn
and saved in the background.

## Model

The model is LibreYOLO's RF-DETR (`LibreRFDETRn`, `s`, `m` or `l`, or your own trained checkpoint), exported to ONNX.
Export it with a dynamic batch size, so several slices run per call:

```bash
pip install libreyolo
libreyolo export --model LibreRFDETRs.pt --format onnx --dynamic   # or your own trained checkpoint
```

Keep the model's native input size (don't pass `--imgsz`): RF-DETR's backbone is built for it.

The class names, the number of classes and the input size are read from the ONNX file's metadata (also when you pass
the converted `.mnn` and the `.onnx` of the same name is next to it). RF-DETR's ONNX has one input (`input`,
`batch × 3 × size × size`) and two outputs: `dets` (`batch × 300 × 4`, centre x, centre y, width, height, normalized to
0–1) and `labels` (`batch × 300 × classes`, logits).

Other ways to get a model:

- **LibreYOLO's MNN export** (`libreyolo export --model LibreRFDETRs.pt --format mnn`) writes `model.mnn` and
  `model.mnn.json`; pass the `.mnn`, and the metadata is read from the `.json`. That export has a fixed batch of 1,
  so slices run one at a time.
- **Upstream RF-DETR** (`rfdetr` package, `model.export()`) has the same inputs and outputs, but no metadata: pass
  the class names with `-n`. COCO-pretrained upstream models have the same 91-wide head (`--coco91` decides the
  mapping, see below).
- A model exported with a fixed batch of 1 still works, one slice per run.

## Requirements

- CMake ≥ 3.18, a C++17 compiler, OpenCV (core, imgproc, imgcodecs), OpenMP
- **CUDA backend:** the CUDA toolkit (`nvcc`). cuDNN is **not** needed.
- **Vulkan backend:** nothing at build time (MNN ships its own Vulkan headers); a Vulkan driver at run time. This is
  also the GPU backend for AMD GPUs (e.g. Radeon 8060S in the Ryzen AI Max+ 395 with Mesa RADV).

```bash
sudo apt install build-essential cmake libopencv-dev
```

## Build

```bash
git clone --recursive -b mnn https://github.com/detu/rf-detr-sahi.git
cd rf-detr-sahi
# (already cloned without --recursive?  git submodule update --init)

# CUDA (+ CPU), the default
cmake -B build
cmake --build build -j 2

# or Vulkan (+ CPU)
cmake -B build-vulkan -DRFDETR_VULKAN=ON
cmake --build build-vulkan -j 2

# or CPU only
cmake -B build-cpu -DRFDETR_CUDA=OFF
cmake --build build-cpu -j 2
```

Switching an existing clone from the `sahi` branch: `git checkout mnn && git submodule update --init` (the
`rf-detr.cpp/` folder of the other branch can be deleted).

Only **one** GPU backend can be built: `RFDETR_CUDA` and `RFDETR_VULKAN` cannot both be `ON` (CMake stops with an
error; turning Vulkan on switches the CUDA default off). The CPU backend is always included, so `--backend cpu`
works in every build. Use a separate build directory per backend. Builds are Release by default.

The MNN submodule (pinned at 3.6.2) is configured and built automatically, including `MNNConvert`. The first build
takes a while; on machines with little RAM keep `-j` low (`-j 2`) — an out-of-memory kill shows up as
`Error 137` / `Killed`.

| CMake option | Default | Meaning |
|---|---|---|
| `RFDETR_CUDA` | `ON` | Build MNN's CUDA backend |
| `RFDETR_VULKAN` | `OFF` | Build MNN's Vulkan backend |
| `RFDETR_CUDA_ARCH` | *(nvidia-smi)* | GPU compute capability to compile for, e.g. `8.9` (RTX 40xx / RTX Ada laptop GPUs), `8.6` (RTX 30xx), `12.0` (RTX 50xx) |
| `RFDETR_CUDA_NATIVE_ARCH` | `ON` | Compile the CUDA kernels only for that one GPU (much faster build) |
| `RFDETR_NVCC` | *(search)* | Path to `nvcc` |

`nvcc` is searched on `PATH`, in `$CUDA_HOME`, `$CUDA_PATH`, `/usr/local/cuda` and `/usr/local/cuda-*` (newest
first), so it does not need to be on `PATH` (common on WSL2).

## Usage

```bash
./build/rfdetr_sahi <model.onnx|model.mnn> <image|dir> [<image|dir> ...] [options]
```

```bash
# One image -> output.jpg
./build/rfdetr_sahi models/LibreRFDETRs.onnx big_image.jpg

# A folder (recursively) -> out/<name>_det.jpg, plus all detections as CSV
./build/rfdetr_sahi models/LibreRFDETRs.onnx images/ -r -o out --csv detections.csv

# Vulkan build, whole image as an extra region, own class names
./build-vulkan/rfdetr_sahi models/LibreRFDETRs.onnx images/ --full -n classes.txt
```

The model is loaded once and every image is processed with it. `.png` inputs are converted to JPEG (in memory,
quality 95) before detection, and their outputs are saved as `<name>_det.jpg`. Output boxes are drawn with a label
(class name and score), colored per class: each class id always gets the same color, and the label text switches
between black and white for readability.

| Option | Default | Meaning |
|---|---|---|
| `-o, --output` | `output.jpg` / `output/` | Output file (one image) or directory (several images) |
| `--csv <file>` | | Write all detections (`image,class_id,class_name,score,x1,y1,x2,y2`) |
| `-n, --names <file>` | model metadata | Class names, one per line: line 1 = class 0, line 2 = class 1, … |
| `-r, --recursive` | | Scan directories recursively |
| `-d, --backend` | `auto` | `cuda` or `vulkan` (whichever was built), or `cpu`; `auto` = the GPU backend if it works here, else CPU |
| `--precision` | `normal` | `normal`, `high`, or `low` (fp16 where the backend supports it) |
| `-b, --batch` | `8` | Regions per inference run (models exported with a fixed batch use theirs) |
| `-t, --threads` | all cores | CPU backend threads and pre/post-processing threads |
| `--fp16` | | Convert the `.onnx` with fp16 weights (`model.fp16.mnn`) |
| `--reconvert` | | Convert again even if the `.mnn` is up to date |
| `-s, --size` | model | Model input size (only for models without a fixed one) |
| `--slice` | input size | Slice size |
| `--overlap` | `0.2` | Slice overlap ratio |
| `--full` | | Also detect on the whole image |
| `--conf` | `0.45` | Confidence threshold (kept if score > conf) |
| `--max-det` | `300` | Detections kept per region (top-K over query × class scores; no NMS) |
| `--merge` | `nmm` | Cross-slice merging: `nmm` (merge boxes), `nms` (keep the best) or `none` (no merging) |
| `--match` | `ios` | Overlap metric for merging: `ios` or `iou` |
| `--match-thresh` | `0.5` | Overlap above which boxes are merged |
| `--coco91` | `auto` | Map COCO category ids of a 91-wide head to the 80 COCO classes: `on`, `off`, or `auto` (on when the head has 91 classes and the metadata says 80 classes, or there is no metadata and the names don't number 91) |
| `--in` | | Input name (default: the model's only input) |
| `--out-boxes`, `--out-logits` | | Output names (default: `dets` and `labels`, else told apart by shape) |

`--conf` defaults to 0.45, as on the `sahi` branch; LibreYOLO's own default is 0.25.

### Precision

With `--precision normal`, MNN's CUDA backend computes in fp32, so results match the CPU closely. `low` uses fp16 on
CUDA (faster); MNN's Vulkan backend may use fp16 already at `normal`. RF-DETR's DINOv2 backbone is more sensitive to
fp16 than a CNN: if a GPU run finds clearly fewer or worse boxes than `--backend cpu`, try `--precision high`.

## Merging and overlap

RF-DETR is NMS-free: inside one slice, each query predicts one object and nothing is suppressed. Merging only
concerns **different slices** that see the same object, which is what SAHI's slicing causes. How much of that
happens is set by `--overlap`, and what is done about it by `--merge`.

### `--overlap` – how far neighbouring slices overlap

Slices start every `slice × (1 − overlap)` pixels. With 576 px slices (RF-DETR m) and `--overlap 0.2`, a new slice
starts every 460 px, so neighbouring slices share a 116 px band:

- An object up to about that width (or height) that lies on a slice border is still seen **whole** by one of the
  slices, so it is detected well; the neighbouring slice usually sees it too, or a cut-off part of it.
- Larger overlap (e.g. `0.3`) means more slices (slower) but whole views of larger objects at the borders;
  `--overlap 0` gives the fewest slices, but an object on a border is only ever seen cut in two.
- The last slice of each row and column is moved back so it ends exactly at the image border. It therefore overlaps
  the slice before it **even with `--overlap 0`**, unless the image size is a multiple of the slice size.
- `--full` adds the whole image as one more region (stretched to the square input, as RF-DETR does for any image);
  it overlaps every slice.

### `--merge` – what happens to boxes from different slices

| `--merge` | What it does | Use it when |
|---|---|---|
| `nmm` (default) | Boxes of the same class that overlap more than `--match-thresh` are **merged into one box** (their union), keeping the best score. Two halves of an object cut by a slice border become one box again. | Normal use, with any overlap. |
| `nms` | Of boxes of the same class that overlap more than `--match-thresh`, only the **best one is kept**; the others are dropped. | You prefer one model box as it is over a union of boxes. `--merge nms --match iou` is the `sahi` branch's behaviour. |
| `none` | Nothing is merged or dropped: every slice's detections are output as they are. | `--overlap 0`, checking the raw model output, or doing your own merging from the CSV. |

`--match` sets how overlap between two boxes is measured for `nmm` and `nms`:

- `ios` (default) – intersection over the **smaller** box. A fragment from a cut-off object lies almost entirely
  inside the full box from the next slice, so it scores close to 1 and is merged, even though the two boxes differ
  much in size.
- `iou` – intersection over union, as in ordinary NMS. A small fragment scores low against a large box, so fragments
  are often kept as extra boxes.

`--match-thresh` (default `0.5`) is the overlap above which two boxes count as the same object. Lower it if one
object still gives two boxes; raise it if separate objects that touch get merged into one.

## Troubleshooting

- **`nvcc not found`** – install the CUDA toolkit or pass `-DRFDETR_NVCC=/usr/local/cuda/bin/nvcc`; or build the
  Vulkan backend instead: `-DRFDETR_CUDA=OFF -DRFDETR_VULKAN=ON`.
- **`Error generating file ... MNN_Cuda_Main_generated_*.cu.o`** – nvcc failed on one of MNN's CUDA files; the real
  message is a few lines above it (rebuild with `cmake --build build -j 1 2>&1 | tee build.log` to see it clearly).
  - `Unsupported gpu architecture 'compute_60'` (CUDA 13): the GPU architecture was not known while configuring.
    It is read from `nvidia-smi`; otherwise pass it, e.g. `-DRFDETR_CUDA_ARCH=8.9`, in a **new** build directory.
  - `cutlass/matrix.h: ... has no member named 'set_slice3x3'` (GCC 14 and newer): a typo in MNN's bundled CUTLASS
    that newer GCC rejects. Handled automatically (`-Wno-template-body` is passed to the host compiler).
  - `Killed` / `Error 137` / `cicc died`: out of memory; MNN's CUTLASS kernels are heavy to compile. Use `-j 1`.
- **`Warning: cuda backend not available here; MNN uses CPU`** – the CUDA driver/GPU is not visible (check
  `nvidia-smi`). Under WSL2, `/usr/lib/wsl/lib` must be on the library path.
- **`batch 1 (the model has a fixed batch size)`** – the ONNX was exported without `--dynamic`; re-export it with
  `--dynamic` to run several slices per call.
- **Model conversion failed** – the converter's output is kept in `<model>.mnn.convert.log`.
- **Vulkan under WSL2** uses the Dozen (D3D12) driver, which works but is slower than CUDA.

## License

MNN (the `MNN/` submodule) is licensed under Apache-2.0. LibreYOLO is MIT-licensed; RF-DETR n/s/m/l weights are
Apache-2.0.
