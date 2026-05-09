# mlops-baby-steps

An end-to-end MLOps and Computer Vision learning project that goes beyond training on clean benchmark data. This repository shows how to train a lightweight digit classifier from scratch, adapt it to real smartphone photos through preprocessing, and prepare it for deployment on low-power edge hardware.

The project is designed to make one idea tangible: building a model is only the beginning. Real value appears when we close the gap between laboratory data and messy real-world inputs, then optimize the result for practical inference on constrained devices.

## Why This Project Matters

MNIST is simple. Real photos are not.

This repository demonstrates a complete educational workflow for tackling that gap:

- Train a small CNN in PyTorch on MNIST.
- Address domain shift between MNIST and real photos captured on a smartphone.
- Export the trained model to ONNX.
- Optimize the model for edge inference with OpenVINO.
- Deploy the final FP16 model to a Raspberry Pi accelerated by an Intel Neural Compute Stick 2.

## End-to-End Pipeline

```text
Training (PyTorch)
  -> Real-World Testing (PIL + Torch preprocessing)
  -> Export (ONNX)
  -> Optimization (OpenVINO IR + FP16 compression)
  -> Edge Deployment (Raspberry Pi + Intel NCS2 / Myriad VPU)
```

## Project Architecture

### 1. Training in PyTorch

`train.py` trains a lightweight convolutional neural network called `TinyCNN` on the MNIST dataset.

- Dataset: MNIST
- Framework: PyTorch
- Model: `TinyCNN` defined in `model.py`
- Output artifact: `tinycnn_weights.pth`

### 2. Real-World Testing and Preprocessing

`test_real_image.py` evaluates the trained model on real smartphone photos of handwritten digits.

To bridge the domain shift between MNIST and natural photos, the script applies a preprocessing pipeline built with PIL and Torch:

- Auto-focus crop to remove irrelevant borders
- Thresholding binarization to isolate the digit
- Median filtering to reduce noise such as notebook grid lines
- Resize and normalize to match MNIST's `28x28` grayscale format

This stage is what makes the project especially practical: it shows that model performance depends not only on architecture, but also on careful input preparation.

### 3. ONNX Export

`export_onnx.py` converts the PyTorch model into ONNX for framework-independent deployment.

- Output artifact: `mnist.onnx`
- Export target: Opset 18

### 4. OpenVINO Optimization

The ONNX model is converted into Intel OpenVINO Intermediate Representation and compressed to FP16 precision for efficient inference on edge accelerators.

- Input: `mnist.onnx`
- Output artifacts: `mnist.xml` and `mnist.bin`

### 5. Edge Deployment

The final optimized model is intended for deployment on a Raspberry Pi using an Intel Movidius Neural Compute Stick 2 (`NCS2`), powered by the Myriad VPU.

This makes the project a compact example of Edge AI in practice: train on general-purpose hardware, optimize the model, then run it on low-power inference hardware.

## Repository Structure

- `model.py`: defines the `TinyCNN` architecture.
- `train.py`: trains the model on MNIST and saves the weights.
- `test_pytorch.py`: runs a quick sanity-check inference on the MNIST test split.
- `test_real_image.py`: CLI for inference on real images with preprocessing.
- `export_onnx.py`: exports the trained PyTorch model to ONNX.
- `6.jpeg`, `7.jpeg`, `four.png`: sample images for real-world testing.
- `data/`: local MNIST files downloaded during training or evaluation.

## Quick Start

This project uses `uv` as the environment manager.

### 1. Create the environment and install dependencies

```bash
uv sync
```

### 2. Add ONNX dependencies

```bash
uv add onnxscript onnx
```

### 3. Train the model

```bash
python train.py
```

This generates:

- `tinycnn_weights.pth`

### 4. Test a real image

```bash
python test_real_image.py 6.jpeg --crop 0.40 --threshold 130
```

This runs the real-world preprocessing pipeline and also saves:

- `debug_img.png`

### 5. Export to ONNX

```bash
python export_onnx.py
```

This generates `mnist.onnx` using Opset 18.

### 6. Add OpenVINO

```bash
uv add openvino
```

### 7. Convert and compress the model for edge deployment

```bash
ovc mnist.onnx --compress_to_fp16
```

This generates the OpenVINO IR files required by the Intel NCS2:

- `mnist.xml`
- `mnist.bin`

## Reproducibility

For convenience, the full core workflow is:

```bash
uv sync
uv add onnxscript onnx
python train.py
python test_real_image.py 6.jpeg --crop 0.40 --threshold 130
python export_onnx.py
uv add openvino
ovc mnist.onnx --compress_to_fp16
```

## Hardware Stack

- Raspberry Pi for low-power edge deployment
- Intel Movidius Neural Compute Stick 2 (`NCS2`)
- Intel Myriad VPU for hardware-accelerated inference

This combination provides a hands-on introduction to deploying optimized computer vision models outside the desktop or cloud environment.

## Key Concepts Demonstrated

- End-to-end MLOps workflow
- Training a neural network from scratch
- Domain shift between benchmark data and real-world inputs
- Image preprocessing for robust inference
- Model portability through ONNX
- Edge optimization with OpenVINO
- Hardware-aware deployment on embedded systems

## Notes

- `tinycnn_weights.pth`, `mnist.onnx`, `mnist.xml`, `mnist.bin`, and `debug_img.png` are generated artifacts.
- `test_real_image.py` expects a trained checkpoint to exist before inference.
- The training script automatically uses `cuda` when available; otherwise it falls back to CPU.
