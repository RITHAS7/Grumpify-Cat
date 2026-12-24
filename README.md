# Grumpify Cat

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![CycleGAN](https://img.shields.io/badge/Architecture-CycleGAN-purple)
![Modal](https://img.shields.io/badge/Deployed_on-Modal-32CD32)
[![Release](https://img.shields.io/github/v/release/RITHAS7/Grumpify-Cat)](https://github.com/RITHAS7/Grumpify-Cat/releases/latest)

[**Try the live demo ↗**](https://rithasmnr7--grumpify-cat-web.us-east.modal.run/) · [Test results](docs/final_evaluation.md) · [Five experiments](docs/experiments.md)

Can a model learn to give a Russian Blue the dark mask and pale muzzle of Grumpy Cat without ever seeing a matched pair? I trained a CycleGAN from scratch on 241 unpaired cat portraits and deployed both translation directions with FastAPI on Modal.

Upload a cat photo, crop around the face, and compare the result using the slider. The browser sends the crop to the server for inference. The demo can take a moment to wake up after inactivity.

## Application Preview

<p align="center">
  <a href="https://rithasmnr7--grumpify-cat-web.us-east.modal.run/">
    <img src="docs/website-demo.png" alt="Grumpify Cat Web Application" width="100%">
  </a>
</p>

## Translation Examples

| Direction | Input | Generated output |
|---|---|---|
| Russian Blue → Grumpy Cat | ![Russian Blue kitten](docs/examples/blue-original.png) | ![Kitten with dark markings around the eyes and a white muzzle](docs/examples/blue-translated.png) |
| Grumpy Cat → Russian Blue | ![Grumpy Cat outdoors](docs/examples/grumpy-original.png) | ![Grey cat with green eyes](docs/examples/grumpy-translated.png) |

[Experiment log](docs/experiments.md) · [Model selection](docs/evaluation.md) · [Test results and failures](docs/final_evaluation.md)

## What I learned

This project began with implementing neural networks, backpropagation, gradient descent, Adam and convolution operations from scratch using NumPy before transitioning to PyTorch for the complete CycleGAN implementation.

[Explore my learning journey →](Learnings.md)

The generators changed fur colour and facial markings more consistently than expression. In one test, a translation lost detail in both eyes even though its round-trip SSIM reached 0.863. [See the input, translation and reconstruction](docs/final_evaluation.md#visual-audit).

After five experiments, I chose nine residual blocks and a 200-epoch schedule. On the same 32 test images, this model improved average cycle and identity MAE, PSNR and SSIM over the six-block baseline in both directions. Those measurements describe preservation. I also inspected the translations directly.

## Run locally

```bash
git clone https://github.com/RITHAS7/Grumpify-Cat.git
cd Grumpify-Cat
```

The project uses Python, PyTorch, torchvision, FastAPI and a vanilla JavaScript frontend. The following commands run in the VS Code WSL terminal from the repository root. For a fresh environment with a compatible PyTorch installation available through pip, run:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch torchvision numpy Pillow fastapi uvicorn python-multipart
```

If the project already has a working virtual environment, activate it and keep its CUDA setup. The dataset and training checkpoints are unnecessary for inference. The model file is required.

### Download trained weights

Place the downloaded file at `artifacts/grumpifycat_256.pth`.

[Download trained generators](https://github.com/RITHAS7/Grumpify-Cat/releases/download/v1.0.0/grumpifycat_256.pth)

Alternatively, download directly from the terminal:

```bash
mkdir -p artifacts
curl -fL https://github.com/RITHAS7/Grumpify-Cat/releases/download/v1.0.0/grumpifycat_256.pth \
    -o artifacts/grumpifycat_256.pth
```

### Start the application

```bash
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open [the local app](http://127.0.0.1:8000/). Upload a portrait, crop a square around the face, choose a direction and generate. Compare the two TV previews or drag the comparison slider. Download the 256 × 256 PNG. Use a well-lit face with both eyes visible for the first try.

### Command line and API

```bash
python -m scripts.translate --input docs/examples/blue-original.png --direction A2B --output generated.png

curl -fsS http://127.0.0.1:8000/health
curl -fsS -F "image=@docs/examples/grumpy-original.png" -F "direction=B2A" \
  http://127.0.0.1:8000/translate -o reverse.png
```

The API reports device readiness through GET /health. POST /translate accepts a multipart image and direction. The limits are 10 MiB and 20 million pixels. The app selects CUDA when available and otherwise runs on CPU.

## How the model learns

There is no matched photograph of each Russian Blue as a Grumpy Cat. The model instead learns two mappings. Generator G maps A to B and F maps B to A. Each [generator](src/models/generator.py) downsamples twice, processes features through nine residual blocks and upsamples twice. A Tanh layer returns RGB values in [−1, 1].

Two [PatchGAN discriminators](src/models/discriminator.py) score overlapping regions. For a 256 × 256 image, each produces a 30 × 30 score map with a nominal 70 × 70 convolutional receptive field per score. Local fur detail can look plausible even when the two eyes disagree.

The [generator objective](src/training/losses.py) combines three terms, each summed across both directions.

$$
L_G = L_{adv} + 10 L_{cycle} + 5 L_{identity}
$$

- **Adversarial loss** pushes the discriminator scores for translated patches toward 1 using mean squared error.
- **Cycle loss** compares F(G(a)) with a and G(F(b)) with b using mean absolute error. This encourages preservation of information about the source.
- **Identity loss** compares F(a) with a and G(b) with b. This discourages unnecessary changes to images already in a generator’s target domain.

## Train, evaluate and export

Install the additional experiment dependencies in the active environment.

```bash
python -m pip install PyYAML matplotlib pandas tqdm scikit-image scikit-learn rich
```

Extract the [Grumpify Cat dataset](https://efrosgans.eecs.berkeley.edu/cyclegan/datasets/grumpifycat.zip) under `data/grumpifycat/` with trainA and trainB inside it. Keep the [split manifest](configs/dataset_splits.json) unchanged. The split contains 241 training images, 29 validation images and 32 test images.

The commands below reproduce the selected configuration in a fresh workspace. Skip training if the checkpoint already exists. Use trusted training files only. Use a new experiment name for additional runs to avoid overwriting existing results.

```bash
python train.py --config configs/grumpifycat_baseline_exp04_resnet_extended.yaml
CKPT=checkpoints/grumpifycat_256_baseline_resnet_9_extended/latest.pth
python -m experiments.lsn_22_evaluation --split val --checkpoint "$CKPT"
python -m experiments.lsn_22_evaluation --split test --checkpoint "$CKPT"
python -m scripts.export_model --checkpoint "$CKPT" --output artifacts/candidate.pth
python -m scripts.translate --model artifacts/candidate.pth --input docs/examples/blue-original.png --output candidate.png
```

Reserve test evaluation for the selected model. Verify both translation directions, back up the current artifact and install the verified candidate as `artifacts/grumpifycat_256.pth`. Restart the server after replacing the file.

## What the scores show

| Source domain | Test images | Cycle MAE ↓ | Cycle PSNR (dB) ↑ | Cycle SSIM ↑ | Identity SSIM ↑ |
|---|---:|---:|---:|---:|---:|
| Russian Blue | 10 | 0.0714 | 21.62 | 0.8091 | 0.8848 |
| Grumpy Cat | 22 | 0.0444 | 24.80 | 0.8289 | 0.9025 |

These scores describe reconstruction and identity preservation. One translation lost both eyes despite a cycle SSIM of 0.863. The [visual audit](docs/final_evaluation.md) shows the input, intermediate output and reconstruction together.

## Deployment

The same FastAPI service serves the HTML, CSS, JavaScript and inference routes. The Modal deployment requests one CPU core and 2 GiB of memory, with a single container that can scale to zero. In a local WSL benchmark, the CPU-only build peaked at 723 MiB of server RSS and took 0.81 seconds for the median warm request. Hosted latency varies with startup and hardware.

## Project layout

- [experiments](experiments/) traces the learning path from NumPy backpropagation to PyTorch training and evaluation.
- [src](src/) contains the data pipeline, networks, training utilities, metrics and inference wrapper.
- [scripts](scripts/) contains command-line utilities for monitoring, export and translation.
- [app](app/) and [frontend](frontend/) provide the local API and browser interface.

## References

The project follows Zhu, Park, Isola and Efros, [Unpaired Image-to-Image Translation using Cycle-Consistent Adversarial Networks](https://arxiv.org/abs/1703.10593). The [CycleGAN project page](https://junyanz.github.io/CycleGAN/) provides the research context and dataset resources.
