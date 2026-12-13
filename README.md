# SC2F-DIC: A synchronized coarse-to-fine digital image correlation method for measuring high-strain-gradient and discontinuous displacement fields

SC2F-DIC estimates displacement directly from a reference image and a deformed image. A shared cursor progressively restores speckle detail and activates displacement features on finer grids.

## Synthetic benchmarks

Vertical displacement *v* is shown in pixels. Each pair uses a common color scale.

### Star · High strain gradients

| SC2F-DIC | Analytical solution |
| :---: | :---: |
| ![Star displacement field](star_computed.png) | ![Analytical star field](star_theoretical.png) |

### Fracture · Discontinuous displacement

| SC2F-DIC (archived result) | Analytical solution |
| :---: | :---: |
| ![Fracture displacement field](fracture_computed.png) | ![Analytical crack opening](fracture_theoretical.png) |

## Run the solver

Use Python 3.11, an NVIDIA GPU, CUDA-enabled PyTorch, matching torchvision and the [tiny-cuda-nn PyTorch bindings](https://github.com/NVlabs/tiny-cuda-nn#pytorch-extension).

~~~bash
python -m pip install numpy opencv-python matplotlib
python run_reproduction.py --case all
~~~

Keep the four BMP files beside the script. Select `--case star` or `--case fracture` to run one benchmark. The script saves raw displacement fields and error metrics in `results/` and plots in `figures/`.

## License

The implementation is available under the MIT license in LICENSE. The four synthetic BMP inputs are available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Please credit l3onch3n, SC2F-DIC, https://github.com/l3onch3n/SC2F-DIC.
