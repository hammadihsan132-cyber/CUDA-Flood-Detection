# Dataset

## Included: synthetic samples (`samples/`)
`synthetic_640x480.png` and `synthetic_1600x1200.png` are produced by the project's deterministic scene generator (`makeSyntheticScene`, seed 12345): water-coloured bands, a deliberate blue roof (false positive), roofs, vegetation, salt noise. They exist so that every command in the README runs without downloading anything. **No accuracy claim is based on them.**
Regenerate any size: `flood_highlight --synthetic 2048x1536 --cpu-only --out results/run` (the image is saved as `results/run/input.png`).

## Not included: FloodNet (real imagery)
Source: https://github.com/BinaLab/FloodNet-Supervised_v1.0  (Rahnemoonfar et al., IEEE Access 2021). Follow the download instructions and licence terms on that page and cite the paper.

Expected layout for the original analysis scripts in `tools/` (they were written for this layout):
```
dataset/
  train/{input_images,ground_truth}/        # image 1234.jpg  <->  mask 1234_lab.png
  validation/{input_images,ground_truth}/
  test/{input_images,ground_truth}/
```
Label ids in the `*_lab.png` masks: 0 Background, 1 Building flooded, 2 Building non-flooded, 3 Road flooded, 4 Road non-flooded, **5 Water**, 6 Tree, 7 Vehicle, 8 Pool, 9 Grass.

Run the demo on a real image and score it against the ground truth:
```
flood_highlight dataset/validation/input_images/6332.jpg --gt dataset/validation/ground_truth/6332_lab.png --out results/run_6332
```
(Do not pass a target width together with `--gt`: the mask must have the image's native size.)
Typical image sizes are 4000x3000 and 4592x3072. Only the filenames of the 25 images used in the original batch benchmark are listed in `results/legacy/batch_25_final_summary.csv`.
