# U-Net audit (FloodNet, 10 classes)

Recomputed from `results/legacy/unet_confusion_matrix.csv`.

- mIoU (recomputed) = **0.2182**  (stored: 0.2182); max per-class IoU difference 8.9e-07
- pixel accuracy = 65.3 % over 5,547,463,680 validation pixels (450 images)
- classes never predicted: Background, Road Flooded
- checkpoint sha256 `f23dc9c7272ec6c050fc100dccdaaf9bb4cc9899f2483d52591fb456da0dc006` (31,117,991 bytes)

| id | class | GT pixels | IoU | precision | recall |
|---|---|---|---|---|---|
| 0 | Background | 126,694,531 | 0.000 | n/a | 0.000 |
| 1 | Building Flooded | 110,326,677 | 0.001 | 0.467 | 0.001 |
| 2 | Building Non-Flooded | 157,199,860 | 0.181 | 0.280 | 0.340 |
| 3 | Road Flooded | 157,610,916 | 0.000 | n/a | 0.000 |
| 4 | Road Non-Flooded | 321,230,736 | 0.490 | 0.671 | 0.645 |
| 5 | Water | 626,505,818 | 0.250 | 0.568 | 0.309 |
| 6 | Tree | 1,035,267,145 | 0.464 | 0.588 | 0.688 |
| 7 | Vehicle | 9,814,340 | 0.043 | 0.044 | 0.738 |
| 8 | Pool | 10,707,283 | 0.120 | 0.313 | 0.163 |
| 9 | Grass | 2,992,106,374 | 0.633 | 0.736 | 0.818 |
