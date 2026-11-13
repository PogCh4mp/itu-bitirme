# effnet_lite0_int8: per-class results on 2565 test images

## Fruit

| fruit | test images | recall | precision |
|---|---|---|---|
| apple | 344 | 100.0% | 100.0% |
| banana | 382 | 100.0% | 100.0% |
| lime | 300 | 99.7% | 100.0% |
| orange | 407 | 100.0% | 99.8% |
| pomegranate | 1132 | 100.0% | 100.0% |

## Quality

| quality | test images | recall | precision |
|---|---|---|---|
| good | 1555 | 99.2% | 99.9% |
| mixed | 125 | 99.2% | 100.0% |
| bad | 885 | 99.9% | 98.6% |

## Both right, per combination

| fruit | good | mixed | bad |
|---|---|---|---|
| apple | 100% (181/181) | 100% (13/13) | 100% (150/150) |
| banana | 100% (191/191) | 97% (35/36) | 100% (155/155) |
| lime | 100% (76/76) | 100% (44/44) | 99% (179/180) |
| orange | 98% (174/177) | 100% (21/21) | 100% (208/209) |
| pomegranate | 99% (920/930) | 100% (11/11) | 100% (191/191) |
