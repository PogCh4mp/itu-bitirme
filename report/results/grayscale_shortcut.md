# Grayscale-shortcut test — effnet_lite0_int8, FruitNet test split, colour images only, measured on ARM

Each colour test image is converted to grayscale and classified again. A learned "no colour → good pomegranate"
shortcut would show up as other classes flipping to pomegranate/good.

| class | images | both right (colour) | both right (gray) | fruit right (gray) | gray → pomegranate | gray → pomegranate/good |
|---|---:|---:|---:|---:|---:|---:|
| apple/bad | 150 | 100.0 % | 99.3 % | 99.3 % | 0.7 % | 0.0 % |
| apple/good | 181 | 100.0 % | 98.9 % | 98.9 % | 1.1 % | 1.1 % |
| apple/mixed | 13 | 100.0 % | 100.0 % | 100.0 % | 0.0 % | 0.0 % |
| banana/bad | 155 | 100.0 % | 99.4 % | 99.4 % | 0.0 % | 0.0 % |
| banana/good | 191 | 100.0 % | 100.0 % | 100.0 % | 0.0 % | 0.0 % |
| banana/mixed | 36 | 97.2 % | 100.0 % | 100.0 % | 0.0 % | 0.0 % |
| lime/bad | 180 | 99.4 % | 100.0 % | 100.0 % | 0.0 % | 0.0 % |
| lime/good | 76 | 100.0 % | 97.4 % | 97.4 % | 0.0 % | 0.0 % |
| lime/mixed | 44 | 100.0 % | 100.0 % | 100.0 % | 0.0 % | 0.0 % |
| orange/bad | 209 | 99.5 % | 98.1 % | 98.6 % | 1.0 % | 0.0 % |
| orange/good | 177 | 98.3 % | 98.9 % | 100.0 % | 0.0 % | 0.0 % |
| orange/mixed | 21 | 100.0 % | 100.0 % | 100.0 % | 0.0 % | 0.0 % |
| pomegranate/bad | 191 | 100.0 % | 97.4 % | 97.4 % | 97.4 % | 0.0 % |
| pomegranate/good | 744 | 99.1 % | 98.9 % | 99.9 % | 99.9 % | 98.9 % |
| pomegranate/mixed | 11 | 100.0 % | 100.0 % | 100.0 % | 100.0 % | 0.0 % |
| **all except pomegranate/good** | 1635 | 99.6 % | 99.0 % | 99.1 % | 12.4 % | 0.1 % |
| **all** | 2379 | 99.5 % | 98.9 % | 99.4 % | 39.7 % | 31.0 % |

Most frequent wrong answers on grayscale images of the other classes: apple/bad (5), orange/good (3), orange/bad (3), pomegranate/bad (3), pomegranate/good (2), lime/bad (1)
