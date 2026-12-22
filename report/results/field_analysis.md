# Field photos before fine-tuning: what goes wrong

Deployed EfficientNet-Lite0 INT8, 592 photos of 26 physical fruits, ARM CPU. Made by report/field_analysis.py from field_before.csv.

## Does the system know when it is wrong?

| photos | n | both right |
|---|---|---|
| all | 592 | 56.6 % (335) |
| flagged UNFAMILIAR | 426 | 58.5 % (249) |
| not flagged UNFAMILIAR | 166 | 51.8 % (86) |
| joint confidence below 0.5 | 209 | 43.5 % (91) |
| joint confidence 0.5 or more | 383 | 63.7 % (244) |
| answered (neither flag) | 157 | 51.6 % (81) |
| answered, pomegranates left out | 88 | 92.0 % (81) |

Answered and wrong: pomegranate/good -> apple/good: 60; pomegranate/good -> apple/bad: 7; banana/good -> banana/bad: 3; apple/good -> apple/bad: 3; pomegranate/good -> lime/bad: 2; apple/good -> lime/bad: 1.

| fruit | median energy (threshold -2.35) | UNFAMILIAR | median joint confidence |
|---|---|---|---|
| apple | -1.93 | 79.2 % | 0.44 |
| banana | -2.20 | 61.8 % | 0.68 |
| orange | -1.59 | 95.4 % | 0.53 |
| pomegranate | -2.34 | 50.7 % | 0.66 |

## Where do the heatmaps point? (white-paper photos)

296 of 296 photos with a usable fruit mask (0 left out). A cell of the 7 × 7 map counts as "on the fruit" when the fruit mask touches it. Maps are those of the predicted class. Controls: a random cell, the fixed centre cell, and the same peak judged against the fruit positions of all the other photos.

| photos | n | fruit covers (median) | random cell | centre cell | fruit map: peak on fruit | same peak, other photos | fruit map: share on fruit | quality map: peak on fruit | same peak, other photos | quality map: share on fruit |
|---|---|---|---|---|---|---|---|---|---|---|
| all | 296 | 2.7 % | 11 % | 96 % | 99 % | 92 % | 75 % | 93 % | 89 % | 68 % |
| apple | 72 | 2.0 % | 8 % | 99 % | 100 % | 94 % | 67 % | 83 % | 86 % | 56 % |
| banana | 76 | 4.6 % | 17 % | 92 % | 99 % | 92 % | 81 % | 93 % | 92 % | 79 % |
| orange | 76 | 2.7 % | 9 % | 97 % | 99 % | 92 % | 76 % | 100 % | 93 % | 71 % |
| pomegranate | 72 | 2.7 % | 10 % | 94 % | 100 % | 91 % | 73 % | 94 % | 87 % | 67 % |
| fruit right | 193 | 2.8 % | 12 % | 96 % | 99 % | 93 % | 76 % | 91 % | 90 % | 69 % |
| fruit wrong | 103 | 2.6 % | 10 % | 95 % | 99 % | 90 % | 71 % | 96 % | 88 % | 66 % |
