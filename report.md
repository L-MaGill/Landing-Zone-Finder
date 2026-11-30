# Accuracy report (held-out tiles)

- Labeled points: 404 from 4 tiles; test: 106 points from 1 held-out tiles
- Overall pixel-class accuracy: **0.745**
- **Landable surface (grass/pavement) precision: 0.625, recall: 0.556**
  - precision = of pixels we call landable, how many truly are (the safety-critical number)

| class | precision | recall | support |
|---|---|---|---|
| grass | 1.000 | 0.364 | 11 |
| pavement | 0.550 | 0.688 | 16 |
| water | 1.000 | 0.071 | 14 |
| trees | 0.787 | 0.969 | 65 |
| building | 0.000 | 0.000 | 0 |

Confusion matrix (rows=true, cols=pred): ['grass', 'pavement', 'water', 'trees', 'building']
```
[[ 4  0  0  7  0]
 [ 0 11  0  5  0]
 [ 0  7  1  5  1]
 [ 0  2  0 63  0]
 [ 0  0  0  0  0]]
```

Caveat: point labels are sampled, hand-made by the team; small test set -> wide uncertainty (+/- several %).