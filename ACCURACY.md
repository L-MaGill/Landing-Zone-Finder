# Accuracy report (held-out tiles)

- Labeled points: 2538 from 15 tiles; test: 694 points from 4 held-out tiles
- Overall pixel-class accuracy: **0.807**
- **Landable surface (grass/pavement) precision: 0.805, recall: 0.752**
  - precision = of pixels we call landable, how many truly are (the safety-critical number)

| class | precision | recall | support |
|---|---|---|---|
| grass | 0.646 | 0.840 | 50 |
| pavement | 0.841 | 0.712 | 208 |
| water | 0.922 | 0.994 | 155 |
| trees | 0.921 | 0.838 | 154 |
| building | 0.596 | 0.685 | 127 |

Confusion matrix (rows=true, cols=pred): ['grass', 'pavement', 'water', 'trees', 'building']
```
[[ 42   1   0   7   0]
 [  3 148   0   0  57]
 [  0   0 154   1   0]
 [ 20   3   0 129   2]
 [  0  24  13   3  87]]
```

Caveat: point labels are sampled, hand-made by the team; small test set -> wide uncertainty (+/- several %).
