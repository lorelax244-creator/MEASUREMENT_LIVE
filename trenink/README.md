# Trénink čtení číslic (režim 7 · Součet čísel)

`cislice.bin` = malá konvoluční síť (2× conv 3×3 + 2 plně propojené vrstvy, váhy int8), třídy 0–9 a 10 = „x“.

Data: MNIST (storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz) s augmentací
(tloušťka tahu, natočení, zkosení, přerušené tahy) + syntetická evropská jednička s praporkem (`ones.py`)
+ syntetické ručně psané „x“ (`xs.py`). Vstup se upravuje stejně jako v aplikaci (`prep.py` ↔ `glyphVec`).

Postup: `train.py` → `ones.py` → `xs.py` → `cnn.py` (jax, CPU) → `exportcnn.py`.
