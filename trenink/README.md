# Trénink čtení číslic (režim 7 · Součet čísel)

`cislice.bin` = malá konvoluční síť (2× conv 3×3 + 2 plně propojené vrstvy, váhy int8), třídy 0–9, 10 = „x“, 11 = „+“, 12 = jiný znak (písmena, otočené číslice; slouží k poznání natočení textu).

Data: MNIST (storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz) s augmentací
(tloušťka tahu, natočení, zkosení, přerušené tahy) + syntetická evropská jednička s praporkem (`ones.py`)
+ syntetické ručně psané „x“ (`xs.py`) + tištěné číslice, x a + ze systémových písem a ručně psané + (`printed.py`)
+ písmena a otočené číslice jako třída 12 (`other.py`). Vstup se upravuje stejně jako v aplikaci (`prep.py` ↔ `glyphVec`).

Johnovy skutečné číslice z jeho fotky (`john.py`, 24 znaků s augmentací) pomáhají hlavně u jedničky s praporkem.

Postup: `train.py` → `ones.py` → `xs.py` → `printed.py` → `other.py` → `john.py` → `john2.py` → `cnn.py` (jax, CPU) → `exportcnn.py`.
