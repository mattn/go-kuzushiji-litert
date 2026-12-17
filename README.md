# go-kuzushiji-litert

Read くずし字 (cursive hiragana from pre-modern Japanese books) with a
convolutional neural network, in Go only.

A sibling project of
[go-fizzbuzz-litert](https://github.com/mattn/go-fizzbuzz-litert),
[go-kani-litert](https://github.com/mattn/go-kani-litert),
[go-iris-litert](https://github.com/mattn/go-iris-litert),
[go-sazae-litert](https://github.com/mattn/go-sazae-litert) and
[go-bungo-litert](https://github.com/mattn/go-bungo-litert) — and the first
of the series to leave dense layers behind: the convolutions are trained in
pure Go with a hand-written backprop/Adam implementation — no Python, no
TensorFlow — and the `.tflite` flatbuffer, now containing CONV_2D,
MAX_POOL_2D and RESHAPE operators, is generated directly from Go, then run
with [go-litert](https://github.com/mattn/go-litert) (LiteRT, the successor
of TensorFlow Lite) without cgo.

This is the LiteRT port of
[go-kuzushiji-tflite](https://github.com/mattn/go-kuzushiji-tflite), which
used the old TFLite interpreter API through cgo.

## How it works

1. `cmd/fetch` downloads [KMNIST](https://github.com/rois-codh/kmnist)
   (Kuzushiji-MNIST): 70,000 28x28 images of ten cursive hiragana classes
   (お き す つ な は ま や れ を) drawn from digitized books, in MNIST idx
   format.
2. `cmd/train` trains conv3x3x16 ReLU → maxpool → conv3x3x32 ReLU → maxpool
   → dense softmax, 12,810 parameters, in NHWC layout with VALID padding so
   the weights drop straight into the TFLite graph. The convolution forward
   and backward passes are ~60 lines of plain loops; one batch is spread
   over worker goroutines whose gradients are summed in a fixed order, so
   training is exactly reproducible for a given seed on any number of cores
   (12 epochs ≈ 3.5 minutes).
3. The command draws random test images in the terminal with ▀ half-blocks
   and reads them with go-litert on the CPU (XNNPACK).

```
$ go run ./cmd/train
epoch 12/12 - loss: 0.0610 - test accuracy: 91.61%
test accuracy: 9161/10000 (91.61%)
  お  92.1%  き  89.5%  す  85.7%  つ  94.5%  な  93.4%
  は  90.5%  ま  93.1%  や  91.3%  れ  93.7%  を  92.3%
wrote kuzushiji_model.tflite

$ go run . -eval
test accuracy: 9161/10000 (91.61%, 202ms)
```

The two numbers agreeing to the last image is the point: the flatbuffer
assembled by hand computes exactly what the Go training loop computed, and
XNNPACK pushes the whole test set through it in 0.2 seconds.

For scale: kuzushiji were read fluently by nearly everyone two centuries
ago and by almost no one today, and 91.6% is roughly "acceptable amateur"
territory — the KMNIST paper's simple-CNN baseline reaches ~95% with a much
bigger network.

## Usage

Requires the LiteRT runtime library `libLiteRt.so` at run time (see
[go-litert](https://github.com/mattn/go-litert#installation) for how to
install it). No C compiler is needed: everything builds with
`CGO_ENABLED=0`.

```
$ go run ./cmd/fetch     # ~21MB into data/ (not distributed here)
$ go run ./cmd/train     # optional: kuzushiji_model.tflite is checked in
$ go run .               # draw random test images in the terminal and read them
$ go run . -eval         # score all 10,000 test images through LiteRT
```

## Data

KMNIST is created by the [ROIS-DS Center for Open Data in the Humanities
(CODH)](https://codh.rois.ac.jp/kmnist/), adapted from the Kuzushiji Dataset
by the National Institute of Japanese Literature, and distributed under
CC BY-SA 4.0. Please cite: Tarin Clanuwat et al. "Deep Learning for
Classical Japanese Literature", arXiv:1812.01718.

## License

MIT (the code; the dataset is CC BY-SA 4.0, see above)

## Author

Yasuhiro Matsumoto (a.k.a. mattn)
