// Command go-kuzushiji-litert reads cursive hiragana with the trained
// convolutional .tflite model, run with LiteRT.
//
// With no arguments it draws a few random images from the KMNIST test set in
// the terminal, classifies them, and compares each answer with the dataset's
// label. -eval scores the whole test set through LiteRT, which doubles as
// proof that the hand-built CONV_2D/MAX_POOL_2D flatbuffer computes exactly
// what the trainer trained.
package main

import (
	"flag"
	"fmt"
	"log"
	"math/rand"
	"path/filepath"
	"strings"
	"time"

	"github.com/mattn/go-litert"

	"github.com/mattn/go-kuzushiji-litert/kuzushiji"
)

func argmax(v []float32) int {
	best := 0
	for i, x := range v {
		if x > v[best] {
			best = i
		}
	}
	return best
}

// render draws a 28x28 grayscale image as 14 terminal lines, two pixel rows
// per line of ▀ half blocks on the 256-color grayscale ramp.
func render(img []byte) {
	const size = kuzushiji.Size
	shade := func(v byte) int { return 232 + int(v)*23/255 }
	var sb strings.Builder
	for y := 0; y < size; y += 2 {
		for x := 0; x < size; x++ {
			fmt.Fprintf(&sb, "\x1b[38;5;%d;48;5;%dm▀", shade(img[y*size+x]), shade(img[(y+1)*size+x]))
		}
		sb.WriteString("\x1b[0m\n")
	}
	fmt.Print(sb.String())
}

func main() {
	modelPath := flag.String("model", "kuzushiji_model.tflite", "path to model file")
	dir := flag.String("dir", "data", "directory with the KMNIST idx files (see cmd/fetch)")
	n := flag.Int("n", 3, "how many random test images to classify")
	eval := flag.Bool("eval", false, "classify the whole test set and report accuracy")
	flag.Parse()

	images, err := kuzushiji.LoadImages(filepath.Join(*dir, "t10k-images-idx3-ubyte.gz"))
	if err != nil {
		log.Fatal(err)
	}
	labels, err := kuzushiji.LoadLabels(filepath.Join(*dir, "t10k-labels-idx1-ubyte.gz"))
	if err != nil {
		log.Fatal(err)
	}

	// Only errors: by default the runtime logs every accelerator it probes.
	env, err := litert.NewEnvironment(litert.WithMinLogSeverity(litert.LogError))
	if err != nil {
		log.Fatal(err)
	}
	defer env.Close()

	model, err := litert.NewModelFromFile(env, *modelPath)
	if err != nil {
		log.Fatal("cannot load model: ", err)
	}
	defer model.Close()

	// Run on the CPU through XNNPACK, LiteRT's default CPU kernels.
	options, err := litert.NewOptions()
	if err != nil {
		log.Fatal(err)
	}
	defer options.Close()
	if err := options.SetHardwareAccelerators(litert.AcceleratorCPU); err != nil {
		log.Fatal(err)
	}
	if err := options.SetCPUOptions(litert.CPUOptions{KernelMode: litert.CPUKernelModeDelegate}); err != nil {
		log.Fatal(err)
	}

	cm, err := litert.NewCompiledModel(env, model, options)
	if err != nil {
		log.Fatal("cannot compile model: ", err)
	}
	defer cm.Close()

	inputs, err := cm.CreateInputBuffers(0)
	if err != nil {
		log.Fatal(err)
	}
	outputs, err := cm.CreateOutputBuffers(0)
	if err != nil {
		log.Fatal(err)
	}

	x := make([]float32, kuzushiji.Size*kuzushiji.Size)
	classify := func(img []byte) []float32 {
		for i, v := range img {
			x[i] = float32(v) / 255
		}
		if err := litert.Write(inputs[0], x); err != nil {
			log.Fatal(err)
		}
		if err := cm.Run(0, inputs, outputs); err != nil {
			log.Fatal("cannot run model: ", err)
		}
		p, err := litert.Read[float32](outputs[0])
		if err != nil {
			log.Fatal(err)
		}
		return p
	}

	if *eval {
		started := time.Now()
		ok := 0
		for i, img := range images {
			if argmax(classify(img)) == int(labels[i]) {
				ok++
			}
		}
		fmt.Printf("test accuracy: %d/%d (%.2f%%, %v)\n", ok, len(images),
			float64(ok)*100/float64(len(images)), time.Since(started).Round(time.Millisecond))
		return
	}

	r := rand.New(rand.NewSource(time.Now().UnixNano()))
	for i := 0; i < *n; i++ {
		j := r.Intn(len(images))
		render(images[j])
		p := classify(images[j])
		got := argmax(p)
		verdict := "ok"
		if got != int(labels[j]) {
			verdict = fmt.Sprintf("NG: dataset says %s", kuzushiji.Names[labels[j]])
		}
		fmt.Printf("read as %s (%.1f%%) %s\n\n", kuzushiji.Names[got], p[got]*100, verdict)
	}
}
