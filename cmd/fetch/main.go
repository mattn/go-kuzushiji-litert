// Command fetch downloads the KMNIST dataset (Kuzushiji-MNIST, by the ROIS-DS
// Center for Open Data in the Humanities) into data/: 60,000 training and
// 10,000 test images of cursive hiragana in MNIST idx format. Files that are
// already present are not downloaded again.
package main

import (
	"flag"
	"fmt"
	"io"
	"log"
	"net/http"
	"os"
	"path/filepath"
)

const baseURL = "https://codh.rois.ac.jp/kmnist/dataset/kmnist/"

var files = []string{
	"train-images-idx3-ubyte.gz",
	"train-labels-idx1-ubyte.gz",
	"t10k-images-idx3-ubyte.gz",
	"t10k-labels-idx1-ubyte.gz",
}

func main() {
	dir := flag.String("dir", "data", "download directory")
	flag.Parse()

	if err := os.MkdirAll(*dir, 0755); err != nil {
		log.Fatal(err)
	}
	for _, file := range files {
		name := filepath.Join(*dir, file)
		if fi, err := os.Stat(name); err == nil && fi.Size() > 0 {
			fmt.Printf("%s: already here\n", name)
			continue
		}
		res, err := http.Get(baseURL + file)
		if err != nil {
			log.Fatal(err)
		}
		if res.StatusCode != http.StatusOK {
			log.Fatalf("%s: %s", baseURL+file, res.Status)
		}
		f, err := os.Create(name)
		if err != nil {
			log.Fatal(err)
		}
		n, err := io.Copy(f, res.Body)
		res.Body.Close()
		if err == nil {
			err = f.Close()
		}
		if err != nil {
			log.Fatal(err)
		}
		fmt.Printf("%s: %d bytes\n", name, n)
	}
}
