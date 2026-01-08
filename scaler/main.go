package main

import (
	"fmt"
	"log"

	"yourmodule/inference"
)

func main() {
	model, err := inference.NewFXModel(
		"fx_model.onnx",
		"scaler.json",
	)
	if err != nil {
		log.Fatal(err)
	}

	// 示例特征
	features := []float64{
		1.09520,  // ma6
		72.3, 69.1,
		54.6, 52.9,
		0.00082, // atr14
	}

	signal, logits, err := model.Predict(features)
	if err != nil {
		log.Fatal(err)
	}

	fmt.Println("Signal:", signal) // -1 / 0 / 1
	fmt.Println("Logits:", logits)
}
