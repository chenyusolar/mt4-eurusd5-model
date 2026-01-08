package main

import (
	"encoding/csv"
	"log"
	"os"
	"strconv"
	"time"

	"yourmodule/engine"
	"yourmodule/inference"
)

func main() {
	model, _ := inference.NewFXModel("fx_model.onnx", "scaler.json")
	engine := engine.NewEngine(10000)

	file, _ := os.Open("EURUSD5.csv")
	reader := csv.NewReader(file)
	reader.Read() // skip header

	for {
		row, err := reader.Read()
		if err != nil {
			break
		}

		t, _ := time.Parse("2006-01-02 15:04", row[0])
		close, _ := strconv.ParseFloat(row[4], 64)

		features := buildFeatures(row) // MA / Stoch / ATR
		signal, _, _ := model.Predict(features)

		engine.OnCandle(engine.Candle{
			Time:  t,
			Close: close,
		}, signal)
	}

	log.Println("Final Balance:", engine.Balance)
}
