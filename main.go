package main

import (
	"encoding/csv"
	"fmt"
	"io"
	"math"
	"os"
	"strconv"
	"time"
)

const (
	WindowSize = 60
	Horizon    = 3
	Threshold  = 0.0015
)

// ===== 数据结构 =====

type Candle struct {
	Time   time.Time
	Open   float64
	High   float64
	Low    float64
	Close  float64
	Volume float64
}

// ===== CSV 读取 =====

func loadCandles(path string) ([]Candle, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()

	r := csv.NewReader(f)
	r.FieldsPerRecord = 7

	var candles []Candle
	for {
		rec, err := r.Read()
		if err == io.EOF {
			break
		}
		if err != nil {
			return nil, err
		}

		t, _ := time.Parse("2006.01.02 15:04", rec[0]+" "+rec[1])
		open, _ := strconv.ParseFloat(rec[2], 64)
		high, _ := strconv.ParseFloat(rec[3], 64)
		low, _ := strconv.ParseFloat(rec[4], 64)
		closep, _ := strconv.ParseFloat(rec[5], 64)
		vol, _ := strconv.ParseFloat(rec[6], 64)

		candles = append(candles, Candle{
			Time:   t,
			Open:   open,
			High:   high,
			Low:    low,
			Close:  closep,
			Volume: vol,
		})
	}
	return candles, nil
}

// ===== 指标计算 =====

func SMA(values []float64, period int) float64 {
	if len(values) < period {
		return 0
	}
	sum := 0.0
	for i := len(values) - period; i < len(values); i++ {
		sum += values[i]
	}
	return sum / float64(period)
}

// Stochastic (K, D)
func Stochastic(candles []Candle, period, dPeriod, slowing int) (float64, float64) {
	if len(candles) < period+slowing {
		return 0, 0
	}

	var kValues []float64
	for i := len(candles) - slowing; i < len(candles); i++ {
		high := candles[i].High
		low := candles[i].Low

		for j := i - period + 1; j <= i; j++ {
			if candles[j].High > high {
				high = candles[j].High
			}
			if candles[j].Low < low {
				low = candles[j].Low
			}
		}

		k := 0.0
		if high != low {
			k = (candles[i].Close - low) / (high - low) * 100
		}
		kValues = append(kValues, k)
	}

	// Slow K
	slowK := SMA(kValues, slowing)
	// D
	d := SMA(kValues, dPeriod)

	return slowK, d
}

// ATR
func ATR(candles []Candle, period int) float64 {
	if len(candles) < period+1 {
		return 0
	}

	sum := 0.0
	for i := len(candles) - period; i < len(candles); i++ {
		h := candles[i].High
		l := candles[i].Low
		pc := candles[i-1].Close

		tr := math.Max(h-l, math.Max(math.Abs(h-pc), math.Abs(l-pc)))
		sum += tr
	}
	return sum / float64(period)
}

// ===== 标签 =====

func buildLabel(candles []Candle, idx int) int {
	future := candles[idx+Horizon].Close
	cur := candles[idx].Close
	ret := (future - cur) / cur

	if ret > Threshold {
		return 1
	}
	if ret < -Threshold {
		return -1
	}
	return 0
}

// ===== 主流程 =====

func main() {
	input := "EURUSD5.csv"
	output := "dataset_indicators.csv"

	candles, err := loadCandles(input)
	if err != nil {
		panic(err)
	}

	out, err := os.Create(output)
	if err != nil {
		panic(err)
	}
	defer out.Close()

	w := csv.NewWriter(out)
	defer w.Flush()

	// Header
	var header []string
	for i := 0; i < WindowSize; i++ {
		header = append(header,
			fmt.Sprintf("t%d_ma6", i),
			fmt.Sprintf("t%d_stoch6_k", i),
			fmt.Sprintf("t%d_stoch6_d", i),
			fmt.Sprintf("t%d_stoch200_k", i),
			fmt.Sprintf("t%d_stoch200_d", i),
			fmt.Sprintf("t%d_atr14", i),
		)
	}
	header = append(header, "label")
	w.Write(header)

	for i := WindowSize; i+Horizon < len(candles); i++ {
		var row []string

		for j := i - WindowSize + 1; j <= i; j++ {
			window := candles[:j+1]

			// MA(6)
			var closes []float64
			for _, c := range window {
				closes = append(closes, c.Close)
			}
			ma6 := SMA(closes, 6)

			// Stochastic
			st6k, st6d := Stochastic(window, 6, 3, 14)
			st200k, st200d := Stochastic(window, 200, 3, 14)

			// ATR
			atr := ATR(window, 14)

			values := []float64{
				ma6,
				st6k,
				st6d,
				st200k,
				st200d,
				atr,
			}

			for _, v := range values {
				row = append(row, strconv.FormatFloat(v, 'f', 6, 64))
			}
		}

		label := buildLabel(candles, i)
		row = append(row, strconv.Itoa(label))
		w.Write(row)
	}

	fmt.Println("✅ dataset_indicators.csv 生成完成")
}
