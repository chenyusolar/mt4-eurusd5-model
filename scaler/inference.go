package inference

import (
	"encoding/json"
	"fmt"
	"os"

	ort "github.com/microsoft/onnxruntime-go"
)

type Scaler struct {
	Mean  []float64 `json:"mean"`
	Scale []float64 `json:"scale"`
}

type FXModel struct {
	env     *ort.Env
	session *ort.Session
	scaler  Scaler
}

func LoadScaler(path string) (Scaler, error) {
	var s Scaler
	data, err := os.ReadFile(path)
	if err != nil {
		return s, err
	}
	err = json.Unmarshal(data, &s)
	return s, err
}

func Normalize(input []float64, scaler Scaler) []float32 {
	out := make([]float32, len(input))
	for i := range input {
		out[i] = float32((input[i] - scaler.Mean[i]) / scaler.Scale[i])
	}
	return out
}

func NewFXModel(modelPath, scalerPath string) (*FXModel, error) {
	env, err := ort.NewEnv()
	if err != nil {
		return nil, err
	}

	session, err := env.NewSession(modelPath)
	if err != nil {
		return nil, err
	}

	scaler, err := LoadScaler(scalerPath)
	if err != nil {
		return nil, err
	}

	return &FXModel{
		env:     env,
		session: session,
		scaler:  scaler,
	}, nil
}

func (m *FXModel) Predict(features []float64) (int, []float32, error) {
	if len(features) != len(m.scaler.Mean) {
		return 0, nil, fmt.Errorf("feature size mismatch")
	}

	input := Normalize(features, m.scaler)

	tensor, err := ort.NewTensor(
		ort.TensorElementDataTypeFloat,
		[]int64{1, int64(len(input))},
		input,
	)
	if err != nil {
		return 0, nil, err
	}

	output, err := m.session.Run(map[string]*ort.Tensor{
		"input": tensor,
	})
	if err != nil {
		return 0, nil, err
	}

	logits := output["output"].FloatData()
	pred := argmax(logits)

	return pred - 1, logits, nil
}

func argmax(x []float32) int {
	maxIdx := 0
	for i := 1; i < len(x); i++ {
		if x[i] > x[maxIdx] {
			maxIdx = i
		}
	}
	return maxIdx
}
