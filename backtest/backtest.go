package engine

import (
	"time"
)

type BacktestEngine struct {
	Balance   float64
	Equity    float64
	Spread    float64
	RiskPerTr float64

	Position *Position
	Trades   []Trade
}

func NewEngine(balance float64) *BacktestEngine {
	return &BacktestEngine{
		Balance:   balance,
		Equity:    balance,
		Spread:    0.0001,   // EURUSD ≈ 1 pip
		RiskPerTr: 0.01,     // 1%
	}
}

func (e *BacktestEngine) OnCandle(c Candle, signal int) {
	// 没有持仓 → 开仓
	if e.Position == nil && signal != 0 {
		e.openPosition(c, signal)
		return
	}

	// 有持仓 → 检查止损止盈
	if e.Position != nil {
		e.checkExit(c)
	}
}

func (e *BacktestEngine) openPosition(c Candle, signal int) {
	price := c.Close
	if signal == 1 {
		price += e.Spread
	} else {
		price -= e.Spread
	}

	sl := price - float64(signal)*0.0020  // 20 pip SL
	size := e.Balance * e.RiskPerTr / 0.0020

	e.Position = &Position{
		Direction: signal,
		Entry:     price,
		SL:        sl,
		Size:      size,
		OpenTime:  c.Time,
	}
}

func (e *BacktestEngine) checkExit(c Candle) {
	p := e.Position
	exit := false
	price := c.Close

	if p.Direction == 1 && c.Low <= p.SL {
		price = p.SL
		exit = true
	}
	if p.Direction == -1 && c.High >= p.SL {
		price = p.SL
		exit = true
	}

	if exit {
		e.closePosition(price, c.Time)
	}
}

func (e *BacktestEngine) closePosition(price float64, t time.Time) {
	p := e.Position
	pnl := float64(p.Direction) * (price - p.Entry) * p.Size

	e.Balance += pnl
	e.Equity = e.Balance
	e.Position = nil
}
