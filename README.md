# 台股 AI 技術分析網站

## 專案簡介

這是一個以 Flask、Bootstrap 5 與 yfinance 建立的台股技術分析參考工具。使用者輸入台股股票代號後，系統會自動抓取日 K 資料、計算技術指標、產生技術分數與 BUY / HOLD / SELL 訊號，並輔以大盤環境、相對大盤強弱、量價結構與 BUY 訊號簡易回測。

## 目前功能

- 台股股票代號輸入
- 自動嘗試上市 `.TW` 與上櫃 `.TWO`
- 可選擇回測資料期間：`1y`、`2y`、`5y`
- MA5、MA10、MA20
- RSI
- MACD
- KD
- DMI / ADX
- 技術分析加權評分
- 風險扣分
- 大盤環境判斷 `^TWII`
- 個股相對大盤強弱
- 量價結構分析
- BUY / HOLD / SELL
- Chart.js 收盤價與均線圖
- BUY 訊號簡易回測

## 回測說明

BUY 訊號簡易回測不是完整交易回測，而是訊號品質統計。當歷史某日最終技術分數大於等於 70 時，系統會觀察未來 5、10、20 個交易日的報酬率、勝率、20 日最差報酬與 20 日最大不利跌幅。

回測資料期間可選：

- `1y`
- `2y`
- `5y`

大盤環境 `^TWII` 會跟隨使用者選擇的期間抓取，讓個股、大盤、相對大盤強弱與回測資料期間保持一致。

本系統使用 yfinance `auto_adjust=True` 抓取調整後 Open / High / Low / Close 價格，以降低 ETF 分割與除權息造成的回測失真。回測也會排除疑似資料異常的極端報酬。

切換 `1y`、`2y`、`5y` 後，BUY 訊號次數與回測統計可能改變；最新技術分數主要反映最新一天，因此不一定會隨資料期間改變。

目前回測未包含：

- 手續費
- 證交稅
- 滑價
- 停損
- 停利
- 資金曲線

## 專案結構

```text
app.py
requirements.txt
templates/
  index.html
static/
  style.css
```

## 安裝方式

```powershell
pip install -r requirements.txt
```

如果 Windows 找不到 `pip`，可改用：

```powershell
py -m pip install -r requirements.txt
```

## 執行方式

```powershell
flask --app app run --debug
```

或：

```powershell
python app.py
```

啟動後開啟：

```text
http://127.0.0.1:5000
```

## Render 部署方式

1. 將專案推到 GitHub
2. 到 Render 建立 New Web Service
3. 連接 GitHub repository
4. 設定：

Build Command:

```text
pip install -r requirements.txt
```

Start Command:

```text
gunicorn app:app
```

5. 部署完成後，Render 會提供公開網址。

Render 免費版可能會在閒置後休眠，第一次開啟網站可能需要等待冷啟動。本系統使用 yfinance 抓取資料，若 Yahoo Finance 暫時無法回應，可能會出現資料抓取失敗。

## 免責聲明

本系統僅供技術分析與學習參考，不構成投資建議。
