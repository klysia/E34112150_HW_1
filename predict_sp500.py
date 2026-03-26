# 載入函式庫
import yfinance as yf
import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
import matplotlib.pyplot as plt
import seaborn as sns
import os

# =================================================================
# 1. 視覺化與全域設定
# =================================================================
# 使用 Seaborn 的白底風格
sns.set_theme(style="whitegrid")

def fetch_data():
    """
    功能：從 yfinance 下載 S&P 500 指數 (^GSPC) 的歷史收盤價。
    時間範圍：2021-01-01 至 2025-12-31。
    """
    ticker = "^GSPC"
    start_date = "2021-01-01"
    end_date = "2025-12-31"
    
    print(f"[*] 正在從 yfinance 下載 {ticker} 指數數據...")
    # auto_adjust=False 確保獲取原始收盤價 (Close)
    data = yf.download(ticker, start=start_date, end=end_date, auto_adjust=False)
    # 將s&p500指數中的close抓下來
    # 處理 yfinance 可能產生的多級索引 (MultiIndex)，確保返回單一的 'Close' 欄位
    if isinstance(data.columns, pd.MultiIndex):
        if 'Close' in data.columns.levels[0]:
            df_close = data['Close']
            # 單一標的時可能返回 Series 或單欄 DataFrame，統一轉換為 DataFrame
            df = df_close.iloc[:, 0].to_frame(name='Close') if isinstance(df_close, pd.DataFrame) else df_close.to_frame(name='Close')
        else:
            # 備選：搜尋名稱中包含 Close 的欄位
            close_col = [c for c in data.columns if 'Close' in c]
            df = data[close_col[0]].to_frame(name='Close')
    else:
        df = data[['Close']].copy()
    
    return df   # 最後回傳所有抓到close的資料

def prepare_data(df, window=20):
    """
    功能：將價格數據轉換為機器學習所需的特徵 (X) 與標籤 (y)。
    
    【核心設計邏輯】：
    1. 採用「收益率 (Returns)」作為訓練目標：
       - 原因：2025 年指數創下歷史新高，樹狀模型 (XGBoost/RF) 無法預測超出訓練集範圍的數值。
       - 解決：將預測目標改為「變動比例」，模型能學習市場動態而不受絕對價格範圍限制。
       
    2. 嚴格防止「先見之明偏誤 (Look-ahead Bias)」：
       - 在預測第 T 天時，特徵 (X) 僅包含至第 T-1 天為止的已知收益率。
       - 程式碼明確切割：X[T] = [Return_T-window, ..., Return_T-1]。
    """
    # 確保數據按正確日期排序
    df = df.sort_index()
    prices = df['Close'].values.flatten()
    
    # 因為用決策樹會遇到上限的問題，所以利用收益率來預測
    # 計算每日收益率：(當日收盤價 / 前日收盤價 - 1)
    # returns 長度比 prices 少 1 位，returns[j] 表示從 prices[j] 到 prices[j+1] 的變化
    returns = np.diff(prices) / prices[:-1]
    
    X, y_price, y_return, dates, prev_prices = [], [], [], [], []
    
    # 使用滑動窗口 (window=20) 構建數據集
    # i 是我們想要預測的「目標日期」索引
    for i in range(window + 1, len(prices)):
        # 特徵 (X)：目標日前 20 個交易日的收益率
        # 注意：returns[i-1] 是「i-1 到 i」的變化，這是我們要預測的標籤，因此特徵只能切到 i-1 之前
        feat = returns[i-window-1 : i-1]
        X.append(feat)
        
        # 標籤 (y)：目標日 i 的真實收益率 (即 i-1 到 i 的變動)
        y_return.append(returns[i-1])
        
        # 輔助紀錄資訊：真實價格、日期、前一日價格 (用於還原預測價格)
        y_price.append(prices[i])
        dates.append(df.index[i])
        prev_prices.append(prices[i-1])
        
    return np.array(X), np.array(y_price), np.array(y_return), pd.to_datetime(dates), np.array(prev_prices)

def main():
    # ---------------------------------------------------------
    # 第一步：獲取與預處理數據
    # ---------------------------------------------------------
    df = fetch_data()
    if len(df) == 0: 
        print("[-] 錯誤：無法獲取 S&P 500 數據。")
        return
    
    # 構建 20 天滑動窗口特徵
    window_size = 20
    X, y_price, y_return, dates, prev_prices = prepare_data(df, window_size)
    
    # ---------------------------------------------------------
    # 第二步：劃分訓練集與測試集 (維持時間序，不打亂)
    # ---------------------------------------------------------
    # 訓練集 (Training Set)：2021-01-01 至 2024-12-31
    # 測試集 (Testing Set)： 2025-01-01 至 2025-12-31
    train_mask = (dates <= '2024-12-31')
    test_mask = (dates >= '2025-01-01') & (dates <= '2025-12-31')
    
    X_train, y_ret_train = X[train_mask], y_return[train_mask]
    dates_train, y_pr_train, prev_pr_train = dates[train_mask], y_price[train_mask], prev_prices[train_mask]
    
    X_test, y_ret_test = X[test_mask], y_return[test_mask]
    dates_test, y_pr_test, prev_pr_test = dates[test_mask], y_price[test_mask], prev_prices[test_mask]
    
    print(f"[*] 訓練樣本數: {len(X_train)} (至 {dates_train.max().date()})")
    print(f"[*] 測試樣本數: {len(X_test)} ({dates_test.min().date()} ~ {dates_test.max().date()})")
    
    # ---------------------------------------------------------
    # 第三步：模型建立與訓練 (預測目標為「收益率」)
    # ---------------------------------------------------------
    print("[*] 正在訓練 XGBoost 增強樹模型...")
    xgb_model = xgb.XGBRegressor(n_estimators=100, learning_rate=0.05, max_depth=5, random_state=42)
    xgb_model.fit(X_train, y_ret_train)
    
    print("[*] 正在訓練 Random Forest 隨機森林模型...")
    rf_model = RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42)
    rf_model.fit(X_train, y_ret_train)
    
    # --------------------------------------------------------
    # 第四步：進行預測並「價格還原」
    # --------------------------------------------------------
    # 1. Baseline 邏輯：昨日價格預測法 (Naive Forecast)
    # 預測當天的價格等於前一天的真實收盤價
    baseline_pr_test_pred = prev_pr_test
    
    # 2. 測試集模型預測 (預測價格 = 前一日收盤價 * (1 + 預測收益率))
    xgb_ret_test_pred = xgb_model.predict(X_test)
    rf_ret_test_pred = rf_model.predict(X_test)
    
    xgb_pr_test_pred = prev_pr_test * (1 + xgb_ret_test_pred)
    rf_pr_test_pred = prev_pr_test * (1 + rf_ret_test_pred)
    
    # 3. 訓練集模型預測 (僅用於完整數據記錄表格)
    xgb_ret_train_pred = xgb_model.predict(X_train)
    rf_ret_train_pred = rf_model.predict(X_train)
    
    xgb_pr_train_pred = prev_pr_train * (1 + xgb_ret_train_pred)
    rf_pr_train_pred = prev_pr_train * (1 + rf_ret_train_pred)
    

    # 第五步：計算平均誤差 (MSE)

    # 計算各模型的 Mean Squared Error
    baseline_mse = mean_squared_error(y_pr_test, baseline_pr_test_pred)
    xgb_mse = mean_squared_error(y_pr_test, xgb_pr_test_pred)
    rf_mse = mean_squared_error(y_pr_test, rf_pr_test_pred)
    
    # 按照使用者要求順序印出 MSE，方便比較
    print("-" * 50)
    print(f"Baseline (Naive Forecast) MSE: {baseline_mse:.2f}")
    print(f"XGBoost Test MSE (基於價格):     {xgb_mse:.2f}")
    print(f"Random Forest Test MSE (基於價格): {rf_mse:.2f}")
    print("-" * 50)
    

    # 第六步：保存紀錄文件 (Excel 與 CSV)
    # ---------------------------------------------------------
    # 為了確保 Excel 格式相容，移除日期的時區資訊 (Timezone-naive)
    dates_train_nv = dates_train.tz_localize(None) if dates_train.tzinfo else dates_train
    dates_test_nv = dates_test.tz_localize(None) if dates_test.tzinfo else dates_test

    train_record = pd.DataFrame({
        'Date': dates_train_nv, 'Real Label': y_pr_train,
        'XGB_Predicted': xgb_pr_train_pred, 'XGB_Error': xgb_pr_train_pred - y_pr_train,
        'RF_Predicted': rf_pr_train_pred, 'RF_Error': rf_pr_train_pred - y_pr_train
    })
    
    test_record = pd.DataFrame({
        'Date': dates_test_nv, 'Real Label': y_pr_test,
        'XGB_Predicted': xgb_pr_test_pred, 'XGB_Error': xgb_pr_test_pred - y_pr_test,
        'RF_Predicted': rf_pr_test_pred, 'RF_Error': rf_pr_test_pred - y_pr_test
    })
    
    # 保存 Excel (切換為 xlsxwriter 引擎以提高相容性)
    output_xlsx = "sp500_prediction_results.xlsx"
    try:
        with pd.ExcelWriter(output_xlsx, engine='xlsxwriter') as writer:
            train_record.to_excel(writer, sheet_name='Training_Set', index=False)
            test_record.to_excel(writer, sheet_name='Testing_Set', index=False)
    except Exception as e:
        print(f"[-] Excel 儲存失敗 (可能是檔案已被開啟): {e}")
    
    # 多加一個 CSV 備份，以防 Excel 還是打不開 (CSV 是最通用的格式)
    output_csv = "sp500_prediction_results.csv"
    pd.concat([train_record.assign(Set='Train'), test_record.assign(Set='Test')]).to_csv(output_csv, index=False, encoding='utf-8-sig')

    print(f"[*] 預測數據已保存至 {output_xlsx} 與 {output_csv}")
    
    # ---------------------------------------------------------
    # 第七步：視覺化分析 - 繪製預測與實際走勢圖
    # ---------------------------------------------------------
    plt.ioff() # 關閉交互模式
    for name, pred, filename, color in [('XGBoost', xgb_pr_test_pred, 'xgboost_chart.png', 'royalblue'), 
                                         ('Random Forest', rf_pr_test_pred, 'random_forest_chart.png', 'forestgreen')]:
        plt.figure(figsize=(14, 7))
        # 繪製真實價格（黑線）
        plt.plot(dates_test, y_pr_test, label='Real Price', color='black', linewidth=1.5, alpha=0.7)
        # 繪製預測價格（虛線）
        plt.plot(dates_test, pred, label=f'{name} Predicted', linestyle='--', color=color)
        
        plt.title(f'S&P 500 (2025 Test Set): Real vs {name} Predicted', fontsize=14)
        plt.xlabel('Date')
        plt.ylabel('Price (USD)')
        plt.legend()
        plt.tight_layout()
        plt.savefig(filename)
    
    print("[*] 視覺化趨勢圖表已生成完成。")

if __name__ == "__main__":
    main()
