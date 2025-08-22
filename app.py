import streamlit as st
import pandas as pd
import numpy as np
from pycoingecko import CoinGeckoAPI
from catboost import CatBoostClassifier
from sklearn.preprocessing import LabelEncoder
import plotly.graph_objects as go
import plotly.express as px
import time

st.set_page_config(
    page_title="TED Crypto Scan",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    /* Import Font Awesome */
    @import url('https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.0.0/css/all.min.css');
    
    /* dark theme */
    .main { background-color: #000000; color: #ffffff; }
    .stApp { background-color: #000000; color: #ffffff; }
    
    /* dark header and menu */
    header[data-testid="stHeader"] { background-color: #000000 !important; height: 0px; }
    .stApp > header { background-color: transparent; }
    .css-1rs6os, .css-17ziqus, .css-1d391kg, .css-1adrfps { background-color: #000000; }
    
    /* sidebar styling */
    .stSidebar { background-color: #000000; border-right: 2px solid #ff6b35; color: #ffffff; }
    
    /* text white except dropdown */
    *:not(.stSelectbox *) { color: #ffffff !important; }
    
    /* dropdown with readable text */
    .stSelectbox div, .stSelectbox span, .stSelectbox input, .stSelectbox option { 
        color: #000000 !important; 
        background-color: #ffffff !important; 
    }
    [data-testid="stSelectbox"] div, [data-testid="stSelectbox"] span { 
        color: #000000 !important; 
        background-color: #ffffff !important; 
    }
    
    /* Prediction cards */
    .prediction-success { background: linear-gradient(135deg, #22c55e 0%, #16a34a 100%); padding: 25px; border-radius: 15px; border: 2px solid #22c55e; color: #000000; text-align: center; box-shadow: 0 8px 32px rgba(34, 197, 94, 0.4); margin: 15px 0; font-weight: bold; }
    .prediction-warning { background: linear-gradient(135deg, #eab308 0%, #ca8a04 100%); padding: 25px; border-radius: 15px; border: 2px solid #eab308; color: #000000; text-align: center; box-shadow: 0 8px 32px rgba(234, 179, 8, 0.4); margin: 15px 0; font-weight: bold; }
    .prediction-danger { background: linear-gradient(135deg, #ef4444 0%, #dc2626 100%); padding: 25px; border-radius: 15px; border: 2px solid #ef4444; color: #ffffff; text-align: center; box-shadow: 0 8px 32px rgba(239, 68, 68, 0.4); margin: 15px 0; font-weight: bold; }
    .prediction-info { background: linear-gradient(135deg, #1a1a1a 0%, #333333 100%); padding: 25px; border-radius: 15px; border: 2px solid #ff6b35; color: #ffffff; text-align: center; box-shadow: 0 8px 32px rgba(255, 107, 53, 0.3); margin: 15px 0; font-weight: bold; }
    
    /* Prediction card text sizing */
    .prediction-success h2, .prediction-warning h2, .prediction-danger h2, .prediction-info h2 {
        font-size: 28px !important;
        margin: 0 0 15px 0 !important;
        font-weight: 800 !important;
        line-height: 1.2 !important;
    }
    .prediction-success p, .prediction-warning p, .prediction-danger p, .prediction-info p {
        font-size: 16px !important;
        margin: 8px 0 !important;
        font-weight: 600 !important;
        line-height: 1.4 !important;
    }
    .prediction-success strong, .prediction-warning strong, .prediction-danger strong, .prediction-info strong {
        font-size: 18px !important;
        font-weight: 700 !important;
    }
    
    /* title with orange gradient */
    h1 { background: linear-gradient(90deg, #ff6b35 0%, #ff8c42 50%, #ffa500 100%); -webkit-background-clip: text; -webkit-text-fill-color: transparent; background-clip: text; font-weight: bold; text-align: center; font-size: 3rem; }
    
    /* feature cards */
    .feature-card { background: linear-gradient(135deg, #000000 0%, #1a1a1a 100%); padding: 20px; border-radius: 12px; border: 1px solid #ff6b35; margin: 10px 0; box-shadow: 0 4px 6px rgba(255, 107, 53, 0.2); transition: all 0.3s ease; text-align: center; }
    .feature-card:hover { transform: translateY(-2px); box-shadow: 0 8px 15px rgba(255, 107, 53, 0.4); border-color: #ff8c42; }
    .feature-card h4 { color: #ffffff; margin: 0 0 10px 0; font-size: 14px; font-weight: 600; }
    .feature-card h3 { margin: 5px 0; font-size: 20px; font-weight: bold; color: #ff6b35; }
    .feature-card p { color: #cccccc; margin: 5px 0 0 0; font-size: 12px; }
    
    /* metric cards */
    .metric-card { background: linear-gradient(135deg, #000000 0%, #1a1a1a 100%); padding: 25px; border-radius: 15px; border: 2px solid #ff6b35; box-shadow: 0 8px 32px rgba(255, 107, 53, 0.3); transition: all 0.3s ease; text-align: center; margin: 10px 0; color: #ffffff; }
    .metric-card:hover { transform: translateY(-5px); box-shadow: 0 15px 40px rgba(255, 107, 53, 0.5); border-color: #ff8c42; }
    .metric-card * { color: #ffffff !important; }
    
    /* Icon styling for metric cards */
    .metric-icon {
        color: #ffffff !important;
        font-size: 18px;
        margin-right: 8px;
        vertical-align: middle;
    }
    
    /* buttons */
    .stButton > button { background: linear-gradient(135deg, #ff6b35 0%, #ff8c42 100%); color: #000000; border: none; border-radius: 8px; font-weight: bold; transition: all 0.3s ease; }
    .stButton > button:hover { background: linear-gradient(135deg, #ff8c42 0%, #ffa500 100%); transform: translateY(-2px); box-shadow: 0 5px 15px rgba(255, 107, 53, 0.4); }
            
    /* white dividers */
    hr, .main hr, .stApp hr, div[data-testid="stMarkdownContainer"] hr { 
        border: 1px solid #ffffff !important; 
        background-color: #ffffff !important; 
        color: #ffffff !important; 
        margin: 20px 0 !important;
    }
</style>
""", unsafe_allow_html=True)

model = CatBoostClassifier()
model.load_model("model/catboost_tuned_model.cbm")

@st.cache_data
def get_top_50_coins_by_market_cap():
    cg = CoinGeckoAPI()
    try:
        top_coins = cg.get_coins_markets(vs_currency='usd', per_page=50, page=1, order='market_cap_desc')
        return [coin['id'] for coin in top_coins]
    except Exception as e:
        st.error(f"Error fetching top 50 coins: {e}")
        return [
            "bitcoin", "ethereum", "tether", "binancecoin", "solana", "ripple", "usd-coin", 
            "cardano", "dogecoin", "avalanche-2", "chainlink", "tron", "polygon", "polkadot",
            "uniswap", "internet-computer", "ethereum-classic", "litecoin", "bitcoin-cash",
            "shiba-inu", "near", "stellar", "cosmos", "algorand", "vechain", "filecoin",
            "hedera-hashgraph", "cronos", "fantom", "the-sandbox", "decentraland", "aave",
            "theta-token", "flow", "elrond-enetwork", "tezos", "klaytn", "neo", "bittorrent",
            "chiliz", "maker", "eos", "pancakeswap-token", "compound", "kusama", "dash",
            "zilliqa", "waves", "thorchain", "zcash"
        ]

selected_features = [
    'ma_60',
    'price_volume_ratio',
    'volume_volatility',
    'momentum_acceleration_level1',
    'ma_ratio_7_90',
    'price_from_high',
    'total_volume_momentum_lag7',
    'volume_mean',
    'total_volume_momentum_lag30',
    'price_vs_ma7',
    'volume_trend_14d',
    'total_volume_return_lag7',
    'rsi_divergence_level3',
    'total_volume_return_lag30',
    'last14d_volatility',
    'ma_ratio_7_14'
]

top_50_coins = get_top_50_coins_by_market_cap()


with st.sidebar:
    
    st.markdown("### Ted Crypto Scanner")
    st.success("ML-Powered Cryptocurrency Price Prediction")    
    st.markdown("## Configuration")
    coin_id = st.selectbox(
        "", 
        top_50_coins,
        help="Top 50 cryptocurrencies by market cap"
    )
    
    st.markdown("---")
    st.markdown("### Analysis Settings")
    
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Period", "90 Days", help="Optimized for ML accuracy")
    with col2:
        st.metric("Features", "16", help="Technical indicators")
        
    st.markdown("---")
    st.markdown("### Model Information")
    st.code("Algorithm: CatBoost\nAccuracy: 70%+\nLast Updated: 2025-08-20", language="text")
    
    st.markdown("---")
    st.markdown("### Disclaimer")
    st.warning("This is for educational purposes only. Not financial advice!")

@st.cache_data
def fetch_coin_data(coin_id, days=90):
    cg = CoinGeckoAPI()
    try:
        data = cg.get_coin_market_chart_by_id(id=coin_id, vs_currency='usd', days=90)
        
        prices = data.get('prices', [])
        market_caps = data.get('market_caps', [])
        total_volumes = data.get('total_volumes', [])
        
        df_prices = pd.DataFrame(prices, columns=['timestamp', 'price'])
        df_market_caps = pd.DataFrame(market_caps, columns=['timestamp', 'market_cap'])
        df_volumes = pd.DataFrame(total_volumes, columns=['timestamp', 'total_volume'])
        
        df = df_prices.merge(df_market_caps, on='timestamp').merge(df_volumes, on='timestamp')
        df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
        df['coin'] = coin_id
        
        return df
    except Exception as e:
        st.error(f"Error fetching data for {coin_id}: {e}")
        return None

def add_lag(df, lags=[1, 7, 14, 30]):
    df_lag = df.sort_values(['coin', 'timestamp']).copy()
    
    for col in ['price', 'total_volume', 'market_cap']:
        for lag in lags:
            df_lag[f'{col}_lag{lag}'] = df_lag.groupby('coin')[col].shift(lag)
    
    return df_lag

def calculate_features_optimized(df):
    def safe_divide(a, b, default=0):
        return np.where(b != 0, a / b, default)
    
    def calculate_rsi_vectorized(prices, period):
        if len(prices) < period + 1:
            return 50.0
        changes = np.diff(prices[-(period+1):])
        gains = changes[changes > 0]
        losses = np.abs(changes[changes < 0])
        avg_gain = np.mean(gains) if len(gains) > 0 else 0
        avg_loss = np.mean(losses) if len(losses) > 0 else 0
        return 100 - (100 / (1 + safe_divide(avg_gain, avg_loss, 0))) if avg_loss > 0 else 50.0
    
    features = []
    
    for coin in df['coin'].unique():
        coin_data = df[df['coin'] == coin].sort_values('timestamp')
        
        if len(coin_data) > 0:
            prices = coin_data['price'].values
            volumes = coin_data['total_volume'].values
            market_caps = coin_data['market_cap'].values
            n = len(prices)
            
            price_stats = {
                'mean': np.mean(prices), 'std': np.std(prices), 'min': np.min(prices),
                'max': np.max(prices), 'current': prices[-1]
            }
            volume_stats = {
                'mean': np.mean(volumes), 'std': np.std(volumes), 'current': volumes[-1]
            }
            mcap_stats = {
                'mean': np.mean(market_caps), 'std': np.std(market_caps), 'current': market_caps[-1]
            }
            
            price_range = price_stats['max'] - price_stats['min']
            
            returns = {}
            for period in [7, 14, 30, 60]:
                returns[f'last{period}d'] = safe_divide(prices[-1] - prices[-period], prices[-period]) * 100 if n >= period else 0
            returns['last90d'] = safe_divide(prices[-1] - prices[0], prices[0]) * 100
            
            volatilities = {}
            for period in [7, 14, 30, 60, 90]:
                if n >= period:
                    volatilities[f'last{period}d'] = safe_divide(np.std(prices[-period:]), np.mean(prices[-period:]))
                else:
                    volatilities[f'last{period}d'] = safe_divide(price_stats['std'], price_stats['mean'])
            
            mas = {}
            for period in [7, 14, 30, 60]:
                mas[period] = np.mean(prices[-period:]) if n >= period else price_stats['mean']
            mas[90] = price_stats['mean']
            
            ma_ratios = {}
            ma_comparisons = {}
            price_vs_ma = {}
            for p1 in [7, 14, 30, 60, 90]:
                price_vs_ma[p1] = safe_divide(price_stats['current'], mas[p1]) * 100 - 100
                for p2 in [14, 30, 60, 90]:
                    if p1 < p2:
                        ma_ratios[f'{p1}_{p2}'] = safe_divide(mas[p1], mas[p2], 1)
                        ma_comparisons[f'{p1}_above_{p2}'] = int(mas[p1] > mas[p2])
            
            rsi_7 = calculate_rsi_vectorized(prices, 7)
            rsi_14 = calculate_rsi_vectorized(prices, 14)
            rsi_30 = calculate_rsi_vectorized(prices, 30)
            
            volume_trends = {}
            mcap_changes = {}
            for period in [7, 14, 30, 60]:
                if n >= period and volumes[-period] > 0:
                    volume_trends[f'{period}d'] = safe_divide(volumes[-1] - volumes[-period], volumes[-period]) * 100
                if n >= period and market_caps[-period] > 0:
                    mcap_changes[f'{period}d'] = safe_divide(market_caps[-1] - market_caps[-period], market_caps[-period]) * 100
            volume_trends['90d'] = safe_divide(volumes[-1] - volumes[0], volumes[0]) * 100 if volumes[0] > 0 else 0
            mcap_changes['90d'] = safe_divide(market_caps[-1] - market_caps[0], market_caps[0]) * 100 if market_caps[0] > 0 else 0
            
            vol_mas = {} 
            for period in [7, 14, 30, 60]:
                vol_mas[period] = np.mean(volumes[-period:]) if n >= period else volume_stats['mean']

            volume_ratios = {}
            for period in [7, 14, 30, 60]:
                for p2 in [14, 30, 60]:
                    if period < p2:
                        volume_ratios[f'{period}_{p2}'] = safe_divide(vol_mas[period], vol_mas[p2], 1)
            
            if n >= 20:
                bb_ma = np.mean(prices[-20:])
                bb_std = np.std(prices[-20:])
                bb_upper = bb_ma + (2 * bb_std)
                bb_lower = bb_ma - (2 * bb_std)
                bb_position = safe_divide(price_stats['current'] - bb_lower, bb_upper - bb_lower, 0.5)
                bb_squeeze = safe_divide(bb_upper - bb_lower, bb_ma, 0)
            else:
                bb_position = 0.5
                bb_squeeze = 0
            
            trend_consistencies = {}
            for period in [30, 60, 90]:
                trend_consistencies[f'{period}d'] = np.corrcoef(np.arange(period), prices[-period:])[0,1] if n >= period else 0
            
            lag_features = {}
            for col_base, col_values in [('price', prices), ('total_volume', volumes), ('market_cap', market_caps)]:
                for lag in [1, 7, 14, 30]:
                    lag_col = f'{col_base}_lag{lag}'
                    if lag_col in coin_data.columns:
                        lag_val = coin_data[lag_col].iloc[-1]
                        if not pd.isna(lag_val) and lag_val > 0:
                            current_val = col_values[-1]
                            lag_features[f'{col_base}_return_lag{lag}'] = safe_divide(current_val - lag_val, lag_val) * 100
                            lag_features[f'{col_base}_momentum_lag{lag}'] = safe_divide(current_val, lag_val, 1)
            
            if 'price_lag7' in coin_data.columns and 'price_lag14' in coin_data.columns:
                lag7 = coin_data['price_lag7'].iloc[-1]
                lag14 = coin_data['price_lag14'].iloc[-1]
                if not pd.isna(lag7) and not pd.isna(lag14) and lag7 > 0 and lag14 > 0:
                    short_trend = safe_divide(price_stats['current'] - lag7, lag7)
                    long_trend = safe_divide(lag7 - lag14, lag14)
                    lag_features['trend_consistency_7vs14'] = int((short_trend > 0 and long_trend > 0) or (short_trend < 0 and long_trend < 0))
            
            if 'price_lag1' in coin_data.columns and 'price_lag7' in coin_data.columns:
                lag1 = coin_data['price_lag1'].iloc[-1]
                lag7 = coin_data['price_lag7'].iloc[-1]
                if not pd.isna(lag1) and not pd.isna(lag7) and lag7 > 0:
                    lag_features['momentum_acceleration_1vs7'] = safe_divide(price_stats['current'], lag1, 1) - safe_divide(lag1, lag7, 1)
            
            features.append({
                'coin': coin,
                'price_mean': price_stats['mean'],
                'price_volatility': safe_divide(price_stats['std'], price_stats['mean']),
                'price_range_pct': safe_divide(price_range, price_stats['mean']) * 100,
                'price_position': safe_divide(price_stats['current'] - price_stats['min'], price_range, 0.5),
                'price_zscore': safe_divide(price_stats['current'] - price_stats['mean'], price_stats['std']),
                'high_low_ratio': safe_divide(price_stats['max'], price_stats['min'], 1),
                'current_vs_high': safe_divide(price_stats['current'], price_stats['max'], 1),
                'current_vs_low': safe_divide(price_stats['current'], price_stats['min'], 1),
                'price_from_high': safe_divide(price_stats['max'] - price_stats['current'], price_stats['max']),
                'price_from_low': safe_divide(price_stats['current'] - price_stats['min'], price_stats['min']),
                
                **{f'last{k}': v for k, v in returns.items()},
                **{f'{k}_volatility': v for k, v in volatilities.items()},
                **{f'ma_{k}': v for k, v in mas.items()},
                **{f'price_vs_ma{k}': v for k, v in price_vs_ma.items()},
                **{f'ma_ratio_{k}': v for k, v in ma_ratios.items()},
                **{f'ma{k}': v for k, v in ma_comparisons.items()},
                
                'ma_level1_bullish_alignment': int(mas[7] > mas[14] > mas[30]),
                'ma_level2_bullish_alignment': int(mas[14] > mas[30] > mas[60]),
                'ma_level3_bullish_alignment': int(mas[30] > mas[60] > mas[90]),
                
                'rsi_7': rsi_7, 'rsi_14': rsi_14, 'rsi_30': rsi_30,
                'rsi_divergence_level1': rsi_7 - rsi_14,
                'rsi_divergence_level2': rsi_7 - rsi_30,
                'rsi_divergence_level3': rsi_14 - rsi_30,
                'rsi_avg': (rsi_7 + rsi_14 + rsi_30) / 3,
                'rsi_oversold_7': int(rsi_7 < 30), 'rsi_overbought_7': int(rsi_7 > 70),
                'rsi_oversold_14': int(rsi_14 < 30), 'rsi_overbought_14': int(rsi_14 > 70),
                'rsi_oversold_30': int(rsi_30 < 30), 'rsi_overbought_30': int(rsi_30 > 70),
                
                'bb_position': bb_position, 'bb_squeeze': bb_squeeze,
                
                'momentum_acceleration_level1': returns['last7d'] - returns['last14d'],
                'momentum_acceleration_level2': returns['last14d'] - returns['last30d'],
                'momentum_acceleration_level3': returns['last30d'] - returns['last90d'],
                
                **{f'trend_consistency_{k}': v for k, v in trend_consistencies.items()},
                
                'volume_mean': volume_stats['mean'],
                'volume_volatility': safe_divide(volume_stats['std'], volume_stats['mean']),
                **{f'volume_trend_{k}': v for k, v in volume_trends.items()},
                'volume_vs_avg': safe_divide(volume_stats['current'], volume_stats['mean']) * 100 - 100,
                'volume_zscore': safe_divide(volume_stats['current'] - volume_stats['mean'], volume_stats['std']),
                
                **{f'vol_ma_{k}': v for k, v in vol_mas.items()},
                **{f'volume_ratio_{k}': v for k, v in volume_ratios.items()},
                
                'mcap_volatility': safe_divide(mcap_stats['std'], mcap_stats['mean']),
                **{f'mcap_change_{k}': v for k, v in mcap_changes.items()},
                
                'price_volume_ratio': safe_divide(price_stats['current'], volume_stats['current']),
                'mcap_volume_ratio': safe_divide(mcap_stats['current'], volume_stats['current']),
                
                'price_skewness': float(pd.Series(prices).skew()) if n > 2 else 0,
                'price_kurtosis': float(pd.Series(prices).kurtosis()) if n > 3 else 0,
                
                **lag_features
            })
                
    return pd.DataFrame(features)

def calculate_features(df):
    
    df_with_lags = add_lag(df, lags=[1, 7, 14, 30])
    features_df = calculate_features_optimized(df_with_lags)
    
    return features_df

st.write(f"### Analysis for **{coin_id.upper()}**")

with st.spinner("Fetching latest market data..."):
    df = fetch_coin_data(coin_id)

if df is not None and len(df) > 0:

    st.markdown(f"""
    <div class="metric-card">
        <h4><i class="fas fa-calendar-alt metric-icon"></i>Data Period</h4>
        <p><strong>{df['timestamp'].min().strftime('%Y-%m-%d')}</strong> to <strong>{df['timestamp'].max().strftime('%Y-%m-%d')}</strong></p>
    </div>
    """, unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns(3)
    with col1:
        current_price = df['price'].iloc[-1]
        st.markdown(f"""
        <div class="metric-card">
            <h4><i class="fas fa-dollar-sign metric-icon"></i>Current Price</h4>
            <h2>${current_price:,.2f}</h2>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        price_change = ((df['price'].iloc[-1] - df['price'].iloc[0]) / df['price'].iloc[0]) * 100
        color = "#10b981" if price_change >= 0 else "#ef4444"
        arrow_icon = "fas fa-arrow-up" if price_change >= 0 else "fas fa-arrow-down"
        st.markdown(f"""
        <div class="metric-card">
            <h4><i class="fas fa-chart-line metric-icon"></i>90-Day Return</h4>
            <h2 style="color: {color}"><i class="{arrow_icon}" style="color: {color}; margin-right: 8px;"></i>{price_change:+.2f}%</h2>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        market_cap = df['market_cap'].iloc[-1]
        st.markdown(f"""
        <div class="metric-card">
            <h4><i class="fas fa-building metric-icon"></i>Market Cap</h4>
            <h2>${market_cap:,.0f}</h2>
        </div>
        """, unsafe_allow_html=True)


    st.markdown("### Price Chart")
    
    price_min = df['price'].min()
    price_max = df['price'].max()
    price_range = price_max - price_min
    y_padding = price_range * 0.05  
    y_min = max(0, price_min - y_padding)
    y_max = price_max + y_padding
    
    fig_price = go.Figure()
    fig_price.add_trace(go.Scatter(
        x=df['timestamp'], 
        y=df['price'], 
        mode='lines',
        name='Price',
        line=dict(color='#ff6b35', width=3),
        fill='tonexty',
        fillcolor='rgba(255, 107, 53, 0.1)'
    ))
    fig_price.update_layout(
        title=f"{coin_id.upper()} - 90 Day Price Movement",
        xaxis_title="Date",
        yaxis_title="Price (USD)",
        yaxis=dict(
            range=[y_min, y_max],
            tickformat='$,.2f',
            gridcolor='rgba(255,107,53,0.2)'
        ),
        xaxis=dict(
            gridcolor='rgba(255,107,53,0.2)'
        ),
        template="plotly_dark",
        height=500,
        showlegend=False,
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        font=dict(color='#ffffff'),
        title_font=dict(size=20, color='#ff6b35')
    )
    st.plotly_chart(fig_price, use_container_width=True)
    
    with st.spinner("ML model is analyzing market data and making predictions..."):
        features_df = calculate_features(df)
        
        if features_df is not None:
            categorical_columns = features_df.select_dtypes(include=['object', 'category']).columns
            for col in categorical_columns:
                features_df[col] = LabelEncoder().fit_transform(features_df[col].astype(str))
            
            features_df = features_df.replace([np.inf, -np.inf], np.nan).fillna(0)
            
            X = features_df[selected_features]
            
            prediction_prob = model.predict_proba(X)[0, 1]
            prediction = model.predict(X)[0]
            
            st.markdown("### ML Prediction Results")
            
            col1, col2 = st.columns(2)
            with col1:
                if prediction_prob >= 0.8:
                    st.markdown(f"""
                    <div class="prediction-success">
                        <h2>HIGH CONFIDENCE BULLISH</h2>
                        <p>Confidence: <strong>{prediction_prob:.1%}</strong></p>
                        <p>High probability of significant price movement</p>
                    </div>
                    """, unsafe_allow_html=True)
                elif prediction_prob >= 0.6:
                    st.markdown(f"""
                    <div class="prediction-success">
                        <h2>LOW CONFIDENCE BULLISH</h2>
                        <p>Confidence: <strong>{prediction_prob:.1%}</strong></p>
                        <p>Moderate probability of price movement</p>
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    st.markdown(f"""
                    <div class="prediction-warning">
                        <h2>STABLE</h2>
                        <p>Confidence: <strong>{prediction_prob:.1%}</strong></p>
                        <p>Market conditions likely to remain stable</p>
                    </div>
                    """, unsafe_allow_html=True)
            
            with col2:

                fig_gauge = go.Figure(go.Indicator(
                    mode = "gauge+number+delta",
                    value = prediction_prob * 100,
                    domain = {'x': [0, 1], 'y': [0, 1]},
                    title = {'text': "Event Probability", 'font': {'size': 20, 'color': '#ffffff'}},
                    number = {'font': {'size': 30, 'color': '#ffffff'}},
                    gauge = {
                        'axis': {'range': [None, 100], 'tickcolor': '#ffffff'},
                        'bar': {'color': "#ff6b35", 'thickness': 0.8},
                        'bgcolor': "rgba(0,0,0,0)",
                        'borderwidth': 2,
                        'bordercolor': "#ffffff",
                        'steps': [
                            {'range': [0, 20], 'color': "rgba(239, 68, 68, 0.3)"},   
                            {'range': [20, 40], 'color': "rgba(255, 107, 53, 0.3)"}, 
                            {'range': [40, 60], 'color': "rgba(234, 179, 8, 0.3)"},  
                            {'range': [60, 80], 'color': "rgba(255, 140, 66, 0.3)"}, 
                            {'range': [80, 100], 'color': "rgba(34, 197, 94, 0.3)"}],
                        'threshold': {
                            'line': {'color': "#22c55e", 'width': 4},
                            'thickness': 0.75,
                            'value': 80}}))
                fig_gauge.update_layout(
                    height=350,
                    plot_bgcolor='rgba(0,0,0,0)',
                    paper_bgcolor='rgba(0,0,0,0)',
                    font_color='#ffffff'
                )
                st.plotly_chart(fig_gauge, use_container_width=True)
            

            st.markdown("### ML Model Feature Analysis")
            
            try:

                feature_importances = model.get_feature_importance()
                if len(feature_importances) >= len(selected_features):
                    feature_importance_df = pd.DataFrame({
                        'feature': selected_features,
                        'importance': feature_importances[:len(selected_features)]
                    }).sort_values('importance', ascending=True)
                    
                    fig_importance = px.bar(
                        feature_importance_df, 
                        x='importance', 
                        y='feature',
                        orientation='h',
                        title='Feature Importance in ML Prediction',
                        color='importance',
                        color_continuous_scale=[[0, '#ef4444'], [0.25, '#ff6b35'], [0.5, '#eab308'], [0.75, '#ff8c42'], [1, '#22c55e']],
                        height=600
                    )
                    fig_importance.update_layout(
                        plot_bgcolor='rgba(0,0,0,0)',
                        paper_bgcolor='rgba(0,0,0,0)',
                        font_color='#ffffff',
                        title_font_size=18,
                        title_font_color='#ffffff',
                        xaxis=dict(gridcolor='rgba(255,107,53,0.3)', color='#ffffff'),
                        yaxis=dict(gridcolor='rgba(255,107,53,0.3)', color='#ffffff'),
                        coloraxis_colorbar=dict(
                            title=dict(text="Importance", font=dict(color='#ffffff')),
                            tickfont=dict(color='#ffffff')
                        )
                    )
                    st.plotly_chart(fig_importance, use_container_width=True)
                else:
                    st.warning("⚠️ Feature importance data not available for all features")
            except Exception as e:
                st.warning(f"⚠️ Unable to display feature importance: {str(e)}")
                st.info("This may happen if the model doesn't support feature importance or wasn't properly trained.")

            st.markdown("### Current Market Indicators")

            feature_cols = st.columns(4)
            for i, feature in enumerate(selected_features):
                with feature_cols[i % 4]:
                    if feature in features_df.columns:
                        value = features_df[feature].iloc[0]
                        
                        try:
                            feature_importances = model.get_feature_importance()
                            if len(feature_importances) > i:
                                importance = feature_importances[i]
                            else:
                                importance = 0.0
                        except:
                            importance = 0.0
                        
                        st.markdown(f"""
                        <div class="feature-card">
                            <h4>{feature.replace('_', ' ').title()}</h4>
                            <h3>{value:.2f}</h3>
                            <p>Importance: {importance:.2f}</p>
                        </div>
                        """, unsafe_allow_html=True)
        
        else:
            st.error("Unable to calculate features. Insufficient data.")
else:
    st.error("Unable to fetch data. Please try another cryptocurrency or check your internet connection.")
