import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from scipy.optimize import minimize
import plotly.express as px
import plotly.graph_objects as go

st.set_page_config(
    page_title="AI ETF Robo Advisor Prototype",
    page_icon="📊",
    layout="wide"
)

RISK_FREE_RATE = 0.035

DEFAULT_TICKERS = [
    "SPY", "QQQ", "SCHD", "TLT", "IEF", "BND", "GLD",
    "VNQ", "SOXX", "IWM", "VIG", "HYG", "JEPI"
]


@st.cache_data(show_spinner=False)
def load_price_data(tickers, start_date, end_date):
    """yfinance를 이용하여 미국 ETF 가격 데이터를 불러옵니다."""
    data = yf.download(
        tickers,
        start=start_date,
        end=end_date,
        auto_adjust=True,
        progress=False,
        group_by="column"
    )

    if data.empty:
        return pd.DataFrame()

    if isinstance(data.columns, pd.MultiIndex):
        if "Close" in data.columns.get_level_values(0):
            prices = data["Close"].copy()
        else:
            prices = data.xs("Close", axis=1, level=1, drop_level=True).copy()
    else:
        prices = data[["Close"]].copy()
        prices.columns = tickers[:1]

    prices = prices.dropna(axis=1, how="all")
    prices = prices.ffill().dropna()
    return prices


def calculate_mdd(series):
    running_max = series.cummax()
    drawdown = series / running_max - 1
    return drawdown.min()


def calculate_metrics(prices):
    """ETF별 CAGR, 변동성, Sharpe Ratio, MDD 등을 계산합니다."""
    daily_returns = prices.pct_change().dropna()
    rows = []

    for ticker in prices.columns:
        price = prices[ticker].dropna()
        returns = daily_returns[ticker].dropna()

        if len(price) < 252:
            continue

        years = len(price) / 252
        cagr = (price.iloc[-1] / price.iloc[0]) ** (1 / years) - 1
        volatility = returns.std() * np.sqrt(252)
        sharpe = (cagr - RISK_FREE_RATE) / volatility if volatility > 0 else np.nan
        mdd = calculate_mdd(price)

        return_1y = price.iloc[-1] / price.iloc[-252] - 1 if len(price) >= 252 else np.nan
        return_3y = price.iloc[-1] / price.iloc[-756] - 1 if len(price) >= 756 else np.nan
        ma_200 = price.rolling(200).mean()
        uptrend = int(price.iloc[-1] > ma_200.iloc[-1]) if len(price) >= 200 else 0

        rows.append({
            "ETF": ticker,
            "CAGR": cagr,
            "Volatility": volatility,
            "Sharpe": sharpe,
            "MDD": mdd,
            "Return_1Y": return_1y,
            "Return_3Y": return_3y,
            "Uptrend_200MA": uptrend
        })

    if not rows:
        return pd.DataFrame()

    return pd.DataFrame(rows).set_index("ETF")


def investor_risk_profile(age, horizon, loss_tolerance, experience, crash_action, fomo, income_stability):
    """투자자의 재무적 특성과 행동재무학적 반응을 점수화합니다."""
    score = 0

    if age < 35:
        score += 15
    elif age < 50:
        score += 10
    elif age < 65:
        score += 5
    else:
        score += 2

    if horizon >= 10:
        score += 20
    elif horizon >= 5:
        score += 15
    elif horizon >= 3:
        score += 8
    else:
        score += 3

    score += {"5% 이하": 2, "10%": 8, "20%": 15, "30% 이상": 22}[loss_tolerance]
    score += {"거의 없음": 3, "보통": 8, "많음": 13}[experience]
    score += {"즉시 매도": 0, "일부 매도": 5, "그대로 보유": 12, "추가 매수": 18}[crash_action]
    score += {"거의 없음": 3, "보통": 7, "강함": 10}[fomo]
    score += {"불안정": 2, "보통": 6, "안정적": 10}[income_stability]

    score = min(score, 100)

    if score <= 30:
        profile = "안정형"
    elif score <= 50:
        profile = "안정추구형"
    elif score <= 70:
        profile = "균형형"
    elif score <= 85:
        profile = "적극형"
    else:
        profile = "공격형"

    return score, profile


def filter_etfs(metrics, min_sharpe=0.0, max_mdd=-0.50, cagr_quantile=0.30):
    """고위험·저수익 ETF를 제거합니다."""
    df = metrics.replace([np.inf, -np.inf], np.nan).dropna(
        subset=["CAGR", "Volatility", "Sharpe", "MDD"]
    ).copy()

    if df.empty:
        return df

    cagr_cutoff = df["CAGR"].quantile(cagr_quantile)
    filtered = df[
        (df["CAGR"] >= cagr_cutoff) &
        (df["Sharpe"] >= min_sharpe) &
        (df["MDD"] >= max_mdd)
    ].copy()

    if len(filtered) < 3:
        filtered = df.sort_values("Sharpe", ascending=False).head(min(6, len(df)))

    return filtered.sort_values("Sharpe", ascending=False)


def cluster_etfs(metrics, n_clusters=4):
    """K-Means로 ETF를 위험-수익 특성별로 군집화합니다."""
    features = ["CAGR", "Volatility", "Sharpe", "MDD", "Return_1Y", "Uptrend_200MA"]
    df = metrics[features].replace([np.inf, -np.inf], np.nan).dropna().copy()

    result = metrics.copy()
    result["Cluster"] = pd.NA

    if len(df) < 2:
        return result

    k = min(n_clusters, len(df))
    scaler = StandardScaler()
    X = scaler.fit_transform(df)

    model = KMeans(n_clusters=k, random_state=42, n_init=10)
    result.loc[df.index, "Cluster"] = model.fit_predict(X)
    result["Cluster"] = result["Cluster"].astype("Int64")

    return result


def portfolio_performance(weights, expected_returns, cov_matrix):
    port_return = float(np.dot(weights, expected_returns))
    port_vol = float(np.sqrt(np.dot(weights.T, np.dot(cov_matrix, weights))))
    sharpe = (port_return - RISK_FREE_RATE) / port_vol if port_vol > 0 else np.nan
    return port_return, port_vol, sharpe


def optimize_portfolio(returns, target_return=None, objective="max_sharpe"):
    expected_returns = returns.mean() * 252
    cov_matrix = returns.cov() * 252
    n = len(expected_returns)

    bounds = tuple((0.0, 0.45) for _ in range(n))
    init = np.array([1 / n] * n)
    constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1}]

    if target_return is not None:
        constraints.append({
            "type": "ineq",
            "fun": lambda w: np.dot(w, expected_returns) - target_return
        })

    if objective == "min_vol":
        def obj(w):
            return portfolio_performance(w, expected_returns, cov_matrix)[1]
    else:
        def obj(w):
            sharpe = portfolio_performance(w, expected_returns, cov_matrix)[2]
            return -sharpe if np.isfinite(sharpe) else 999

    result = minimize(obj, init, method="SLSQP", bounds=bounds, constraints=constraints)

    if not result.success:
        result = minimize(
            obj,
            init,
            method="SLSQP",
            bounds=bounds,
            constraints=[{"type": "eq", "fun": lambda w: np.sum(w) - 1}]
        )

    weights = result.x
    port_return, port_vol, port_sharpe = portfolio_performance(weights, expected_returns, cov_matrix)
    return weights, port_return, port_vol, port_sharpe, result.success


def backtest_portfolio(prices, weights):
    returns = prices.pct_change().dropna()
    port_returns = returns @ weights
    cumulative = (1 + port_returns).cumprod()
    return cumulative


def format_metrics_table(df):
    out = df.copy()
    pct_cols = ["CAGR", "Volatility", "MDD", "Return_1Y", "Return_3Y"]
    for col in pct_cols:
        if col in out.columns:
            out[col] = out[col].map(lambda x: "" if pd.isna(x) else f"{x:.2%}")
    if "Sharpe" in out.columns:
        out["Sharpe"] = out["Sharpe"].map(lambda x: "" if pd.isna(x) else f"{x:.2f}")
    return out


st.title("📊 AI 기반 ETF Robo Advisor Prototype")
st.caption("개인 성향 분석 → ETF 데이터 분석 → 머신러닝 군집화 → 포트폴리오 추천")
st.warning("본 앱은 교육용 시뮬레이션입니다. 실제 투자 권유나 투자 자문이 아닙니다.")

with st.sidebar:
    st.header("1. ETF 데이터 설정")
    tickers_input = st.text_area(
        "미국 ETF 티커 입력",
        value=", ".join(DEFAULT_TICKERS),
        height=110
    )

    start_date = st.date_input("시작일", pd.to_datetime("2018-01-01"))
    end_date = st.date_input("종료일", pd.Timestamp.today())

    st.divider()
    st.header("2. 투자자 성향 입력")

    age = st.slider("나이", 20, 80, 45)
    horizon = st.slider("투자기간(년)", 1, 30, 10)
    target_return = st.slider("목표 연수익률", 2.0, 20.0, 8.0, step=0.5) / 100

    loss_tolerance = st.selectbox("감내 가능한 최대 손실", ["5% 이하", "10%", "20%", "30% 이상"], index=2)
    experience = st.selectbox("투자 경험", ["거의 없음", "보통", "많음"], index=1)
    crash_action = st.selectbox("시장 급락 시 행동", ["즉시 매도", "일부 매도", "그대로 보유", "추가 매수"], index=2)
    fomo = st.selectbox("FOMO 성향", ["거의 없음", "보통", "강함"], index=1)
    income_stability = st.selectbox("소득 안정성", ["불안정", "보통", "안정적"], index=2)

    st.divider()
    st.header("3. ETF 필터 조건")

    min_sharpe = st.slider("최소 Sharpe Ratio", -1.0, 2.0, 0.0, 0.1)
    max_mdd = st.slider("허용 MDD 하한", -0.80, -0.05, -0.50, 0.05)
    cagr_quantile = st.slider("CAGR 하위 제거 비율", 0.0, 0.8, 0.3, 0.1)

    run = st.button("Robo Advisor 실행", type="primary")


tab_intro, tab_app, tab_guide = st.tabs(["강의 개요", "프로토타입 실행", "수업 토론"])

with tab_intro:
    st.subheader("강의 목표")
    st.markdown(
        """
        이 프로토타입은 ETF를 단순히 국내주식, 해외주식, 채권, 대체투자처럼 분류하지 않고,
        실제 ETF의 **수익률, 변동성, Sharpe Ratio, MDD, 상관관계**를 바탕으로 분석합니다.

        최종 목표는 투자자의 위험성향과 목표수익률에 맞추어
        **실현 가능한 ETF 포트폴리오**를 추천하는 AI Robo Advisor 구조를 이해하는 것입니다.
        """
    )

    st.subheader("전체 분석 흐름")
    st.markdown(
        """
        1. 개인 투자성향 설문 입력  
        2. ETF 가격 데이터 수집  
        3. ETF별 위험-수익 지표 계산  
        4. 고위험·저수익 ETF 필터링  
        5. K-Means 기반 ETF 군집화  
        6. 위험성향별 ETF 후보군 선택  
        7. 목표수익률 기반 포트폴리오 최적화  
        8. 백테스트와 상관관계 분석  
        """
    )

with tab_app:
    if not run:
        st.info("왼쪽 사이드바에서 투자자 정보와 ETF 조건을 설정한 뒤 **Robo Advisor 실행** 버튼을 누르세요.")
    else:
        tickers = [t.strip().upper() for t in tickers_input.split(",") if t.strip()]

        with st.spinner("ETF 데이터를 불러오고 분석 중입니다..."):
            prices = load_price_data(tickers, start_date, end_date)

        if prices.empty or prices.shape[1] < 2:
            st.error("ETF 데이터를 충분히 불러오지 못했습니다. 티커 또는 기간을 확인하세요.")
            st.stop()

        metrics = calculate_metrics(prices)
        if metrics.empty or len(metrics) < 2:
            st.error("성과지표 계산에 필요한 데이터가 부족합니다. 기간을 늘리거나 ETF를 추가하세요.")
            st.stop()

        metrics_clustered = cluster_etfs(metrics)
        filtered = filter_etfs(metrics_clustered, min_sharpe=min_sharpe, max_mdd=max_mdd, cagr_quantile=cagr_quantile)

        risk_score, risk_profile = investor_risk_profile(
            age, horizon, loss_tolerance, experience, crash_action, fomo, income_stability
        )

        if risk_profile in ["안정형", "안정추구형"]:
            objective = "min_vol"
            selected = filtered.sort_values(["Volatility", "Sharpe"], ascending=[True, False]).head(5)
        elif risk_profile == "균형형":
            objective = "max_sharpe"
            selected = filtered.sort_values("Sharpe", ascending=False).head(6)
        else:
            objective = "max_sharpe"
            selected = filtered.sort_values(["CAGR", "Sharpe"], ascending=[False, False]).head(6)

        selected_tickers = list(selected.index)
        selected_prices = prices[selected_tickers].dropna()
        selected_returns = selected_prices.pct_change().dropna()

        if selected_returns.empty or len(selected_tickers) < 2:
            st.error("선택된 ETF의 수익률 데이터가 부족합니다.")
            st.stop()

        weights, port_return, port_vol, port_sharpe, opt_success = optimize_portfolio(
            selected_returns,
            target_return=target_return,
            objective=objective
        )

        portfolio = pd.DataFrame({"ETF": selected_tickers, "Weight": weights})
        portfolio = portfolio[portfolio["Weight"] > 0.01].copy()

        if portfolio.empty:
            portfolio = pd.DataFrame({
                "ETF": selected_tickers,
                "Weight": np.array([1 / len(selected_tickers)] * len(selected_tickers))
            })

        portfolio["Weight"] = portfolio["Weight"] / portfolio["Weight"].sum()

        final_tickers = list(portfolio["ETF"])
        final_weights = portfolio["Weight"].values
        final_prices = selected_prices[final_tickers]
        final_returns = final_prices.pct_change().dropna()

        cumulative = backtest_portfolio(final_prices, final_weights)
        port_mdd = calculate_mdd(cumulative)

        st.subheader("1. 투자자 위험성향 분석")

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("위험성향 점수", f"{risk_score}/100")
        col2.metric("투자자 유형", risk_profile)
        col3.metric("목표 연수익률", f"{target_return:.1%}")
        col4.metric("최적화 방식", "최소변동성" if objective == "min_vol" else "Sharpe 최대화")

        if port_return < target_return:
            st.warning(
                f"목표수익률 {target_return:.1%}에 비해 최적화된 포트폴리오의 예상수익률은 {port_return:.1%}입니다. "
                "목표수익률이 현재 ETF 후보군의 위험-수익 특성 대비 높을 수 있습니다."
            )
        else:
            st.success("목표수익률 조건을 고려한 포트폴리오가 생성되었습니다.")

        st.subheader("2. ETF 위험-수익 분석표")
        st.dataframe(format_metrics_table(metrics_clustered), use_container_width=True)

        st.subheader("3. ETF 머신러닝 군집화")

        plot_df = metrics_clustered.reset_index().copy()
        # Plotly marker size는 음수 불가입니다. Sharpe가 음수일 수 있으므로 양수형 크기 변수를 별도로 만듭니다.
        plot_df["Sharpe_Size"] = plot_df["Sharpe"].fillna(0).abs() + 0.10

        fig_cluster = px.scatter(
            plot_df,
            x="Volatility",
            y="CAGR",
            color="Cluster",
            size="Sharpe_Size",
            hover_name="ETF",
            title="ETF 위험-수익 기반 K-Means 군집화",
            labels={"Volatility": "연환산 변동성", "CAGR": "연평균수익률", "Cluster": "군집"}
        )
        st.plotly_chart(fig_cluster, use_container_width=True)

        st.subheader("4. 추천 ETF 포트폴리오")

        display_portfolio = portfolio.copy()
        display_portfolio["Weight"] = display_portfolio["Weight"].map(lambda x: f"{x:.1%}")
        st.dataframe(display_portfolio, use_container_width=True)

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("예상 연수익률", f"{port_return:.2%}")
        c2.metric("예상 변동성", f"{port_vol:.2%}")
        c3.metric("예상 Sharpe", f"{port_sharpe:.2f}")
        c4.metric("백테스트 MDD", f"{port_mdd:.2%}")

        fig_pie = px.pie(portfolio, values="Weight", names="ETF", title="추천 ETF 비중")
        st.plotly_chart(fig_pie, use_container_width=True)

        st.subheader("5. 백테스트 누적수익률")

        fig_backtest = go.Figure()
        fig_backtest.add_trace(go.Scatter(
            x=cumulative.index,
            y=cumulative.values,
            mode="lines",
            name="추천 포트폴리오"
        ))
        fig_backtest.update_layout(
            title="추천 포트폴리오 누적수익률",
            xaxis_title="Date",
            yaxis_title="Cumulative Return"
        )
        st.plotly_chart(fig_backtest, use_container_width=True)

        st.subheader("6. 추천 ETF 간 상관관계")

        corr = final_returns.corr()
        fig_corr = px.imshow(corr, text_auto=True, aspect="auto", title="ETF 상관관계 Heatmap")
        st.plotly_chart(fig_corr, use_container_width=True)

with tab_guide:
    st.subheader("수업 토론 질문")
    st.markdown(
        """
        1. 투자자의 위험성향 점수는 실제 투자 행동을 얼마나 잘 설명하는가?  
        2. CAGR 상위 ETF만 남기면 생존편향 문제가 발생하지 않는가?  
        3. Sharpe Ratio가 높은 ETF가 항상 좋은 ETF인가?  
        4. 상관관계가 낮은 ETF 조합은 위기 국면에서도 효과적인가?  
        5. 목표수익률이 너무 높을 때 Robo Advisor는 어떻게 경고해야 하는가?  
        6. 고위험·고수익 ETF와 저위험·중수익 ETF를 어떻게 조합해야 하는가?  
        """
    )

    st.subheader("확장 과제")
    st.markdown(
        """
        - 한국 ETF 데이터 추가  
        - VIX, 금리, 환율, 유가 등 거시변수 추가  
        - XGBoost로 향후 3개월 ETF 수익률 예측  
        - 경기국면별 동적 리밸런싱  
        - GPT API를 연결한 추천 사유 자동 설명  
        """
    )
