"""
전국 표준유역 토양수분 위험도 모니터 (Streamlit)
데이터: 한국수자원조사기술원 「주요 유역별 토양수분량 자료」(공공데이터포털)

배포: Streamlit Community Cloud
- ANTHROPIC_API_KEY 는 st.secrets 로 관리 (코드에 절대 하드코딩하지 않음)
"""

import os
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from data_processing import (
    HORIZON,
    backtest_basin,
    compute_all_stats,
    forward_forecast_basin,
    load_merged_csv,
)

# ── 페이지 설정 ──────────────────────────────────────────────
st.set_page_config(
    page_title="전국 표준유역 토양수분 위험도 모니터",
    page_icon="💧",
    layout="wide",
)

DATA_PATH = os.path.join(os.path.dirname(__file__), "data", "merged_soil_moisture.csv")


# ── 데이터 로드 & 계산 (캐시로 반복 계산 방지) ───────────────────
@st.cache_data(show_spinner="데이터를 불러오는 중...")
def get_data():
    df = load_merged_csv(DATA_PATH)
    cols = [c for c in df.columns if c not in ("일자", "doy")]
    stats = compute_all_stats(df, cols)
    return df, cols, stats


@st.cache_data(show_spinner=False)
def get_backtest(col: str):
    df, _, _ = get_data()
    return backtest_basin(df, col, HORIZON)


@st.cache_data(show_spinner=False)
def get_forecast(col: str):
    df, _, _ = get_data()
    return forward_forecast_basin(df, col, HORIZON)


df, cols, stats = get_data()
last_date = df["일자"].max()

# ── 헤더 ──────────────────────────────────────────────
st.title("💧 전국 표준유역 토양수분 위험도 모니터")
st.caption(
    f"데이터 최신일 **{last_date.date()}** · 표준유역 **{len(stats)}개** · "
    "계절성 보정 백분위 + 28일 백테스트 검증 기반"
)

with st.expander("ℹ️ 방법론 요약", expanded=False):
    st.markdown(
        """
        - **백분위 / Z-score**: 같은 달(month) 과거 분포 대비 현재값의 상대적 위치
        - **예측**: 유역별 계절 기후값(±7일 순환 평균) + 시점별 직접회귀(direct-horizon regression)
        - **백테스트**: 최근 28일을 학습에서 제외한 뒤 예측 → 실제값과 비교해 오차(MAE) 산출
        - ⚠️ 데이터 최신일 이후 구간의 "참고 추정"은 강수 이벤트가 반영되지 않은 통계적 추정치이며,
          최신 데이터 확보 시 동일 로직으로 자동 재계산됩니다.
        """
    )

st.divider()

left, right = st.columns([1.15, 1], gap="large")

# ── 왼쪽: 검색/정렬/테이블 ──────────────────────────────────────
with left:
    st.subheader("유역 목록")
    c1, c2 = st.columns([2, 1.2])
    with c1:
        query = st.text_input("유역명 또는 권역 검색", placeholder="예: 경안천, 낙동강권역")
    with c2:
        sort_option = st.selectbox(
            "정렬",
            ["건조 위험 순", "습윤 순", "Z-score 낮은 순", "하락 추세 순", "유역명 순"],
        )

    view = stats.copy()
    if query:
        q = query.strip().lower()
        view = view[view["name"].str.lower().str.contains(q) | view["region"].str.lower().str.contains(q)]

    sort_map = {
        "건조 위험 순": ("pct", True),
        "습윤 순": ("pct", False),
        "Z-score 낮은 순": ("z", True),
        "하락 추세 순": ("trend", True),
        "유역명 순": ("name", True),
    }
    sort_col, ascending = sort_map[sort_option]
    view = view.sort_values(sort_col, ascending=ascending)

    display_df = view[["region", "name", "latest", "pct", "z", "trend"]].rename(
        columns={
            "region": "권역", "name": "유역", "latest": "최신값",
            "pct": "당월 백분위(%)", "z": "Z-score", "trend": "28일 추세",
        }
    )

    event = st.dataframe(
        display_df,
        use_container_width=True,
        height=520,
        hide_index=True,
        on_select="rerun",
        selection_mode="single-row",
    )

    selected_col = None
    if event.selection and event.selection.get("rows"):
        sel_idx = event.selection["rows"][0]
        selected_col = view.iloc[sel_idx]["col"]

# ── 오른쪽: 상세 분석 ──────────────────────────────────────
with right:
    st.subheader("유역 상세 분석")

    if not selected_col:
        st.info("왼쪽 목록에서 행을 선택하면 백테스트 검증 결과와 AI 요약이 표시됩니다.")
    else:
        row = stats[stats["col"] == selected_col].iloc[0]
        bt = get_backtest(selected_col)
        fc = get_forecast(selected_col)

        status = (
            "🔴 심각 건조" if row["pct"] <= 10 else
            "🟠 건조 주의" if row["pct"] <= 30 else
            "🔵 과습 주의" if row["pct"] >= 90 else
            "🟢 평년 범위"
        )
        st.markdown(f"### {row['region']} · {row['name']}  {status}")
        st.caption(f"CODE {row['code']} · 데이터 최신일 {last_date.date()}")

        m1, m2, m3 = st.columns(3)
        m1.metric("최신 토양수분량", f"{row['latest']:.3f}")
        m2.metric("당월 백분위", f"하위 {row['pct']:.1f}%")
        m3.metric("28일 백테스트 오차(MAE)", f"{bt['mae']:.4f}" if bt and bt["mae"] is not None else "-")

        # ── 차트: 실측 + 백테스트 예측(겹침 구간) + 참고 추정(미래) ──
        hist_tail = df[["일자", selected_col]].dropna().tail(60)
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=hist_tail["일자"], y=hist_tail[selected_col],
            mode="lines", name="실측값", line=dict(color="#175358", width=2.5),
        ))
        if bt:
            bt_dates = pd.to_datetime(bt["dates"])
            fig.add_trace(go.Scatter(
                x=bt_dates, y=bt["hi"], mode="lines", line=dict(width=0),
                showlegend=False, hoverinfo="skip",
            ))
            fig.add_trace(go.Scatter(
                x=bt_dates, y=bt["lo"], mode="lines", line=dict(width=0),
                fill="tonexty", fillcolor="rgba(125,91,166,0.20)",
                name="백테스트 80% 구간", hoverinfo="skip",
            ))
            fig.add_trace(go.Scatter(
                x=bt_dates, y=bt["mean"], mode="lines", name="백테스트 예측",
                line=dict(color="#7D5BA6", width=2, dash="dash"),
            ))
        if fc:
            fc_dates = pd.to_datetime(fc["dates"])
            fig.add_trace(go.Scatter(
                x=fc_dates, y=fc["mean"], mode="lines", name="참고 추정(미래)",
                line=dict(color="#9AA6A2", width=1.5, dash="dot"),
            ))
        fig.update_layout(
            height=320, margin=dict(l=10, r=10, t=10, b=10),
            legend=dict(orientation="h", yanchor="bottom", y=1.02),
            yaxis_title="m³/m³",
        )
        st.plotly_chart(fig, use_container_width=True)

        st.warning(
            "⚠️ 회색 점선(데이터 최신일 이후)은 강수 이벤트가 반영되지 않은 참고용 추정치입니다. "
            "실제 서비스에서는 데이터가 매번 갱신될 때마다 이 구간이 좁아지고 자동 재계산됩니다.",
            icon="⚠️",
        )

        st.divider()

        # ── AI 요약 (서버 사이드에서 API 키로 안전하게 호출) ──
        st.markdown("#### 🤖 AI 요약 (Claude)")
        if st.button("이 유역 요약 생성", type="primary"):
            api_key = st.secrets.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_API_KEY")
            if not api_key:
                st.error(
                    "ANTHROPIC_API_KEY가 설정되지 않았습니다. "
                    "Streamlit Cloud의 App settings → Secrets에 등록해주세요."
                )
            else:
                with st.spinner("생성 중..."):
                    try:
                        import anthropic

                        client = anthropic.Anthropic(api_key=api_key)
                        prompt = f"""다음은 한국 표준유역 토양수분 모니터링 통계와 28일 백테스트 검증 결과입니다.
일반 국민이 이해하기 쉬운 한국어로 2~4문장 요약을 작성하세요.
과장하지 말고 수치에 근거해 담백하게, 모델 정확도(오차 수준)와
데이터가 최신 시점({last_date.date()}) 기준이라는 한계도 짧게 언급하세요.

유역명: {row['region']} {row['name']}
최신 토양수분량: {row['latest']} m³/m³
당월(계절성 보정) 백분위: 하위 {row['pct']}%
Z-score: {row['z']}
최근 28일 추세 기울기: {row['trend']}
28일 백테스트 예측 오차(MAE): {bt['mae'] if bt else '-'} m³/m³"""

                        resp = client.messages.create(
                            model="claude-sonnet-4-6",
                            max_tokens=340,
                            messages=[{"role": "user", "content": prompt}],
                        )
                        text = "".join(block.text for block in resp.content if hasattr(block, "text"))
                        st.markdown(text)
                    except Exception as e:
                        st.error(f"AI 요약 생성 중 오류가 발생했습니다: {e}")

st.divider()
st.caption(
    "프로토타입 · 데이터 출처: 한국수자원조사기술원 「주요 유역별 토양수분량 자료」(공공데이터포털) · "
    "위험도 스코어링·예측 로직은 자체 통계 모델이며 참고용입니다."
)
