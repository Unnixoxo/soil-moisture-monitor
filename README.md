# 전국 표준유역 토양수분 위험도 모니터 (Streamlit)

claude.ai 프로토타입과 동일한 로직(계절성 보정 백분위, 시점별 직접회귀 예측,
28일 백테스트 검증, Claude API 요약)을 실제 배포 가능한 Streamlit 앱으로 옮긴 버전입니다.

## 로컬에서 실행해보기

```bash
pip install -r requirements.txt
cp .streamlit/secrets.toml.example .streamlit/secrets.toml
# secrets.toml 안의 ANTHROPIC_API_KEY 값을 실제 키로 교체
streamlit run app.py
```

## Streamlit Community Cloud로 배포하기

1. 이 폴더를 GitHub 저장소에 올리기
   - **주의**: `.streamlit/secrets.toml` (실제 키가 든 파일)은 `.gitignore`에 이미
     포함되어 있어 커밋되지 않습니다. `secrets.toml.example`만 커밋하세요.
2. [share.streamlit.io](https://share.streamlit.io) 접속 → GitHub 계정 연동
3. "New app" → 저장소/브랜치/`app.py` 경로 선택 → Deploy
4. 배포 후 **App settings → Secrets**에 아래 내용 붙여넣기:
   ```toml
   ANTHROPIC_API_KEY = "sk-ant-실제키"
   ```
5. 저장하면 자동 재시작되고, 발급된 `*.streamlit.app` URL이
   보고서의 "서비스 URL" 항목에 들어갈 실제 값입니다.

## 데이터 갱신하기

지금은 `data/merged_soil_moisture.csv` (2023-01~2025-06 병합본)를 사용합니다.
공공데이터포털에서 새 버전을 받으면:

1. 새 CSV를 기존 파일 형식(`일자` + 유역별 컬럼)에 맞춰 병합
2. `data/merged_soil_moisture.csv` 교체 후 재배포
   (또는 오픈API 활용신청 후 `load_merged_csv`를 API 호출로 대체해 자동화 가능)

데이터가 최신화되면 "참고 추정(미래)" 구간이 실제 최신 시점 기준으로
자동 재계산되어, 그때는 진짜 미래 예측으로서 의미를 갖게 됩니다.

## 파일 구조

```
app.py                 # Streamlit UI 메인
data_processing.py      # 통계·백테스트·예측 로직 (검증된 핵심 로직)
data/merged_soil_moisture.csv
requirements.txt
.streamlit/secrets.toml.example
```
