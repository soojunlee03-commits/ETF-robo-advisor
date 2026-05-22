# AI ETF Robo Advisor Prototype

## 프로젝트 개요
개인의 위험성향을 분석하고, ETF 가격 데이터를 불러와 위험-수익 지표를 계산한 뒤,
머신러닝 군집화와 포트폴리오 최적화를 통해 맞춤형 ETF 포트폴리오를 추천하는 수업용 프로토타입입니다.

본 앱은 교육용 시뮬레이션이며 실제 투자 권유가 아닙니다.

## 주요 기능
1. 투자자 위험성향 설문
2. 미국 ETF 가격 데이터 자동 수집
3. CAGR, 변동성, Sharpe Ratio, MDD 계산
4. 고위험·저수익 ETF 필터링
5. K-Means 기반 ETF 군집화
6. 목표수익률 기반 포트폴리오 최적화
7. 추천 ETF 비중 출력
8. 백테스트 누적수익률 그래프
9. ETF 상관관계 Heatmap

## 설치 방법
```bash
pip install -r requirements.txt
```

## 실행 방법
```bash
streamlit run app.py
```

## Streamlit Cloud 배포
1. GitHub에 이 프로젝트 파일 업로드
2. Streamlit Community Cloud 접속
3. New app 클릭
4. GitHub 저장소 선택
5. Main file path에 `app.py` 입력
6. Deploy 클릭
