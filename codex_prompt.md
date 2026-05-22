이 저장소는 수업용 AI ETF Robo Advisor Streamlit 앱입니다.

목표:
1. app.py가 Streamlit Cloud에서 오류 없이 실행되도록 점검
2. yfinance 데이터 수집 실패 시 예외처리 강화
3. 학생들이 이해할 수 있도록 주석 보강
4. UI를 금융 대시보드처럼 더 깔끔하게 개선
5. 한국 ETF 기능은 나중에 확장할 수 있도록 구조만 제안하고 기본 앱에서는 pykrx 의존성을 제거
6. README.md와 DEPLOYMENT.md를 초보자도 따라할 수 있게 정리

주의:
- pykrx는 기본 requirements.txt에 넣지 말 것
- 기본 앱은 미국 ETF와 yfinance만으로 실행되게 할 것
- 교육용 시뮬레이션이며 투자 권유가 아니라는 문구를 유지할 것
