[< 상위 폴더로 이동](README.md)

# Gemini Family (Google DeepMind)

## 1. 상세 설명 (Detailed Description)

### 정의 (Definition)

**Gemini**는 Google DeepMind가 개발한 **Native Multimodal** 모델입니다. 처음부터 텍스트뿐만 아니라 이미지, 오디오, 비디오를 동시에 학습하여, 서로 다른 모달리티 간의 이해도가 매우 높습니다.

### 주요 특징 (Key Characteristics)

- **Native Multimodal**: 텍스트 모델에 이미지 인코더를 억지로 붙인 게 아니라, 처음부터 멀티모달 데이터로 학습했습니다. 비디오를 보여주면 상황을 추론하고, 오디오 뉘앙스를 이해합니다.
- **거대한 문맥 창 (Huge Context Window)**: **Gemini 1.5 Pro**는 최대 **100만~200만 토큰**을 처리할 수 있습니다. 이는 1시간짜리 영상이나 수천 페이지의 문서를 통째로 넣고 질문할 수 있음을 의미합니다.

---

## 2. 모델 라인업 (Model Family)

1.  **Gemini Ultra**: 가장 크고 강력한 모델. 복잡한 작업용 (GPT-4급).
2.  **Gemini Pro**: 범용 모델. 대부분의 서비스(Bard/Gemini Chat)에 적용.
3.  **Gemini Flash**: 극도로 빠르고 효율적인 모델. 대량의 데이터 처리나 실시간 응답에 최적화.
4.  **Gemini Nano**: 모바일 기기(Pixel, Galaxy)에서 오프라인으로 돌아가는 온디바이스(On-device) 모델.

---

## 3. 강점 (Strengths)

- **생태계 통합**: Google Docs, Gmail, Drive 등 구글 워크스페이스와 연동되어 개인화된 비서 역할을 수행합니다.
- **긴 문맥 성능**: 수백 개의 코드 파일을 한 번에 분석하거나, 전체 코드베이스를 이해하는 데 독보적입니다.
