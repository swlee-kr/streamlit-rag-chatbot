# 🤖 소득세 챗봇 (Streamlit RAG Chatbot)

한국 소득세법 문서를 근거로 질문에 답하는 RAG 챗봇입니다.

**👉 배포 주소: https://tax-chatbot-kr.streamlit.app/**

![소득세 챗봇 실행 화면](docs/screenshot.png)

## 주요 기능

- **소득세법 기반 답변**: Pinecone에 저장된 소득세법 조문을 검색해서 근거 조문과 함께 답변합니다
- **세금 계산**: 근로소득공제·세율 표로 단계별 계산 (예: 연봉 5천만원 → 산출세액 4,177,500원)
- **대화 기록**: 이전 대화를 기억해서 "그럼 7천만원이면요?" 같은 후속 질문을 이해합니다
- **스트리밍 응답**: 답변이 생성되는 대로 실시간 출력
- **근거 없는 답변 방지**: 자료에 없는 내용은 지어내지 않고 "찾을 수 없습니다"라고 답합니다

## 동작 구조

```
사용자 질문
  → ① 사전 체인      : 일상 표현을 법률 용어로 변환 (직장인 → 거주자)
  → ② 질문 재작성    : 대화 기록을 보고 독립적인 질문으로 변환
  → ③ 검색           : Pinecone에서 관련 조문 4개 검색
  → ④ 답변 생성      : 검색 결과 + few-shot 예시 + 대화 기록으로 Gemini가 답변
```

## 기술 스택

| 구분 | 사용 기술 |
|---|---|
| UI | Streamlit |
| LLM | Google Gemini (`gemini-3.5-flash-lite`) |
| 임베딩 | Google Gemini (`gemini-embedding-2`) |
| 벡터 DB | Pinecone |
| 프레임워크 | LangChain (`create_history_aware_retriever`, `create_retrieval_chain`, `RunnableWithMessageHistory`) |

## 파일 구성

| 파일 | 설명 |
|---|---|
| `chat.py` | Streamlit 채팅 화면 |
| `llm.py` | RAG 체인 (사전 체인, 히스토리, 프롬프트) |
| `config.py` | few-shot 답변 예시 |
| `add_tax_tables.py` | 원본 문서에 빠진 표(제47조 근로소득공제, 제55조 세율)를 Pinecone에 추가하는 스크립트 |

## 로컬 실행

```bash
git clone https://github.com/swlee-kr/streamlit-rag-chatbot.git
cd streamlit-rag-chatbot
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

`.env` 파일을 만들고 API 키를 넣습니다.

```
GOOGLE_API_KEY=...
PINECONE_API_KEY=...
```

```bash
streamlit run chat.py
```

> Pinecone의 `tax-index-gemini` 인덱스에 소득세법 문서가 미리 저장되어 있어야 합니다.

## 참고

- 계산 결과는 본인 기본공제(150만원)만 가정한 **산출세액**이며, 실제 납부세액은 각종 공제·세액공제에 따라 달라집니다.
- LLM 응답이므로 중요한 세무 판단은 국세청 또는 세무 전문가에게 확인하세요.
