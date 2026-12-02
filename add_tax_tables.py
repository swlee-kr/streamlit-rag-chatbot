"""tax.docx에서 빠진 표(제47조 근로소득공제, 제55조 세율)를 텍스트로 Pinecone에 추가한다.

원본 docx의 표가 이미지라서 텍스트 변환 시 사라졌기 때문에 보충용으로 넣는다.
고정 id를 써서 여러 번 실행해도 중복 저장되지 않고 덮어쓴다.

실행: .venv/bin/python add_tax_tables.py
"""
from langchain_core.documents import Document
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from dotenv import load_dotenv

load_dotenv()

ARTICLE_47 = """제47조(근로소득공제) 근로소득공제 표
① 근로소득이 있는 거주자(직장인, 근로자, 월급쟁이)에 대해서는 해당 과세기간에 받는 총급여액(연봉)에서 다음의 금액을 공제한다. 다만, 공제액이 2천만원을 초과하는 경우에는 2천만원을 공제한다.

| 총급여액 | 공제액 |
|---|---|
| 500만원 이하 | 총급여액의 100분의 70 |
| 500만원 초과 1천500만원 이하 | 350만원 + (총급여액 - 500만원) × 100분의 40 |
| 1천500만원 초과 4천500만원 이하 | 750만원 + (총급여액 - 1천500만원) × 100분의 15 |
| 4천500만원 초과 1억원 이하 | 1천200만원 + (총급여액 - 4천500만원) × 100분의 5 |
| 1억원 초과 | 1천475만원 + (총급여액 - 1억원) × 100분의 2 |

근로소득금액 = 총급여액 - 근로소득공제
"""

ARTICLE_55 = """제55조(세율) 종합소득세율 표
① 거주자의 종합소득에 대한 소득세는 해당 연도의 종합소득과세표준에 다음의 세율을 적용하여 계산한 금액(이하 "종합소득산출세액"이라 한다)을 그 세액으로 한다.

| 종합소득 과세표준 | 세율 |
|---|---|
| 1,400만원 이하 | 과세표준의 6퍼센트 |
| 1,400만원 초과 5,000만원 이하 | 84만원 + (1,400만원을 초과하는 금액의 15퍼센트) |
| 5,000만원 초과 8,800만원 이하 | 624만원 + (5,000만원을 초과하는 금액의 24퍼센트) |
| 8,800만원 초과 1억5천만원 이하 | 1,536만원 + (8,800만원을 초과하는 금액의 35퍼센트) |
| 1억5천만원 초과 3억원 이하 | 3,706만원 + (1억5천만원을 초과하는 금액의 38퍼센트) |
| 3억원 초과 5억원 이하 | 9,406만원 + (3억원을 초과하는 금액의 40퍼센트) |
| 5억원 초과 10억원 이하 | 1억 7,406만원 + (5억원을 초과하는 금액의 42퍼센트) |
| 10억원 초과 | 3억 8,406만원 + (10억원을 초과하는 금액의 45퍼센트) |

종합소득과세표준 = 종합소득금액 - 종합소득공제(기본공제, 추가공제, 특별소득공제 등)
"""

docs = [
    Document(page_content=ARTICLE_47, metadata={"source": "tax_tables", "article": "제47조"}),
    Document(page_content=ARTICLE_55, metadata={"source": "tax_tables", "article": "제55조"}),
]

embedding = GoogleGenerativeAIEmbeddings(model="gemini-embedding-2")
database = PineconeVectorStore.from_existing_index(index_name="tax-index-gemini", embedding=embedding)
database.add_documents(docs, ids=["tax-table-article-47", "tax-table-article-55"])
print("표 문서 2개 저장 완료")
