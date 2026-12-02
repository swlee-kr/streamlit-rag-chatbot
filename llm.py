from dotenv import load_dotenv
from langchain_classic.chains import RetrievalQA
from langchain_core.prompts import PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_pinecone import PineconeVectorStore

load_dotenv()

INDEX_NAME = "tax-index-gemini"

QA_PROMPT = PromptTemplate.from_template("""[Identity]
- 당신은 최고의 한국 소득세 전문가 입니다
- [Context]를 참고해서 사용자의 질문에 답변해주세요
- 금액 계산이 필요한 질문이면 [Context]의 표(근로소득공제, 세율 등)를 이용해 단계별로 계산하고 최종 금액을 제시해주세요
- 질문에 없는 공제 항목은 기본공제(본인 150만원)만 있다고 가정하고, 가정한 내용을 함께 밝혀주세요

[Context]
{context}

Question: {question}
""")


def get_retriever():
    
    embedding = GoogleGenerativeAIEmbeddings(model="gemini-embedding-2")
    database = PineconeVectorStore.from_existing_index(index_name=INDEX_NAME, embedding=embedding)
    return database.as_retriever(search_kwargs={"k": 4})


def get_llm():
    return ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")


def get_qa_chain():
    return RetrievalQA.from_chain_type(
        get_llm(),
        retriever=get_retriever(),
        chain_type_kwargs={"prompt": QA_PROMPT},
    )


def get_ai_message(user_message, qa_chain=None):
    qa_chain = qa_chain or get_qa_chain()
    ai_message = qa_chain.invoke({"query": user_message})
    return ai_message["result"]
