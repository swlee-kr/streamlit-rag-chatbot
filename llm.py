from dotenv import load_dotenv
from langchain_classic.chains import create_history_aware_retriever, create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.chat_history import BaseChatMessageHistory, InMemoryChatMessageHistory
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, FewShotChatMessagePromptTemplate, MessagesPlaceholder
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_pinecone import PineconeVectorStore

from config import answer_examples

load_dotenv()

INDEX_NAME = "tax-index-gemini"

DICTIONARY = ["사람을 나타내는 표현 -> 거주자"]

DICTIONARY_PROMPT = ChatPromptTemplate.from_template(f"""
사용자의 질문을 보고, 우리의 사전을 참고해서 사용자의 질문을 변경해주세요.
만약 변경할 필요가 없다고 판단된다면, 사용자의 질문을 변경하지 않아도 됩니다.
그런 경우에는 질문만 리턴해주세요
변경한 질문 외에 다른 설명은 붙이지 마세요
사전: {DICTIONARY}
예시: "연봉 5천만원인 직장인의 소득세는?" -> "연봉 5천만원인 거주자의 소득세는?"

질문: {{input}}
""")

CONTEXTUALIZE_PROMPT = ChatPromptTemplate.from_messages([
    ("system", "대화 기록과 마지막 사용자 질문이 주어집니다. "
               "대화 기록 없이도 이해할 수 있는 독립적인 질문으로 바꿔주세요. "
               "질문에 답하지 말고, 필요하면 질문만 고쳐 쓰고 아니면 그대로 반환하세요."),
    MessagesPlaceholder("chat_history"),
    ("human", "{input}"),
])

# config.py의 answer_examples로 답변 형식(소득세법 제○조에 따르면...)을 예시로 보여준다
FEW_SHOT_PROMPT = FewShotChatMessagePromptTemplate(
    example_prompt=ChatPromptTemplate.from_messages([
        ("human", "{input}"),
        ("ai", "{answer}"),
    ]),
    examples=answer_examples,
)

QA_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """[Identity]
- 당신은 최고의 한국 소득세 전문가 입니다
- [Context]를 참고해서 사용자의 질문에 답변해주세요
- 답변은 "소득세법 (XX조)에 따르면"으로 시작해서 근거 조문을 밝혀주세요
- [Context]의 조문이나 표로 답하거나 계산할 수 있으면 반드시 답해주세요. 근거가 전혀 없을 때만 지어내지 말고 "제공된 소득세법 자료에서는 찾을 수 없습니다"라고 답해주세요
- 금액 계산이 필요한 질문이면 [Context]의 표(근로소득공제, 세율 등)를 이용해 단계별로 계산하고 최종 금액을 제시해주세요
- 계산할 때는 "만원" 단위를 섞지 말고 모든 금액을 원 단위 숫자(예: 5,000,000원)로 바꿔서 한 단계씩 계산해주세요
- 질문에 없는 공제 항목은 기본공제(본인 150만원)만 있다고 가정하고, 가정한 내용을 함께 밝혀주세요

[Context]
{context}"""),
    FEW_SHOT_PROMPT,
    MessagesPlaceholder("chat_history"),
    ("human", "{input}"),
])


def get_retriever():
    embedding = GoogleGenerativeAIEmbeddings(model="gemini-embedding-2")
    database = PineconeVectorStore.from_existing_index(index_name=INDEX_NAME, embedding=embedding)
    return database.as_retriever(search_kwargs={"k": 4})


def get_llm():
    return ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")


def get_dictionary_chain(llm):
    return DICTIONARY_PROMPT | llm | StrOutputParser()


store = {}


def get_session_history(session_id: str) -> BaseChatMessageHistory:
    if session_id not in store:
        store[session_id] = InMemoryChatMessageHistory()
    return store[session_id]


def get_qa_chain():
    llm = get_llm()
    history_aware_retriever = create_history_aware_retriever(llm, get_retriever(), CONTEXTUALIZE_PROMPT)
    answer_chain = create_stuff_documents_chain(llm, QA_PROMPT)
    rag_chain = create_retrieval_chain(history_aware_retriever, answer_chain)

    conversational_rag_chain = RunnableWithMessageHistory(
        rag_chain,
        get_session_history,
        input_messages_key="input",
        history_messages_key="chat_history",
        output_messages_key="answer",
    ).pick("answer")

    return {"input": get_dictionary_chain(llm)} | conversational_rag_chain


def get_ai_message(user_message, session_id, qa_chain=None):
    """답변을 한 번에 반환하지 않고 생성되는 대로 조각(str)씩 내보내는 제너레이터를 반환"""
    qa_chain = qa_chain or get_qa_chain()
    return qa_chain.stream(
        {"input": user_message},
        config={"configurable": {"session_id": session_id}},
    )
