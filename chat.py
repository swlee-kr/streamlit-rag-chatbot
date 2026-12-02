import itertools
import uuid

import streamlit as st

from llm import get_ai_message, get_qa_chain

st.set_page_config(page_title="소득세 챗봇", page_icon="🤖")

st.title("🤖 소득세 챗봇")
st.caption("소득세에 관련된 모든것을 답해드립니다!")


@st.cache_resource
def load_qa_chain():
    return get_qa_chain()


if "message_list" not in st.session_state:
    st.session_state.message_list = []

# 브라우저 탭(세션)마다 고유한 session_id -> 탭끼리 대화 기록이 섞이지 않음
if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())

for message in st.session_state.message_list:
    with st.chat_message(message["role"]):
        st.write(message["content"])

if user_question := st.chat_input(placeholder="소득세에 관련된 궁금한 내용들을 말씀해주세요"):
    with st.chat_message("user"):
        st.write(user_question)

    st.session_state.message_list.append({"role": "user", "content": user_question})

    # 대화 기록은 체인이 session_id별로 관리한다 (message_list는 화면 표시용)
    ai_stream = get_ai_message(user_question, st.session_state.session_id, load_qa_chain())
    with st.chat_message("ai"):
        # 검색 등으로 첫 글자가 나오기 전까지만 스피너를 보여주고, 이후엔 타이핑하듯 출력
        with st.spinner("답변을 생성하는 중입니다"):
            first_chunk = next(ai_stream, "")
        ai_message = st.write_stream(itertools.chain([first_chunk], ai_stream))
    st.session_state.message_list.append({"role": "ai", "content": ai_message})
