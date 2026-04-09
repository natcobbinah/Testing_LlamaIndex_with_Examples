import streamlit as st 
from llama_index.core import VectorStoreIndex, SimpleDirectoryReader
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.llms.groq import Groq
from llama_index.core.memory import ChatMemoryBuffer, VectorMemory, SimpleComposableMemory
from llama_index.core.llms import ChatMessage
import llama_index.core 
import os 
import tempfile 
import asyncio

llama_index.core.set_global_handler("simple")

llm = Groq(model="llama-3.3-70b-versatile", api_key=os.getenv("GROQ_API_KEY"))
embedding_model = OllamaEmbedding(model_name="nomic-embed-text")

st.set_page_config(page_title='Multi-Turn Document Q&A')
st.title("Multi-Turn Document Q&A with your PDFs")
st.markdown("Upload one or more PDF documents, then ask questions or request a summary")

uploaded_files = st.file_uploader("Upload PDF files", type=["pdf"], accept_multiple_files=True)
query = st.text_input("Enter your question:")
summarize_clicked = st.button("Summarize Document")

if uploaded_files and "documents" not in st.session_state:
    with st.spinner("Loading and indexing documents..."):
        with tempfile.TemporaryDirectory() as temp_dir:
            for uploaded_file in uploaded_files:
                file_path = os.path.join(temp_dir, uploaded_file.name)
                with open(file_path, 'wb') as f:
                    f.write(uploaded_file.getbuffer())
            
            docs = SimpleDirectoryReader(input_dir=temp_dir).load_data()
            idx = VectorStoreIndex.from_documents(docs, embed_model=embedding_model)

            st.session_state.documents = docs 
            st.session_state.index = idx 

documents = st.session_state.get("documents")
index = st.session_state.get("index")

# short-term chat memory
chat_memory = ChatMemoryBuffer.from_defaults() 

# vector-based semantic memory
vector_memory = VectorMemory.from_defaults(
    embed_model=embedding_model, 
    retriever_kwargs={"similarity_top_k":3}
)

# combine both memories 
composable_memory = SimpleComposableMemory.from_defaults(
    primary_memory=chat_memory,
    secondary_memory_sources=[vector_memory]
)

if summarize_clicked and documents:
    with st.spinner("Generating summary..."):
        full_text = "\n".join(doc.text for doc in documents)
        prompt = f"Please summarize the following document:\n\n{full_text}"
        response = llm.complete(prompt)
        st.subheader("Document Summary")
        st.write(response.text)

if query and index:
    async def process_query():
        # store user message
        user_msg = ChatMessage(role="user", content=query)
        composable_memory.put(user_msg)

        # recall memory
        memory_items = composable_memory.get(query)
        recalled_memory = "\n".join(f"{msg.role.capitalize(): {msg.conent}}" for msg in memory_items)

        # retrieve document chunks
        retriever = index.as_retriever(similarity_top_k=3)
        retrieved_nodes = retriever.retrieve(query)
        document_context = "\n".join(node.get_content() for node in retrieved_nodes)


        # construct full prompt
        prompt = f"""

        You are answering questions based on uploaded documents and memory

        Memory:
        {recalled_memory}

        Document Chunks
        {document_context}

        User Question
        {query}
        """

        # generate response 
        response = llm.complete(prompt)

        # store assistant reply
        assistant_msg = ChatMessage(rol="assistant", content = response.text)
        composable_memory.put(assistant_msg)

        # display result 
        st.subheader("Answer")
        st.write(response.text)


        asyncio.run(process_query())