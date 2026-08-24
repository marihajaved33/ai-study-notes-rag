import json
import os
import hashlib

import chromadb
import streamlit as st
from google import genai
from google.genai import types
from pypdf import PdfReader
from dotenv import load_dotenv
load_dotenv()

# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="AI Study Notes RAG",
    page_icon="📚",
    layout="wide",
)


# ============================================================
# 2. CONFIGURATION
# ============================================================

# You can change these through environment variables if needed.
EMBEDDING_MODEL = os.getenv(
    "GEMINI_EMBEDDING_MODEL",
    "gemini-embedding-001",
)

GENERATION_MODEL = os.getenv(
    "GEMINI_GENERATION_MODEL",
    "gemini-3.6-flash",
)

CHUNK_SIZE = 500
CHUNK_OVERLAP = 50
DEFAULT_TOP_K = 4


# ============================================================
# 3. SESSION STATE
# ============================================================

if "messages" not in st.session_state:
    st.session_state.messages = []

if "chroma_client" not in st.session_state:
    st.session_state.chroma_client = chromadb.Client()

if "collection" not in st.session_state:
    st.session_state.collection = None

if "current_quiz" not in st.session_state:
    st.session_state.current_quiz = []

if "document_name" not in st.session_state:
    st.session_state.document_name = None

if "document_hash" not in st.session_state:
    st.session_state.document_hash = None


# ============================================================
# 4. GEMINI CLIENT
# ============================================================

@st.cache_resource
def get_genai_client():
    """
    Creates and caches the Gemini client.

    The Google GenAI SDK reads GEMINI_API_KEY from
    the environment automatically.
    """
    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY was not found. "
            "Add your API key to the environment or .env configuration."
        )

    return genai.Client(api_key=api_key)


try:
    gen_client = get_genai_client()
except Exception as e:
    st.error(f"Gemini configuration error: {e}")
    st.stop()


# ============================================================
# 5. PDF EXTRACTION
# ============================================================

def extract_text_from_pdf(pdf_file):
    """
    Extract text from a PDF page by page.

    Returns:
        [
            {
                "page": 1,
                "text": "..."
            },
            ...
        ]
    """

    reader = PdfReader(pdf_file)

    extracted_data = []

    for page_number, page in enumerate(reader.pages, start=1):

        try:
            text = page.extract_text() or ""
        except Exception:
            text = ""

        text = text.strip()

        if text:
            extracted_data.append(
                {
                    "page": page_number,
                    "text": text,
                }
            )

    return extracted_data


# ============================================================
# 6. TEXT CHUNKING
# ============================================================

def chunk_text(
    extracted_data,
    chunk_size=CHUNK_SIZE,
    overlap=CHUNK_OVERLAP,
):
    """
    Split page text into overlapping chunks.

    Page metadata is preserved so that retrieved chunks
    can be cited in the final answer.
    """

    if overlap >= chunk_size:
        raise ValueError(
            "Chunk overlap must be smaller than chunk size."
        )

    chunks = []

    step = chunk_size - overlap

    for item in extracted_data:

        text = item["text"]
        page_number = item["page"]

        start = 0

        while start < len(text):

            end = start + chunk_size

            chunk = text[start:end].strip()

            if chunk:
                chunks.append(
                    {
                        "text": chunk,
                        "metadata": {
                            "page": page_number
                        },
                    }
                )

            start += step

    return chunks


# ============================================================
# 7. EMBEDDINGS
# ============================================================

def get_embedding(text):
    """
    Generate an embedding for a piece of text.
    """

    response = gen_client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=text,
    )

    return response.embeddings[0].values


# ============================================================
# 8. DOCUMENT HASH
# ============================================================

def get_file_hash(uploaded_file):
    """
    Creates a hash for the uploaded PDF.

    This helps us detect whether the user uploaded
    the same document again.
    """

    file_bytes = uploaded_file.getvalue()

    return hashlib.md5(file_bytes).hexdigest()


# ============================================================
# 9. PROCESS PDF
# ============================================================

def process_pdf(uploaded_file):

    collection_name = "study_notes_session"

    # --------------------------------------------------------
    # Check whether this document is already processed
    # --------------------------------------------------------

    file_hash = get_file_hash(uploaded_file)

    if (
        st.session_state.document_hash == file_hash
        and st.session_state.collection is not None
    ):
        st.sidebar.info("This document is already processed.")
        return

    # --------------------------------------------------------
    # Remove old collection
    # --------------------------------------------------------

    try:
        st.session_state.chroma_client.delete_collection(
            name=collection_name
        )
    except Exception:
        pass

    collection = st.session_state.chroma_client.create_collection(
        name=collection_name
    )

    # --------------------------------------------------------
    # Extract text
    # --------------------------------------------------------

    with st.spinner("Extracting text from PDF..."):

        raw_pages = extract_text_from_pdf(uploaded_file)

    if not raw_pages:

        st.sidebar.error(
            "No readable text was found in this PDF."
        )

        st.sidebar.info(
            "If your PDF contains scanned images, OCR is required."
        )

        return

    # --------------------------------------------------------
    # Chunk document
    # --------------------------------------------------------

    with st.spinner("Splitting document into chunks..."):

        chunks = chunk_text(raw_pages)

    if not chunks:

        st.sidebar.error(
            "No text chunks could be created."
        )

        return

    # --------------------------------------------------------
    # Generate embeddings
    # --------------------------------------------------------

    documents = []
    embeddings = []
    metadatas = []
    ids = []

    progress_bar = st.sidebar.progress(
        0,
        text="Generating embeddings..."
    )

    for index, chunk in enumerate(chunks):

        try:

            vector = get_embedding(
                chunk["text"]
            )

            documents.append(
                chunk["text"]
            )

            embeddings.append(
                vector
            )

            metadatas.append(
                chunk["metadata"]
            )

            ids.append(
                f"chunk_{index}"
            )

            progress_bar.progress(
                (index + 1) / len(chunks),
                text=(
                    f"Embedding chunk "
                    f"{index + 1}/{len(chunks)}"
                ),
            )

        except Exception as e:

            progress_bar.empty()

            st.sidebar.error(
                f"Embedding failed: {e}"
            )

            return

    progress_bar.empty()

    # --------------------------------------------------------
    # Store in ChromaDB
    # --------------------------------------------------------

    try:

        collection.add(
            documents=documents,
            embeddings=embeddings,
            metadatas=metadatas,
            ids=ids,
        )

    except Exception as e:

        st.sidebar.error(
            f"Could not store document in ChromaDB: {e}"
        )

        return

    # --------------------------------------------------------
    # Save state
    # --------------------------------------------------------

    st.session_state.collection = collection
    st.session_state.document_name = uploaded_file.name
    st.session_state.document_hash = file_hash

    # Reset old conversation
    st.session_state.messages = []

    # Reset old quiz
    st.session_state.current_quiz = []

    st.sidebar.success(
        f"Successfully indexed {len(chunks)} chunks!"
    )


# ============================================================
# 10. RETRIEVE RELEVANT DOCUMENTS
# ============================================================

def retrieve_documents(question, top_k=DEFAULT_TOP_K):

    if st.session_state.collection is None:
        return []

    query_embedding = get_embedding(question)

    results = st.session_state.collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
    )

    documents = results.get("documents", [[]])[0]
    metadatas = results.get("metadatas", [[]])[0]

    retrieved = []

    for document, metadata in zip(
        documents,
        metadatas
    ):

        retrieved.append(
            {
                "text": document,
                "page": metadata.get("page", "Unknown"),
            }
        )

    return retrieved


# ============================================================
# 11. RAG QUESTION ANSWERING
# ============================================================

def query_rag(question, top_k=DEFAULT_TOP_K):

    if st.session_state.collection is None:

        return (
            "Please upload and process a PDF first.",
            []
        )

    # --------------------------------------------------------
    # Retrieve relevant chunks
    # --------------------------------------------------------

    retrieved_documents = retrieve_documents(
        question,
        top_k
    )

    if not retrieved_documents:

        return (
            "I couldn't find relevant information in "
            "your uploaded notes.",
            []
        )

    # --------------------------------------------------------
    # Build context
    # --------------------------------------------------------

    context_blocks = []

    for index, item in enumerate(
        retrieved_documents,
        start=1
    ):

        context_blocks.append(
            f"""
SOURCE {index}
PAGE: {item['page']}

{item['text']}
"""
        )

    context = "\n".join(
        context_blocks
    )

    # --------------------------------------------------------
    # RAG prompt
    # --------------------------------------------------------

    prompt = f"""
You are an AI Study Assistant.

Your job is to answer the user's question using ONLY
the information contained in the provided study notes.

IMPORTANT RULES:

1. Do not use outside knowledge.
2. Do not invent information.
3. If the answer cannot be found in the context,
   say exactly:

   "I couldn't find this information in your uploaded notes."

4. Keep the answer clear and useful for a student.
5. Use markdown when appropriate.
6. When the answer is supported by a source, cite
   the page number like:

   [Page 5]

7. If multiple pages support an answer, cite all
   relevant pages.

STUDY NOTES:

{context}

USER QUESTION:

{question}

ANSWER:
"""

    # --------------------------------------------------------
    # Generate response
    # --------------------------------------------------------

    try:

        response = gen_client.models.generate_content(
            model=GENERATION_MODEL,
            contents=prompt,
        )

        answer = response.text

    except Exception as e:

        answer = (
            f"An error occurred while generating "
            f"the answer: {e}"
        )

    return answer, retrieved_documents


# ============================================================
# 12. GENERATE FLASHCARDS / QUIZ
# ============================================================

def generate_study_material(
    topic,
    mode,
    top_k=5,
):

    if st.session_state.collection is None:
        return []

    # --------------------------------------------------------
    # Retrieve relevant material
    # --------------------------------------------------------

    retrieved_documents = retrieve_documents(
        topic,
        top_k
    )

    if not retrieved_documents:
        return []

    context_blocks = []

    for item in retrieved_documents:

        context_blocks.append(
            f"[Page {item['page']}]\n"
            f"{item['text']}"
        )

    context = "\n\n".join(
        context_blocks
    )

    # --------------------------------------------------------
    # Flashcards
    # --------------------------------------------------------

    if mode == "flashcards":

        prompt = f"""
Create 3 to 5 study flashcards about:

{topic}

Use ONLY the study notes below.

Do not add information from outside knowledge.

Each flashcard should test an important definition,
concept, mechanism, or explanation.

STUDY NOTES:

{context}
"""

        schema = types.Schema(
            type=types.Type.ARRAY,
            items=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "front": types.Schema(
                        type=types.Type.STRING,
                        description=(
                            "Question or concept "
                            "shown on the front"
                        ),
                    ),
                    "back": types.Schema(
                        type=types.Type.STRING,
                        description=(
                            "Correct answer based "
                            "only on the study notes"
                        ),
                    ),
                },
                required=[
                    "front",
                    "back",
                ],
            ),
        )

    # --------------------------------------------------------
    # Quiz
    # --------------------------------------------------------

    else:

        prompt = f"""
Create a 3-question multiple-choice quiz about:

{topic}

Use ONLY the study notes below.

Do not use outside knowledge.

Each question must have exactly four options.

The correct_answer must exactly match one
of the options.

Provide a short explanation for the correct answer.

STUDY NOTES:

{context}
"""

        schema = types.Schema(
            type=types.Type.ARRAY,
            items=types.Schema(
                type=types.Type.OBJECT,
                properties={

                    "question": types.Schema(
                        type=types.Type.STRING
                    ),

                    "options": types.Schema(
                        type=types.Type.ARRAY,
                        items=types.Schema(
                            type=types.Type.STRING
                        ),
                    ),

                    "correct_answer": types.Schema(
                        type=types.Type.STRING
                    ),

                    "explanation": types.Schema(
                        type=types.Type.STRING
                    ),
                },

                required=[
                    "question",
                    "options",
                    "correct_answer",
                    "explanation",
                ],
            ),
        )

    # --------------------------------------------------------
    # Generate structured output
    # --------------------------------------------------------

    try:

        response = gen_client.models.generate_content(
            model=GENERATION_MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=schema,
                temperature=0.2,
            ),
        )

        return json.loads(
            response.text
        )

    except Exception as e:

        st.error(
            f"Could not generate study material: {e}"
        )

        return []


# ============================================================
# 13. DISPLAY SOURCES
# ============================================================

def display_sources(sources):

    if not sources:
        return

    with st.expander(
        "🔍 View Retrieved Sources"
    ):

        for index, source in enumerate(
            sources,
            start=1
        ):

            st.markdown(
                f"**Source {index} — Page "
                f"{source['page']}**"
            )

            st.text(
                source["text"]
            )

            if index < len(sources):
                st.divider()


# ============================================================
# 14. MAIN UI
# ============================================================

st.title(
    "📚 AI Study Notes RAG Assistant"
)

st.caption(
    "Upload your lecture notes and ask questions, "
    "generate flashcards, or practice with quizzes."
)


# ============================================================
# 15. SIDEBAR
# ============================================================

with st.sidebar:

    st.header(
        "📄 Knowledge Base"
    )

    uploaded_pdf = st.file_uploader(
        "Upload a Study PDF",
        type=["pdf"],
        help=(
            "Upload a text-based PDF containing "
            "your lecture notes."
        ),
    )

    if uploaded_pdf is not None:

        st.caption(
            f"Selected: {uploaded_pdf.name}"
        )

        if st.button(
            "Process Document",
            type="primary",
            use_container_width=True,
        ):

            process_pdf(
                uploaded_pdf
            )

    # --------------------------------------------------------
    # Current document
    # --------------------------------------------------------

    if st.session_state.document_name:

        st.divider()

        st.subheader(
            "📖 Current Document"
        )

        st.write(
            st.session_state.document_name
        )

    # --------------------------------------------------------
    # Clear chat
    # --------------------------------------------------------

    st.divider()

    if st.button(
        "🗑️ Clear Chat History",
        use_container_width=True,
    ):

        st.session_state.messages = []

        st.rerun()


# ============================================================
# 16. TABS
# ============================================================

tab_chat, tab_flashcards, tab_quiz = st.tabs(
    [
        "💬 Chat",
        "🗂️ Flashcards",
        "📝 Practice Quiz",
    ]
)


# ============================================================
# 17. CHAT TAB
# ============================================================

with tab_chat:

    st.subheader(
        "Ask Questions"
    )

    st.caption(
        "Answers are generated from your uploaded notes."
    )

    # --------------------------------------------------------
    # Display previous messages
    # --------------------------------------------------------

    for message in st.session_state.messages:

        with st.chat_message(
            message["role"]
        ):

            st.markdown(
                message["content"]
            )

            if message.get("sources"):

                display_sources(
                    message["sources"]
                )

    # --------------------------------------------------------
    # New question
    # --------------------------------------------------------

    user_question = st.chat_input(
        "Ask a question about your notes..."
    )

    if user_question:

        # ----------------------------------------------------
        # Display user message
        # ----------------------------------------------------

        st.chat_message(
            "user"
        ).markdown(
            user_question
        )

        st.session_state.messages.append(
            {
                "role": "user",
                "content": user_question,
            }
        )

        # ----------------------------------------------------
        # Generate answer
        # ----------------------------------------------------

        with st.chat_message(
            "assistant"
        ):

            with st.spinner(
                "Searching your notes..."
            ):

                answer, sources = query_rag(
                    user_question
                )

            st.markdown(
                answer
            )

            display_sources(
                sources
            )

        # ----------------------------------------------------
        # Save assistant response
        # ----------------------------------------------------

        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": answer,
                "sources": sources,
            }
        )


# ============================================================
# 18. FLASHCARDS TAB
# ============================================================

with tab_flashcards:

    st.subheader(
        "🗂️ Generate Flashcards"
    )

    st.caption(
        "Create active-recall cards from your study notes."
    )

    flashcard_topic = st.text_input(
        "Enter a topic or chapter:",
        key="flashcard_topic",
        placeholder="e.g. Backpropagation",
    )

    if st.button(
        "Generate Flashcards",
        type="primary",
        key="generate_flashcards",
    ):

        if st.session_state.collection is None:

            st.warning(
                "Please upload and process a PDF first."
            )

        elif not flashcard_topic.strip():

            st.warning(
                "Please enter a topic."
            )

        else:

            with st.spinner(
                "Generating flashcards..."
            ):

                cards = generate_study_material(
                    flashcard_topic,
                    "flashcards",
                )

            if cards:

                st.success(
                    f"Generated {len(cards)} flashcards!"
                )

                for index, card in enumerate(
                    cards,
                    start=1
                ):

                    with st.expander(
                        f"**Card {index}: "
                        f"{card['front']}**"
                    ):

                        st.markdown(
                            "**Answer:**"
                        )

                        st.info(
                            card["back"]
                        )

            else:

                st.error(
                    "Could not generate flashcards. "
                    "Make sure the topic exists in your PDF."
                )


# ============================================================
# 19. QUIZ TAB
# ============================================================

with tab_quiz:

    st.subheader(
        "📝 Practice Quiz"
    )

    st.caption(
        "Test your knowledge using questions "
        "generated from your notes."
    )

    quiz_topic = st.text_input(
        "Enter a topic:",
        key="quiz_topic",
        placeholder="e.g. Neural Networks",
    )

    if st.button(
        "Generate Quiz",
        type="primary",
        key="generate_quiz",
    ):

        if st.session_state.collection is None:

            st.warning(
                "Please upload and process a PDF first."
            )

        elif not quiz_topic.strip():

            st.warning(
                "Please enter a topic."
            )

        else:

            with st.spinner(
                "Generating quiz..."
            ):

                quiz = generate_study_material(
                    quiz_topic,
                    "quizzes",
                )

            if quiz:

                st.session_state.current_quiz = quiz

                st.success(
                    "Quiz generated successfully!"
                )

            else:

                st.error(
                    "Could not generate quiz questions."
                )

    # --------------------------------------------------------
    # Display quiz
    # --------------------------------------------------------

    if st.session_state.current_quiz:

        st.divider()

        st.markdown(
            "### Test Your Knowledge"
        )

        with st.form(
            "quiz_form"
        ):

            user_answers = {}

            for index, question in enumerate(
                st.session_state.current_quiz
            ):

                st.markdown(
                    f"**Q{index + 1}. "
                    f"{question['question']}**"
                )

                user_answers[index] = st.radio(
                    "Select your answer:",
                    question["options"],
                    index=None,
                    key=f"quiz_answer_{index}",
                )

                st.write("")

            submitted = st.form_submit_button(
                "Submit Answers"
            )

            if submitted:

                score = 0

                unanswered = 0

                for index, question in enumerate(
                    st.session_state.current_quiz
                ):

                    selected = user_answers[index]

                    if selected is None:

                        unanswered += 1

                        st.warning(
                            f"Question {index + 1}: "
                            "Not answered."
                        )

                    elif selected == question[
                        "correct_answer"
                    ]:

                        score += 1

                        st.success(
                            f"Question {index + 1}: "
                            "Correct! ✅"
                        )

                        st.caption(
                            question["explanation"]
                        )

                    else:

                        st.error(
                            f"Question {index + 1}: "
                            "Incorrect ❌"
                        )

                        st.markdown(
                            "Correct answer: "
                            f"**{question['correct_answer']}**"
                        )

                        st.caption(
                            question["explanation"]
                        )

                st.divider()

                total = len(
                    st.session_state.current_quiz
                )

                st.metric(
                    "Final Score",
                    f"{score} / {total}",
                )

                if unanswered:

                    st.info(
                        f"{unanswered} question(s) "
                        "were not answered."
                    )