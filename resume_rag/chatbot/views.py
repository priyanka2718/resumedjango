import os
import shutil
from django.shortcuts import render
from django.conf import settings
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain.chains import RetrievalQA
from langchain_groq import ChatGroq
from langchain.prompts import PromptTemplate

load_dotenv()
groq_api_key = os.getenv("GROQ_API_KEY")

MEDIA_FOLDER = settings.MEDIA_ROOT
FAISS_PATH = os.path.join(settings.BASE_DIR, "faiss_index")

os.makedirs(MEDIA_FOLDER, exist_ok=True)


def rebuild_faiss():
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    documents = []

    for file in os.listdir(MEDIA_FOLDER):
        file_path = os.path.join(MEDIA_FOLDER, file)

        if os.path.isfile(file_path):
            loader = PyPDFLoader(file_path)
            docs = loader.load()

            for doc in docs:
                doc.metadata["source"] = file

            documents.extend(docs)

    if documents:
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )

        chunks = splitter.split_documents(documents)

        vectorstore = FAISS.from_documents(chunks, embeddings)
        vectorstore.save_local(FAISS_PATH)
    else:
        if os.path.exists(FAISS_PATH):
            shutil.rmtree(FAISS_PATH)


def index(request):
    answer = None
    error = None

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    # =========================
    # DELETE ALL
    # =========================
    if request.method == "POST" and request.POST.get("delete_all"):

        for file in os.listdir(MEDIA_FOLDER):
            file_path = os.path.join(MEDIA_FOLDER, file)
            if os.path.isfile(file_path):
                os.remove(file_path)

        if os.path.exists(FAISS_PATH):
            shutil.rmtree(FAISS_PATH)

        return render(request, "chatbot/index.html", {
            "answer": None,
            "error": "All resumes deleted successfully.",
            "files": []
        })

    # =========================
    # DELETE SINGLE
    # =========================
    if request.method == "POST" and request.POST.get("delete_file"):

        filename = request.POST.get("delete_file")
        file_path = os.path.join(MEDIA_FOLDER, filename)

        if os.path.exists(file_path):
            os.remove(file_path)

        rebuild_faiss()

    # =========================
    # UPLOAD
    # =========================
    if request.method == "POST" and request.FILES.getlist("resumes"):

        for file in request.FILES.getlist("resumes"):
            file_path = os.path.join(MEDIA_FOLDER, file.name)

            with open(file_path, "wb+") as destination:
                for chunk in file.chunks():
                    destination.write(chunk)

        rebuild_faiss()

    # =========================
    # ASK QUESTION (Relevant Answer Only)
    # =========================
    if request.method == "POST" and request.POST.get("query"):

        query = request.POST.get("query")

        if not os.path.exists(FAISS_PATH):
            error = "Please upload resumes first."
        else:
            vectorstore = FAISS.load_local(
                FAISS_PATH,
                embeddings,
                allow_dangerous_deserialization=True
            )

            retriever = vectorstore.as_retriever(
                search_type="similarity",
                search_kwargs={"k": 3}
            )

            # 🔥 Clean Relevant Prompt
            prompt_template = """
You are a resume assistant.

Answer the question using ONLY the provided resume context.

Rules:
- Give only relevant information.
- Do NOT summarize entire resume.
- Do NOT add extra explanation.
- If information is not found, say: "Information not found in resume."
- Keep answer clear and concise.

Context:
{context}

Question:
{question}

Answer:
"""

            PROMPT = PromptTemplate(
                template=prompt_template,
                input_variables=["context", "question"]
            )

            llm = ChatGroq(
                groq_api_key=groq_api_key,
                model_name="llama-3.1-8b-instant",
                temperature=0
            )

            qa_chain = RetrievalQA.from_chain_type(
                llm=llm,
                chain_type="stuff",
                retriever=retriever,
                chain_type_kwargs={"prompt": PROMPT}
            )

            response = qa_chain({"query": query})
            answer = response["result"]

    uploaded_files = os.listdir(MEDIA_FOLDER)

    return render(request, "chatbot/index.html", {
        "answer": answer,
        "error": error,
        "files": uploaded_files
    })