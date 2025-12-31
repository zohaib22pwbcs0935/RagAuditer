import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from logger_config import custom_logger

logger = custom_logger

class VectorDatabase:
    def __init__(self, data_path="./data", db_path="./chroma_db"):
        self.data_path = data_path
        logger.info(f"Initializing VectorDatabase with data_path: {data_path}")
        logger.info("Loading HuggingFace embeddings model: sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
        self.embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
        logger.info("Embeddings model loaded successfully")
        self.vectorstore = self._build_database()

    def _build_database(self):
        # PDF ka sahi path dhonndna
        pdf_file = "good-medical-practice-2024---english_pdf-102607294.pdf"
        full_path = os.path.join(self.data_path, pdf_file)
        
        logger.info(f"Looking for PDF file at: {full_path}")
        if not os.path.exists(full_path):
            logger.error(f"PDF NOT FOUND AT: {full_path}")
            return None

        logger.info("Loading PDF file...")
        loader = PyPDFLoader(full_path)
        pages = loader.load()
        logger.info(f"PDF loaded successfully - {len(pages)} pages found")
        
        logger.info("Splitting documents into chunks (chunk_size=1000, overlap=100)")
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
        docs = text_splitter.split_documents(pages)
        logger.info(f"Documents split into {len(docs)} chunks")
        
        logger.info("Creating FAISS vector store...")
        vectorstore = FAISS.from_documents(docs, self.embeddings)
        logger.info("FAISS vector store created successfully")
        return vectorstore

    def similarity_search(self, query, k=5):
        if not self.vectorstore:
            logger.warning("Vector store is None - cannot perform similarity search")
            return []
        logger.debug(f"Performing similarity search with k={k}")
        results = self.vectorstore.similarity_search(query, k=k)
        logger.debug(f"Similarity search returned {len(results)} results")
        return results