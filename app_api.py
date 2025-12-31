import uvicorn
import webbrowser
from threading import Timer
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel
from database_engine import VectorDatabase
from ai_controller import ChatEngine
from logger_config import custom_logger
import os

logger = custom_logger
app = FastAPI()

# CORS settings taake browser block na kare
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Database aur Engine ko load karein
logger.info("Initializing Vector Database...")
db = VectorDatabase(data_path="./data")
logger.info("Vector Database initialized successfully")
logger.info("Initializing Chat Engine...")
engine = ChatEngine(db)
logger.info("Chat Engine initialized successfully")

class Query(BaseModel):
    user_id: str
    question: str

@app.get("/")
async def root():
    """Serve the HTML interface"""
    logger.info("Serving HTML interface")
    return FileResponse("index.html")

@app.post("/chat")
async def chat(query: Query):
    logger.info(f"Received chat request from user_id: {query.user_id}")
    logger.info(f"Question: {query.question[:100]}...")  # Log first 100 chars
    try:
        response = engine.ask(query.user_id, query.question)
        logger.info(f"Response generated - Answer: {response.get('answer', 'N/A')[:50]}..., Page: {response.get('page_source', 'N/A')}, Confidence: {response.get('confidence_level', 'N/A')}")
        return response
    except Exception as e:
        logger.error(f"Error processing chat request: {str(e)}", exc_info=True)
        raise

# --- CHROME OPEN KARNE KI LOGIC ---
def open_browser():
    # Aapka index.html ka pura rasta (path)
    html_file_path = os.path.abspath("index.html")
    # Chrome mein file kholna (only if not in Docker)
    if not os.getenv("DOCKER_ENV"):
        webbrowser.open(f"file:///{html_file_path}")

if __name__ == "__main__":
    # Check if running in Docker
    is_docker = os.getenv("DOCKER_ENV") or os.path.exists("/.dockerenv")
    
    logger.info("=" * 50)
    logger.info("Starting RAG Auditor Application")
    logger.info(f"Environment: {'Docker' if is_docker else 'Local'}")
    logger.info("=" * 50)
    
    # Server start hone ke 2 second baad browser khole ga (only if not Docker)
    if not is_docker:
        logger.info("Browser will open automatically in 2 seconds")
        Timer(2, open_browser).start()
    
    # Use 0.0.0.0 for Docker, 127.0.0.1 for local
    host = "0.0.0.0" if is_docker else "127.0.0.1"
    logger.info(f"Starting server on {host}:8000")
    uvicorn.run(app, host=host, port=8000, log_config=None)  # Use our custom logger