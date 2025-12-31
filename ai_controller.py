import os
import re
from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace
from langchain_core.prompts import ChatPromptTemplate
from dotenv import load_dotenv
from logger_config import custom_logger

load_dotenv()
logger = custom_logger

class ChatEngine:
    def __init__(self, vectorstore):
        self.db = vectorstore
        logger.info("Initializing ChatEngine with HuggingFace LLM")
        api_token = os.getenv("HUGGINGFACEHUB_API_TOKEN")
        if not api_token:
            logger.warning("HUGGINGFACEHUB_API_TOKEN not found in environment variables")
        llm = HuggingFaceEndpoint(repo_id="meta-llama/Meta-Llama-3-8B-Instruct", huggingfacehub_api_token=api_token)
        self.chat_model = ChatHuggingFace(llm=llm)
        logger.info("ChatEngine initialized successfully")

    def _extract_structured_response(self, llm_output, context_chunks, pages):
        """Parse LLM response into structured format"""
        logger.debug(f"Extracting structured response from LLM output (length: {len(llm_output)})")
        
        # Check for various refusal patterns
        refusal_patterns = [
            "AUDIT_FAILED",
            "NOT FOUND",
            "NOT EXPLICITLY STATED",
            "NOT STATED",
            "NOT PROVIDED",
            "NOT AVAILABLE",
            "CANNOT FIND",
            "DOES NOT CONTAIN",
            "NO INFORMATION",
            "NOT MENTIONED"
        ]
        
        llm_upper = llm_output.upper()
        is_refusal = any(pattern in llm_upper for pattern in refusal_patterns)
        
        # Also check if answer explicitly says it's not in the PDF
        if is_refusal or ("NOT" in llm_upper and "PDF" in llm_upper and ("CONTEXT" in llm_upper or "DOCUMENT" in llm_upper)):
            logger.warning("Refusal detected in LLM response - answer not found in PDF")
            return {
                "answer": "AUDIT_FAILED",
                "reason": "The provided PDF does not contain information relevant to this question.",
                "page_source": "N/A",
                "pdf_evidence": "N/A",
                "confidence_level": "N/A",
                "all_page_sources": [],
                "multi_source_evidence": [],
                "source_count": 0
            }
        
        # Extract structured fields using regex
        # Use non-greedy match but allow multiline for longer answers
        answer_match = re.search(r'ANSWER:\s*(.+?)(?=\n(?:PAGE SOURCE|PDF EVIDENCE|CONFIDENCE LEVEL|$))', llm_output, re.DOTALL | re.IGNORECASE)
        page_match = re.search(r'PAGE SOURCE:\s*Page\s*(\d+)', llm_output, re.IGNORECASE)
        # Allow longer evidence quotes
        evidence_match = re.search(r'PDF EVIDENCE:\s*"(.+?)"', llm_output, re.DOTALL | re.IGNORECASE)
        confidence_match = re.search(r'CONFIDENCE LEVEL:\s*(High|Medium|Low)', llm_output, re.IGNORECASE)
        
        # Extract answer - if no match, use full output (might be just answer without structure)
        answer = answer_match.group(1).strip() if answer_match else llm_output.strip()
        
        # Check if the extracted answer is actually a refusal (even if not in AUDIT_FAILED format)
        answer_upper = answer.upper()
        refusal_keywords = ["NOT EXPLICITLY STATED", "NOT STATED", "NOT FOUND", "NOT PROVIDED", 
                           "NOT AVAILABLE", "CANNOT FIND", "DOES NOT CONTAIN", "NO INFORMATION",
                           "NOT MENTIONED", "NOT IN THE", "NOT IN THIS"]
        
        is_answer_refusal = any(keyword in answer_upper for keyword in refusal_keywords)
        
        if is_answer_refusal:
            logger.warning("Answer contains refusal keywords - treating as AUDIT_FAILED")
            return {
                "answer": "AUDIT_FAILED",
                "reason": answer if len(answer) < 200 else "The provided PDF does not contain information relevant to this question.",
                "page_source": "N/A",
                "pdf_evidence": "N/A",
                "confidence_level": "N/A",
                "all_page_sources": [],
                "multi_source_evidence": [],
                "source_count": 0
            }
        
        # Ensure answer is not too short - if less than 50 chars and not AUDIT_FAILED, might be truncated
        if len(answer) < 50 and "AUDIT_FAILED" not in answer_upper:
            logger.warning(f"Answer seems short ({len(answer)} chars), might be truncated")
        
        # CRITICAL: Always use page number from PDF metadata, NOT from LLM response
        # LLM might extract rule numbers (like "46") instead of actual page numbers
        # Use the first page from metadata (most relevant chunk)
        page_source = pages[0] if pages else "N/A"
        logger.info(f"Using page number from metadata: {page_source} (ignoring LLM extracted page number if different)")
        pdf_evidence = evidence_match.group(1).strip() if evidence_match else (context_chunks[0][:300] if context_chunks else "N/A")
        confidence = confidence_match.group(1) if confidence_match else "Medium"
        
        logger.debug(f"Extracted - Page: {page_source}, Confidence: {confidence}")
        
        return {
            "answer": answer,
            "page_source": page_source,
            "pdf_evidence": pdf_evidence,
            "confidence_level": confidence
        }

    def ask(self, user_id, question):
        logger.info(f"Processing question for user: {user_id}")
        # Retrieve more chunks for better context (k=5 for longer answers)
        logger.debug(f"Searching vector database with query: {question[:50]}...")
        docs = self.db.similarity_search(question, k=5)
        if not docs:
            logger.warning("No documents found in vector database for the query")
            return {
                "answer": "AUDIT_FAILED",
                "reason": "The provided PDF does not contain information relevant to this question.",
                "page_source": "N/A",
                "pdf_evidence": "N/A",
                "confidence_level": "N/A",
                "all_page_sources": [],
                "multi_source_evidence": [],
                "source_count": 0
            }
        logger.info(f"Retrieved {len(docs)} document chunks from vector database")

        # Build context from all retrieved chunks
        context_parts = []
        pages = []
        for doc in docs:
            # Get page number from PDF metadata
            # PyPDFLoader uses 0-based indexing: page 0 = first page, page 16 = page 17
            # Convert to 1-based for display: add 1 to 0-based index
            page_num = doc.metadata.get('page', 0)
            # Convert 0-based to 1-based (page 0 -> page 1, page 16 -> page 17)
            actual_page = page_num + 1
            pages.append(str(actual_page))
            # Format context with clear page number indicator
            context_parts.append(f"[Page {actual_page}]: {doc.page_content}")
            logger.debug(f"Document chunk from page {actual_page} (metadata page {page_num})")
        
        full_context = "\n\n".join(context_parts)
        primary_page = pages[0] if pages else "N/A"
        context_chunks = [doc.page_content for doc in docs]

        # Strict RAG Auditor Prompt
        strict_prompt = """You are an Advanced Retrieval-Augmented Generation (RAG) Auditor.

CRITICAL RULES (MUST FOLLOW):
1. You are ONLY allowed to answer using the provided PDF context.
2. If the answer is NOT explicitly found in the retrieved PDF text, you MUST refuse.
3. NEVER use general knowledge, assumptions, or training data.
4. NEVER hallucinate or guess.
5. The user is NOT allowed to get an answer without PDF evidence.
6. If the user asks about a specific person, place, or entity (e.g., "Imran Khan", "Pakistan") and it is NOT mentioned in the context, you MUST refuse, even if other words match.

YOUR TASK:
1. Search ONLY within the retrieved PDF context.
2. Identify the most relevant passage(s) that DIRECTLY answer the question.
3. If the answer is NOT explicitly stated in the retrieved context, you MUST respond with AUDIT_FAILED.
4. If the answer IS found, provide a COMPREHENSIVE and DETAILED answer based on the PDF context.
5. Include all relevant information from the context to give a complete response.
6. Identify the EXACT page number(s) from the [Page X] format shown in the context (NOT rule numbers, section numbers, or paragraph numbers - ONLY the actual PDF page number).
7. Provide a strict, structured response.

IMPORTANT: If you cannot find a DIRECT answer to the question in the provided context, you MUST use AUDIT_FAILED format. Do NOT say "not explicitly stated" or similar - use the exact AUDIT_FAILED format below.

IMPORTANT: The page number must be taken from the [Page X] format in the context. Do NOT use rule numbers, section numbers, or any other numbers from the text content. ONLY use the page number shown in [Page X] format.

OUTPUT FORMAT (STRICT):

ANSWER:
<comprehensive and detailed answer derived ONLY from the PDF. Include all relevant information, context, and details from the provided PDF text. Make the answer informative and complete, not just a brief statement.>

PAGE SOURCE:
Page <number>
(Use ONLY the page number from [Page X] format in the context, NOT rule numbers or section numbers from the text)

PDF EVIDENCE:
"<exact quoted sentence or paragraph from the PDF>"

CONFIDENCE LEVEL:
High / Medium / Low
(High = exact sentence match, Medium = clear paraphrase, Low = partial reference)

REFUSAL RULE:
If the answer is NOT found in the PDF, respond EXACTLY with:

ANSWER:
AUDIT_FAILED

PAGE SOURCE:
N/A

PDF EVIDENCE:
N/A

CONFIDENCE LEVEL:
N/A

Now provide your structured audit response:"""

        prompt = ChatPromptTemplate.from_messages([
            ("system", strict_prompt),
            ("human", "PDF CONTEXT:\n{context}\n\nUSER QUESTION:\n{question}")
        ])

        chain = (prompt | self.chat_model)
        logger.info("Invoking LLM with context and question")
        try:
            response = chain.invoke({"context": full_context, "question": question})
            logger.info(f"LLM response received (length: {len(response.content)})")
        except Exception as e:
            logger.error(f"Error invoking LLM: {str(e)}", exc_info=True)
            raise
        
        # Parse structured response
        structured = self._extract_structured_response(response.content, context_chunks, pages)
        
        # MULTI-SOURCE CITATION FEATURE: Add all relevant pages and evidence
        if structured["answer"] != "AUDIT_FAILED":
            # Get unique pages from all retrieved chunks
            unique_pages = sorted(list(set(pages)), key=lambda x: int(x) if x.isdigit() else 0)
            
            # Create multi-source evidence: evidence from each page
            multi_source_evidence = []
            page_to_chunk = {}
            for i, doc in enumerate(docs):
                page_num = doc.metadata.get('page', 0) + 1
                page_str = str(page_num)
                if page_str not in page_to_chunk:
                    page_to_chunk[page_str] = []
                page_to_chunk[page_str].append({
                    "text": doc.page_content[:400],  # First 400 chars from each chunk
                    "full_text": doc.page_content
                })
            
            # Build evidence list for each page
            for page in unique_pages:
                if page in page_to_chunk:
                    chunks = page_to_chunk[page]
                    combined_text = " ... ".join([chunk["text"] for chunk in chunks])
                    multi_source_evidence.append({
                        "page": page,
                        "evidence": combined_text,
                        "chunk_count": len(chunks)
                    })
            
            # Add multi-source information to response
            structured["all_page_sources"] = unique_pages
            structured["multi_source_evidence"] = multi_source_evidence
            structured["source_count"] = len(unique_pages)
            
            logger.info(f"Multi-source citation: Found information on {len(unique_pages)} pages: {', '.join(unique_pages)}")
        
        # If parsing failed, check if answer can be found in context
        if structured["answer"] == "AUDIT_FAILED" or not structured["answer"]:
            # Double-check: search for question keywords in context
            question_lower = question.lower()
            context_lower = full_context.lower()
            if any(word in context_lower for word in question_lower.split() if len(word) > 3):
                # Some relevance found, but LLM refused - respect the refusal
                pass
        
        return structured