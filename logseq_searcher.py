import os
from pathlib import Path
from sys import argv
import re
import socket
import time

import requests
from langchain_community.vectorstores import SKLearnVectorStore
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.prompts import PromptTemplate
from langchain_ollama import ChatOllama
from langchain_text_splitters import Language, RecursiveCharacterTextSplitter

CHUNK_SIZE = 1000
OVERLAP_SIZE = 100
DOCUMENTS_TO_RETRIEVE = 15
EMBEDDING_MODEL = 'nomic-embed-text'
CHAT_MODEL = 'gemma4:12b'
DEFAULT_QUESTION = 'Who is Erin?'
DEFAULT_JOURNALS_PATH = Path('C:/Users/pbirm/logseq/journals')


def get_ollama_base_url() -> str:
    env_url = os.environ.get('OLLAMA_BASE_URL') or os.environ.get('OLLAMA_HOST')
    if env_url:
        if not env_url.startswith(('http://', 'https://')):
            env_url = f'http://{env_url}'
        return env_url.rstrip('/')
    return 'http://127.0.0.1:11434'


OLLAMA_BASE_URL = get_ollama_base_url()


def check_ollama_connection(base_url: str) -> None:
    parsed_url = base_url.rstrip('/')
    host = parsed_url.split('://', 1)[1].split('/', 1)[0]
    port = 11434
    if ':' in host:
        host, port_str = host.rsplit(':', 1)
        port = int(port_str)

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(2)
        result = sock.connect_ex((host, port))
    if result != 0:
        raise ConnectionError(
            f'Ollama is not reachable at {base_url}. '
            'Start Ollama and confirm it is listening on that endpoint before running this script.'
        )


def parse_args() -> tuple[str, Path]:
    question = argv[1] if len(argv) > 1 else DEFAULT_QUESTION
    journals_path = Path(argv[2]) if len(argv) > 2 else DEFAULT_JOURNALS_PATH
    return question, journals_path


def clean_journal_date(path: Path) -> str:
    stem = re.sub(r' \(\d+\)$', '', path.stem)
    return stem.replace('_', '-')


MONTHS = {
    'jan': 1, 'feb': 2, 'mar': 3, 'apr': 4, 'may': 5, 'jun': 6,
    'jul': 7, 'aug': 8, 'sep': 9, 'oct': 10, 'nov': 11, 'dec': 12,
    'january': 1, 'february': 2, 'march': 3, 'april': 4, 'june': 6,
    'july': 7, 'august': 8, 'september': 9, 'october': 10, 'november': 11, 'december': 12
}


def extract_date_from_query(query: str) -> str | None:
    iso_match = re.search(r'(\d{4})[-_](\d{1,2})[-_](\d{1,2})', query)
    if iso_match:
        year, month, day = iso_match.groups()
        return f"{int(year):04d}-{int(month):02d}-{int(day):02d}"
        
    query_lower = query.lower()
    for month_name, month_num in MONTHS.items():
        pattern = rf'\b{month_name}\b\s+(\d{{1,2}})(?:st|nd|rd|th)?(?:,?\s+(\d{{4}}))?'
        match = re.search(pattern, query_lower)
        if match:
            day = int(match.group(1))
            year = int(match.group(2)) if match.group(2) else None
            if not year:
                year_match = re.search(r'\b(20\d{2})\b', query)
                year = int(year_match.group(1)) if year_match else datetime.now().year
            return f"{year:04d}-{month_num:02d}-{day:02d}"
            
        pattern_rev = rf'\b(\d{{1,2}})(?:st|nd|rd|th)?\s+\b{month_name}\b(?:,?\s+(\d{{4}}))?'
        match_rev = re.search(pattern_rev, query_lower)
        if match_rev:
            day = int(match_rev.group(1))
            year = int(match_rev.group(2)) if match_rev.group(2) else None
            if not year:
                year_match = re.search(r'\b(20\d{2})\b', query)
                year = int(year_match.group(1)) if year_match else datetime.now().year
            return f"{year:04d}-{month_num:02d}-{day:02d}"
            
    return None


def is_empty_content(content: str) -> bool:
    # Remove markdown bullets, headers, whitespace, and brackets
    cleaned = re.sub(r'[\s\-\*#\>\t\n\r\[\]]', '', content)
    return len(cleaned) == 0


def load_journal_documents(journals_path: Path) -> list[Document]:
    journal_documents: list[Document] = []

    def get_date_key(p: Path) -> str:
        return clean_journal_date(p)

    sorted_paths = sorted(
        [p for p in journals_path.iterdir() if p.is_file() and p.suffix == '.md'],
        key=get_date_key
    )

    for path in sorted_paths:
        try:
            content = path.read_text(encoding='utf-8')
        except Exception as e:
            print(f"Warning: Could not read {path.name}: {e}")
            continue

        if is_empty_content(content):
            continue

        journal_date = clean_journal_date(path)
        cleaned_content = content.replace('[[', '').replace(']]', '')
        
        doc = Document(
            page_content=cleaned_content,
            metadata={'source': str(path), 'date': journal_date}
        )
        journal_documents.append(doc)

    return journal_documents


class DirectOllamaEmbeddings(Embeddings):
    def __init__(self, model: str, base_url: str, batch_size: int = 50):
        self.model = model
        self.base_url = base_url.rstrip('/')
        self.batch_size = batch_size

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        all_embeddings = []
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i:i + self.batch_size]
            response = requests.post(
                f'{self.base_url}/api/embed',
                json={'model': self.model, 'input': batch},
            )
            if not response.ok:
                raise RuntimeError(
                    f'Ollama embed failed ({response.status_code}) at batch {i//self.batch_size}: '
                    f'{response.text[:500]}'
                )
            all_embeddings.extend(response.json()['embeddings'])
        return all_embeddings

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


PERSIST_DB_PATH = Path('e:/Development/logseq-rag/vectorstore.json')


from datetime import datetime

def get_or_build_vectorstore(journals_path: Path, documents_lazy_load_fn) -> SKLearnVectorStore:
    rebuild_needed = True
    if PERSIST_DB_PATH.exists():
        rebuild_needed = False
        db_mtime = PERSIST_DB_PATH.stat().st_mtime
        for path in journals_path.iterdir():
            if path.is_file() and path.suffix == '.md':
                if path.stat().st_mtime > db_mtime:
                    rebuild_needed = True
                    print(f"Cache invalidated: {path.name} was modified.")
                    break

    embeddings_model = DirectOllamaEmbeddings(model=EMBEDDING_MODEL, base_url=OLLAMA_BASE_URL)

    if not rebuild_needed:
        print("Loading vector store from cache...")
        return SKLearnVectorStore(
            embedding=embeddings_model,
            persist_path=str(PERSIST_DB_PATH),
            serializer='json'
        )

    print("Building vector store...")
    documents = documents_lazy_load_fn()
    text_splitter = RecursiveCharacterTextSplitter.from_language(
        Language.MARKDOWN,
        chunk_size=CHUNK_SIZE,
        chunk_overlap=OVERLAP_SIZE,
    )
    split_documents = text_splitter.split_documents(documents)
    
    # Post-process splits to prepend date context (preventing empty date-only chunks)
    for doc in split_documents:
        date_str = doc.metadata.get('date', 'Unknown Date')
        # Add human-readable date format if possible
        try:
            dt = datetime.strptime(date_str, "%Y-%m-%d")
            human_date = dt.strftime("%B %d, %Y")
            date_prefix = f"{date_str} ({human_date})"
        except Exception:
            date_prefix = date_str
        doc.page_content = f"{date_prefix}\n\n{doc.page_content}"
        
    print(f'Split documents into {len(split_documents)} chunks')
    
    vectorstore = SKLearnVectorStore.from_documents(
        documents=split_documents,
        embedding=embeddings_model,
        persist_path=str(PERSIST_DB_PATH),
        serializer='json'
    )
    vectorstore.persist()
    print(f"Persisted vector database to {PERSIST_DB_PATH}")
    return vectorstore


def build_prompt_chain():
    prompt = PromptTemplate(
        template='''You are an assistant for searching a journal for information.
Use the following documents to answer the question.
Double-check your answer against the documents to ensure accuracy, especially on entry dates.
If the answer is not found in the documents, say you don't know.
Question: {question}
Documents: {journal_docs}
Answer:''',
        input_variables=['question', 'journal_docs'],
    )
    llm = ChatOllama(model=CHAT_MODEL,
                     base_url=OLLAMA_BASE_URL,
                     num_predict=4096)
    return prompt | llm


class RAGApplication:
    def __init__(self, retriever, rag_chain, vectorstore):
        self.retriever = retriever
        self.rag_chain = rag_chain
        self.vectorstore = vectorstore

    def run(self, question: str):
        target_date = extract_date_from_query(question)
        if target_date:
            print(f"Detected target date in query: {target_date}")
            documents = []
            for text, meta in zip(self.vectorstore._texts, self.vectorstore._metadatas):
                if meta.get('date') == target_date:
                    documents.append(Document(page_content=text, metadata=meta))
            if documents:
                print(f"Found {len(documents)} matching chunks for date {target_date}")
            else:
                print(f"No chunks found for date {target_date} in metadata. Falling back to vector search.")
                documents = self.retriever.invoke(question)
        else:
            documents = self.retriever.invoke(question)
            
        doc_texts = '\n\n'.join(doc.page_content for doc in documents)
        return self.rag_chain.invoke({'question': question, 'journal_docs': doc_texts})


def main() -> None:
    start_time = time.perf_counter()
    question, journals_path = parse_args()

    if not journals_path.exists():
        raise FileNotFoundError(f'Journal directory not found: {journals_path}')

    print('Using Ollama endpoint:', OLLAMA_BASE_URL)
    print('OLLAMA_HOST env var:', os.environ.get('OLLAMA_HOST'))
    print('OLLAMA_BASE_URL env var:', os.environ.get('OLLAMA_BASE_URL'))
    check_ollama_connection(OLLAMA_BASE_URL)

    load_fn = lambda: load_journal_documents(journals_path)
    vectorstore = get_or_build_vectorstore(journals_path, load_fn)
    retriever = vectorstore.as_retriever(search_kwargs={'k': DOCUMENTS_TO_RETRIEVE})
    rag_chain = build_prompt_chain()
    rag_application = RAGApplication(retriever, rag_chain, vectorstore)

    answer = rag_application.run(question=question)
    end_time = time.perf_counter()

    print('Question:', question)
    print('Answer:', answer.content)
    print('Prompt Tokens:', answer.response_metadata['prompt_eval_count'])
    print('Response Tokens:', answer.response_metadata['eval_count'])
    print('Time:', end_time - start_time)


if __name__ == '__main__':
    main()
