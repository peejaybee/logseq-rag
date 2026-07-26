from langchain_community.document_loaders import UnstructuredMarkdownLoader
from langchain_text_splitters  import RecursiveCharacterTextSplitter, Language
from langchain_community.vectorstores import SKLearnVectorStore
from langchain_ollama import OllamaEmbeddings
from langchain_ollama import ChatOllama
from langchain_core.prompts import PromptTemplate
from pathlib import Path
import re
from sys import argv
import time


start_time = time.perf_counter()
CHUNK_SIZE = 1000
OVERLAP_SIZE = CHUNK_SIZE * 0.1

default_question = 'What does my Aug 28 2025 entry say?'
question = argv[1] if len(argv) > 1 else default_question

journals_path = 'C:\\Users\\pbirm\\logseq\\journals'

directory_path = Path(journals_path)
filenames = [p.resolve()._raw_path for p in directory_path.iterdir() if p.is_file()]

journal_docs = []

for filename in filenames:
    loader = UnstructuredMarkdownLoader(
        filename,
        mode='single',
        strategy='fast'
    )
    date = re.sub(r' \(\d\)', '', filename).split('.')[0].split('\\')[-1]
    doc = loader.load()[0]
    doc.page_content = date + " " + doc.page_content
    journal_docs.append(doc)
        

text_splitter = RecursiveCharacterTextSplitter.from_language(
    Language.MARKDOWN,
    chunk_size=CHUNK_SIZE,
    chunk_overlap=OVERLAP_SIZE
)

journal_splits = text_splitter.split_documents(journal_docs)

vectorstore = SKLearnVectorStore.from_documents(
    documents=journal_splits,
    embedding=OllamaEmbeddings(model='llama3.1')
)
retriever = vectorstore.as_retriever(k=10)

prompt = PromptTemplate(
    template='''You are an assistant for searching a journal for information.
    Use the following documents to answer the question
    Question: {question}
    Documents: {journal_docs}
    Answer:''',
    input_variables=['question', 'journal_docs']
)
llm = ChatOllama(
    model="qwen2.5:7b-instruct-q4_K_M"
)

rag_chain = prompt | llm
class RAGApplication:
    def __init__(self, retriever, rag_chain):
        self.retriever = retriever
        self.rag_chain = rag_chain
    def run(self, question):
        # Retrieve relevant documents
        documents = self.retriever.invoke(question)
        # Extract content from retrieved documents
        doc_texts = "\\n".join([doc.page_content for doc in documents])
        # Get the answer from the language model
        answer = self.rag_chain.invoke({'question': question, 'journal_docs': doc_texts})
        return answer

rag_application = RAGApplication(retriever, rag_chain)
answer = rag_application.run(question=question)
end_time = time.perf_counter()
print('Question:', question)
print('Answer:', answer.text)
print('Prompt Tokens:', answer.response_metadata['prompt_eval_count'])
print('Response Tokens:', answer.response_metadata['eval_count'])
print('Time:', end_time - start_time)
