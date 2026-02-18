from langchain_community.document_loaders import UnstructuredMarkdownLoader
from langchain_core.prompts import PromptTemplate
import ollama
from pathlib import Path
import re
from sys import argv
import time

start_time = time.perf_counter()

default_question = 'What does my Aug 28 2025 entry say?'
question = argv[1] if len(argv) > 1 else default_question

journals_path = 'C:\\Users\\pbirm\\logseq\\journals'

directory_path = Path(journals_path)
filenames = [p.resolve()._raw_path for p in directory_path.iterdir() if p.is_file()]

journal_text = ''

for filename in filenames:
    loader = UnstructuredMarkdownLoader(
        filename,
        mode='single',
        strategy='fast'
    )
    date = re.sub(r' \(\d\)', '', filename).split('.')[0].split('\\')[-1]
    journal_text += ' ' + date + ' '
    journal_text += loader.load()[0].page_content.replace('[[', '').replace(']]', '')
        

prompt = PromptTemplate(
    template='''You are an assistant for searching a journal for information.
    Use the following text to answer the question.
    Question: {question}
    text: {journal_text}
    Answer:''',
    input_variables=['question', 'journal_text']
)

answer = ollama.generate(
    model='llama3.1',
    prompt=prompt.format(question=question, journal_text=journal_text)
)
end_time = time.perf_counter()
print('Question:', question)
print('Answer:', answer.response)
print('Prompt Tokens:', answer.prompt_eval_count)
print('Response Tokens:', answer.eval_count)
print('Time:', end_time - start_time)