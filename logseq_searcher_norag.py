from pathlib import Path
from sys import argv
import re
import time

import ollama
from langchain_community.document_loaders import UnstructuredMarkdownLoader
from langchain_core.prompts import PromptTemplate

CHAT_MODEL = 'qwen2.5:7b-instruct-q4_K_M'
DEFAULT_QUESTION = 'Who is Erin?'
DEFAULT_JOURNALS_PATH = Path('C:/Users/pbirm/logseq/journals')
OLLAMA_BASE_URL = 'http://127.0.0.1:11434'


def parse_args() -> tuple[str, Path]:
    question = argv[1] if len(argv) > 1 else DEFAULT_QUESTION
    journals_path = Path(argv[2]) if len(argv) > 2 else DEFAULT_JOURNALS_PATH
    return question, journals_path


def clean_journal_date(path: Path) -> str:
    return re.sub(r' \(\d+\)$', '', path.stem)


def load_journal_text(journals_path: Path) -> str:
    journal_entries = []

    for path in sorted(journals_path.iterdir()):
        if not path.is_file():
            continue

        loader = UnstructuredMarkdownLoader(str(path), mode='single', strategy='fast')
        loaded_document = loader.load()[0]
        journal_date = clean_journal_date(path)
        cleaned_text = loaded_document.page_content.replace('[[', '').replace(']]', '')
        journal_entries.append(f'{journal_date}\n\n{cleaned_text}')

    return '\n\n'.join(journal_entries)


def build_prompt() -> PromptTemplate:
    return PromptTemplate(
        template='''You are an assistant for searching a journal for information.
Use the following text to answer the question.
Double-check your answer against the journal text to ensure accuracy.
If the answer is not found in the journal text, say you don't know.
Question: {question}
Text: {journal_text}
Answer:''',
        input_variables=['question', 'journal_text'],
    )


def main() -> None:
    start_time = time.perf_counter()
    question, journals_path = parse_args()

    if not journals_path.exists():
        raise FileNotFoundError(f'Journal directory not found: {journals_path}')

    journal_text = load_journal_text(journals_path)
    prompt = build_prompt()
    client = ollama.Client(host=OLLAMA_BASE_URL)
    answer = client.generate(
        model=CHAT_MODEL,
        prompt=prompt.format(question=question, journal_text=journal_text),
    )
    end_time = time.perf_counter()

    print('Question:', question)
    print('Answer:', answer.response)
    print('Prompt Tokens:', answer.prompt_eval_count)
    print('Response Tokens:', answer.eval_count)
    print('Time:', end_time - start_time)


if __name__ == '__main__':
    main()