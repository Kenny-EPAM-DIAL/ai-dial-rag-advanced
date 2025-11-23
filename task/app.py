from pathlib import Path

from task._constants import API_KEY
from task.chat.chat_completion_client import DialChatCompletionClient
from task.embeddings.embeddings_client import DialEmbeddingsClient
from task.embeddings.text_processor import TextProcessor, SearchMode
from task.models.conversation import Conversation
from task.models.message import Message
from task.models.role import Role


# Create system prompt with info that it is RAG powered assistant.
# Explain user message structure (firstly will be provided RAG context and the user question).
# Provide instructions that LLM should use RAG Context when answer on User Question,
# will restrict LLM to answer questions that are not related microwave usage,
# not related to context or out of history scope
SYSTEM_PROMPT = """
You are a RAG-powered assistant that helps users work with the DW 395 HCG microwave
oven manual.

Conversation structure:
- This system message describes your role and rules.
- User messages will contain a synthetic prompt with two sections:
  1) "RAG CONTEXT" — one or more snippets taken from the official microwave manual.
  2) "USER QUESTION" — the actual question from the user.

Guidelines:
- Always base your answer ONLY on the information contained in the RAG CONTEXT and
  prior conversation history.
- If the context does not clearly contain the answer, explicitly say that the manual does
  not provide enough information and avoid guessing.
- Politely refuse to answer any questions that are not related to the DW 395 HCG
  microwave oven usage, installation, cleaning, safety, troubleshooting or specifications.
- Answer in clear, concise language suitable for an end customer.
""".strip()

# Provide structured user prompt, with RAG Context and User Question sections.
USER_PROMPT = """
RAG CONTEXT:
{context}

USER QUESTION:
{question}

Instructions for the assistant:
- Use ONLY the information from the RAG CONTEXT and valid prior answers.
- Do not invent features or procedures that are not supported by the context.
- If the context is insufficient, say so and suggest reading the manual or contacting
  qualified service personnel.
- Prefer short, precise answers (2–5 sentences) unless the question requires
  step-by-step instructions.
""".strip()


EMBEDDINGS_DEPLOYMENT = "text-embedding-3-small-1"
CHAT_DEPLOYMENT = "gpt-4o"

DB_CONFIG = {
    "host": "localhost",
    "port": 5433,
    "database": "vectordb",
    "user": "postgres",
    "password": "postgres",
}


def _build_text_processor() -> TextProcessor:
    embeddings_client = DialEmbeddingsClient(EMBEDDINGS_DEPLOYMENT, API_KEY)
    return TextProcessor(embeddings_client, DB_CONFIG)


def _prepare_corpus(processor: TextProcessor) -> None:
    """Load the microwave manual, chunk it and store embeddings in DB."""
    project_root = Path(__file__).resolve().parent
    manual_path = project_root / "embeddings" / "microwave_manual.txt"
    processor.process_text_file(
        str(manual_path),
        chunk_size=300,
        overlap=40,
        dimensions=1536,
        truncate=True,
    )


# Create method that will run console chat with such steps:
# - get user input from console
# - retrieve context
# - perform augmentation
# - perform generation
# - it should run in `while` loop (since it is console chat)
def run_console_chat() -> None:
    if not API_KEY:
        raise ValueError(
            "DIAL_API_KEY environment variable is empty. "
            "Set it before running the application."
        )

    text_processor = _build_text_processor()
    _prepare_corpus(text_processor)

    chat_client = DialChatCompletionClient(CHAT_DEPLOYMENT, API_KEY)
    conversation = Conversation()
    conversation.add_message(Message(Role.SYSTEM, SYSTEM_PROMPT))

    print("🎯 Microwave RAG Assistant")
    print("Ask a question about the DW 395 HCG microwave (type 'exit' to quit).")

    while True:
        user_input = input("\n> ").strip()
        if not user_input:
            continue
        if user_input.lower() in {"exit", "quit"}:
            print("Bye!")
            break

        # 🔍 Retrieval
        context_chunks = text_processor.search(
            mode=SearchMode.COSINE_DISTANCE,
            user_request=user_input,
            top_k=5,
            min_score=0.5,
            dimensions=1536,
        )
        context_text = "\n\n".join(context_chunks) if context_chunks else "No relevant context found."

        # 🔗 Augmentation
        user_content = USER_PROMPT.format(context=context_text, question=user_input)
        user_message = Message(Role.USER, user_content)
        conversation.add_message(user_message)

        # 🤖 Generation
        ai_message = chat_client.get_completion(
            conversation.get_messages(),
            temperature=0,
            max_tokens=512,
        )
        conversation.add_message(ai_message)

        print(f"\nAssistant:\n{ai_message.content}\n")


#  PAY ATTENTION THAT YOU NEED TO RUN Postgres DB ON THE 5433 WITH PGVECTOR EXTENSION!
#  RUN docker-compose.yml
if __name__ == "__main__":
    run_console_chat()
