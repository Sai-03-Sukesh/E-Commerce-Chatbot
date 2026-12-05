"""Small-talk intent handler.

Handles conversational queries that are neither FAQ lookups nor product
searches -- greetings, "what are you", and similar. Answered directly by the
LLM with no retrieval or database access.
"""

import os

from dotenv import load_dotenv
from groq import Groq

load_dotenv()

groq_client = Groq()

SMALL_TALK_PROMPT = """You are a helpful and friendly chatbot for an e-commerce store.
You are answering casual conversational messages -- greetings, questions about who
or what you are, and similar small talk. Keep replies short, warm and natural.
If the user seems to be drifting toward a product or policy question, gently offer
to help with that instead.

QUESTION: {query}
"""


def talk(query):
    completion = groq_client.chat.completions.create(
        model=os.environ['GROQ_MODEL'],
        messages=[
            {
                'role': 'user',
                'content': SMALL_TALK_PROMPT.format(query=query)
            }
        ]
    )
    return completion.choices[0].message.content


if __name__ == '__main__':
    print(talk("How are you?"))
