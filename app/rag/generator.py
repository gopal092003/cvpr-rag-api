from groq import Groq

from app.config import (
    GROQ_API_KEY,
    GROQ_MODEL,
)


class Generator:
    """
    Handles answer generation using the Groq LLM.
    """

    def __init__(self):
        self.client = Groq(api_key=GROQ_API_KEY)

    def generate(
        self,
        question: str,
        retrieved_chunks: list[dict],
    ) -> str:
        """
        Generate an answer using the retrieved context.
        """

        context = "\n\n".join(
            [
                f"Paper: {chunk['paper']}\n"
                f"Page: {chunk['page']}\n"
                f"Content:\n{chunk['text']}"
                for chunk in retrieved_chunks
            ]
        )

        prompt = f"""
You are an AI research assistant.

Answer the user's question ONLY using the provided context.

If the answer cannot be found in the context, reply:
"I don't know based on the provided documents."

Context:
{context}

Question:
{question}

Answer:
"""

        response = self.client.chat.completions.create(
            model=GROQ_MODEL,
            messages=[
                {
                    "role": "system",
                    "content": "You answer questions only from the supplied context."
                },
                {
                    "role": "user",
                    "content": prompt,
                },
            ],
            temperature=0.2,
            max_tokens=512,
        )

        return response.choices[0].message.content.strip()