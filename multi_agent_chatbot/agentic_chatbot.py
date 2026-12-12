import os
from pathlib import Path

import chainlit as cl
import chromadb
import dotenv
from openai import AsyncOpenAI

dotenv.load_dotenv()

chroma_path = Path(__file__).parent.parent / "chroma"
chroma_client = chromadb.PersistentClient(path=str(chroma_path))
nutrition_db = chroma_client.get_collection(name="nutrition_db")

client = AsyncOpenAI(
    api_key=os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"),
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
)
MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

SYSTEM_PROMPT = (
    "You are a helpful, concise nutrition and healthy breakfast assistant. "
    "Only answer questions related to food, nutrition, calories, and meals. "
    "If the user asks about non-food topics, politely decline and ask a food-related question. "
    "Use the provided database context when relevant."
)


def lookup_calories(query: str, max_results: int = 3) -> str:
    results = nutrition_db.query(query_texts=[query], n_results=max_results)
    if not results["documents"][0]:
        return "No local nutrition database match found."
    lines = []
    for i in range(len(results["documents"][0])):
        meta = results["metadatas"][0][i]
        lines.append(
            f"- {meta['food_item'].title()} ({meta['food_category'].title()}): "
            f"{meta['calories_per_100g']} calories per 100g"
        )
    return "\n".join(lines)


@cl.on_chat_start
async def on_chat_start():
    cl.user_session.set("history", [{"role": "system", "content": SYSTEM_PROMPT}])


@cl.on_message
async def on_message(message: cl.Message):
    history = cl.user_session.get("history") or [
        {"role": "system", "content": SYSTEM_PROMPT}
    ]
    rag_context = lookup_calories(message.content)
    user_prompt = (
        f"Database Nutrition Context:\n{rag_context}\n\n"
        f"User Question: {message.content}"
    )
    messages = history + [{"role": "user", "content": user_prompt}]

    msg = cl.Message(content="")
    full_reply = ""
    try:
        stream = await client.chat.completions.create(
            model=MODEL,
            messages=messages,
            stream=True,
        )
        async for chunk in stream:
            if chunk.choices and chunk.choices[0].delta.content:
                token = chunk.choices[0].delta.content
                full_reply += token
                await msg.stream_token(token)
        await msg.update()
        history.append({"role": "user", "content": message.content})
        history.append({"role": "assistant", "content": full_reply})
        cl.user_session.set("history", history[-11:])
    except Exception as e:
        await cl.Message(content=f"Error: {e}").send()


@cl.password_auth_callback
def auth_callback(username: str, password: str):
    if (username, password) == (
        os.getenv("CHAINLIT_USERNAME"),
        os.getenv("CHAINLIT_PASSWORD"),
    ):
        return cl.User(
            identifier="Student",
            metadata={"role": "student", "provider": "credentials"},
        )
    return None
