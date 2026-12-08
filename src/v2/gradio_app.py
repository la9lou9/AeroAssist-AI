"""Gradio interface for the AeroAssist-TN demo.

The app talks to the FastAPI service, so the text and voice paths are exactly
the same as the HTML UI.  Start the API first::

    uvicorn src.v2.api:app --reload
    python -m src.v2.gradio_app
"""

from __future__ import annotations

import os

import gradio as gr
import httpx

API_URL = os.environ.get("AEROASSIST_API", "http://127.0.0.1:8000")

STATUS_LABEL = {
    "scheduled": "🟦 مقررة",
    "delayed": "🟨 متأخرة",
    "cancelled": "🟥 ملغاة",
    "boarding": "🟩 في طور الركوب",
    "departed": "⬜ قلعت",
    "landed": "⬜ وصلت",
}

EXAMPLES = [
    "باب الرحلة TU720 وين؟",
    "وقتاش تقلع الرحلة AF1185؟",
    "الفاليزة متاعي ما خرجتش، شنعمل؟",
    "ويفي موجود في الترمينال؟",
    "نجم ناخذ سائل معايا في الكابينة؟",
    "الرحلة TU721 تأخرت برشة، شنعمل؟",
]


def chat(message: str, history: list[dict]) -> tuple[list[dict], str, str]:
    history = history or []
    message = (message or "").strip()
    if not message:
        return history, "", ""
    try:
        response = httpx.post(
            f"{API_URL}/api/chat",
            json={"message": message, "session_id": "gradio"},
            timeout=60,
        )
        response.raise_for_status()
        payload = response.json()
    except Exception as error:
        history = history + [
            {"role": "user", "content": message},
            {"role": "assistant", "content": f"⚠️ تعذّر الاتصال بالخادم: {error}"},
        ]
        return history, "", ""

    history = history + [
        {"role": "user", "content": message},
        {"role": "assistant", "content": payload["response"]},
    ]
    intent = payload["nlu"]["intent"]
    score = intent.get("score")
    debug = (
        f"**النية:** `{intent['label']}`"
        + (f" ({score:.2f})" if score is not None else "")
        + f" · **الإجراء:** `{payload['plan']['action']}`"
        + f" · **المصدر:** `{payload['plan']['source']}`"
        + f" · **الزمن:** {payload['latency_ms']:.0f} ms"
    )
    return history, "", debug


def transcribe(path: str) -> str:
    if not path:
        return ""
    with open(path, "rb") as handle:
        response = httpx.post(
            f"{API_URL}/api/transcribe",
            files={"file": ("audio.wav", handle, "audio/wav")},
            timeout=300,
        )
    if response.status_code != 200:
        return f"⚠️ {response.json().get('detail', 'transcription failed')}"
    return response.json()["text"]


def load_flights(limit: int = 12) -> str:
    try:
        rows = httpx.get(f"{API_URL}/flights", params={"limit": limit}, timeout=20).json()
    except Exception as error:
        return f"⚠️ {error}"
    lines = ["| الرحلة | الوجهة | الحالة | الإقلاع | البوابة | الترمينال |", "| --- | --- | --- | --- | --- | --- |"]
    for row in rows:
        lines.append(
            f"| **{row['flight_number']}** | {row.get('destination') or '—'} | "
            f"{STATUS_LABEL.get(row['status'], row['status'])} | "
            f"{row.get('estimated_departure') or '—'} | {row.get('gate') or '—'} | "
            f"{row.get('terminal') or '—'} |"
        )
    return "\n".join(lines)


with gr.Blocks(title="AeroAssist-TN") as demo:
    gr.Markdown(
        "# ✈️ AeroAssist-TN\n"
        "مساعد المطار بالدارجة التونسية — **données simulées, corpus synthétique**."
    )
    with gr.Row():
        with gr.Column(scale=3):
            chatbot = gr.Chatbot(height=420, label="المحادثة", rtl=True)
            with gr.Row():
                message = gr.Textbox(
                    label="سؤالك",
                    placeholder="مثال: باب الرحلة TU720 وين؟",
                    scale=5,
                    container=False,
                )
                send = gr.Button("إرسال", variant="primary", scale=1)
            analysis = gr.Markdown("—")
        with gr.Column(scale=2):
            with gr.Tab("لوحة الرحلات"):
                flights = gr.Markdown("…")
                refresh = gr.Button("تحديث", size="sm")
            with gr.Tab("صوت"):
                audio = gr.Audio(sources=["microphone", "upload"], type="filepath", label="تسجيل")
                transcribe_button = gr.Button("🎙️ تحويل الصوت إلى نص")
                transcript = gr.Textbox(label="النص", interactive=False)
            with gr.Tab("مساعدة"):
                gr.Markdown(
                    "- اكتب سؤالك بالدارجة أو بالعربية أو بالفرنسية.\n"
                    "- استعمل الميكروفون ثم أرسل النص.\n"
                    "- اضغط على مثال للبدء بسرعة.\n"
                    "- API: `/docs` · HTML UI: `/`."
                )
    gr.Examples(EXAMPLES, inputs=message, label="أمثلة")
    gr.Markdown(
        "⚠️ **Les vols sont simulés.** Ne pas utiliser pour une décision de voyage réelle."
    )

    send.click(chat, [message, chatbot], [chatbot, message, analysis])
    message.submit(chat, [message, chatbot], [chatbot, message, analysis])
    transcribe_button.click(transcribe, audio, transcript).then(
        lambda text: text, transcript, message
    )
    refresh.click(load_flights, None, flights)
    demo.load(load_flights, None, flights)


if __name__ == "__main__":
    demo.launch(
        server_name="127.0.0.1",
        server_port=7860,
        theme=gr.themes.Soft(primary_hue="emerald"),
    )
