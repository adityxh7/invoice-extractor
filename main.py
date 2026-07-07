import json
import os
import re
from typing import Optional

from dotenv import load_dotenv
from fastapi import FastAPI
from pydantic import BaseModel
from openai import OpenAI

load_dotenv()

app = FastAPI()


client = OpenAI(
    api_key=os.getenv("OPENAI_API_KEY", "dummy"),
    base_url=os.getenv("OPENAI_API_BASE")
)


class ExtractRequest(BaseModel):
    text: str


class InvoiceResponse(BaseModel):
    vendor: str
    amount: float
    currency: str
    date: str


def fallback_extract(text: str):
    vendor = ""

    m = re.search(r"Invoice\s+from\s+(.+?)(?:\.|\n|Total|Amount|Due)", text, re.I)
    if m:
        vendor = m.group(1).strip()

    if not vendor:
        m = re.search(r"Vendor[:\s]+(.+)", text, re.I)
        if m:
            vendor = m.group(1).strip()

    amount = 0.0
    m = re.search(r"(\d+(?:\.\d+)?)", text)
    if m:
        amount = float(m.group(1))

    currency = ""
    m = re.search(r"\b(USD|EUR|GBP|INR)\b", text, re.I)
    if m:
        currency = m.group(1).upper()

    date = ""
    m = re.search(r"\b(20\d\d-\d\d-\d\d)\b", text)
    if m:
        date = m.group(1)

    return {
        "vendor": vendor,
        "amount": amount,
        "currency": currency,
        "date": date,
    }


@app.post("/extract", response_model=InvoiceResponse)
def extract(req: ExtractRequest):

    if not req.text.strip():
        return InvoiceResponse(
            vendor="",
            amount=0,
            currency="",
            date=""
        )

    prompt = f"""
Extract the invoice information.

Return ONLY valid JSON.

Fields:
vendor (string)
amount (number)
currency (3-letter uppercase code)
date (YYYY-MM-DD)

Invoice:
{req.text}
"""

    try:
        response = client.chat.completions.create(
            model=os.getenv("MODEL_NAME", "llama3.2"),
            temperature=0,
            messages=[
                {
                    "role": "user",
                    "content": prompt
                }
            ]
        )

        content = response.choices[0].message.content.strip()

        data = json.loads(content)

    except Exception:
        data = fallback_extract(req.text)

    return InvoiceResponse(**data)