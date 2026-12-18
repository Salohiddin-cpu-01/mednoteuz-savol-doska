import json
import os
import re
import sqlite3
from datetime import datetime, timezone
from io import BytesIO
from typing import List, Literal, Optional

import httpx
from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from google import genai
from google.genai import types
from pydantic import BaseModel, Field
from pypdf import PdfReader

APP_NAME = "MedNoteUZ AI Tutor API"
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
TELEGRAM_BOT_TOKEN = os.getenv("BOT_TOKEN", "").strip()
DB_PATH = os.getenv("RESULTS_DB_PATH", "mednoteuz_results.db")

if not GEMINI_API_KEY:
    raise RuntimeError("GEMINI_API_KEY muhit o‘zgaruvchisi topilmadi.")

client = genai.Client(api_key=GEMINI_API_KEY)

app = FastAPI(title=APP_NAME)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


class OptionItem(BaseModel):
    id: Literal["a", "b", "c", "d"]
    text: str


class BoardStep(BaseModel):
    step_title: str
    diagram: str = "default_scheme"
    mascot_say: str
    fact: str
    metric: str = ""
    mnemonic: str = ""


class QuestionItem(BaseModel):
    id: str
    subject: str
    topic: str
    category: str
    latin_tag: str = ""
    question: str
    options: List[OptionItem] = Field(min_length=2, max_length=4)
    correct_option_id: Literal["a", "b", "c", "d"]
    wrong_feedback: str
    mascot_intro: str
    board_steps: List[BoardStep] = Field(min_length=1)


class StudyPackResponse(BaseModel):
    total_pdf_pages: int = 0
    used_pages: str = ""
    questions: List[QuestionItem]


class AskMascotRequest(BaseModel):
    user_question: str = Field(min_length=1, max_length=1500)
    subject: str = "Tibbiyot"
    topic: str = ""
    current_question: str = ""
    context_notes: str = ""


class AskMascotResponse(BaseModel):
    answer: str
    key_takeaway: str


class SaveResultRequest(BaseModel):
    telegram_id: Optional[int] = None
    subject: str = "Barchasi"
    score: int = 0
    wrong_count: int = 0
    total_questions: int = 0
    used_pages: str = ""


def init_results_db() -> None:
    conn = sqlite3.connect(DB_PATH)
    try:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS quiz_results (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                telegram_id INTEGER,
                subject TEXT NOT NULL,
                score INTEGER NOT NULL,
                wrong_count INTEGER NOT NULL,
                total_questions INTEGER NOT NULL,
                used_pages TEXT DEFAULT '',
                created_at TEXT NOT NULL
            )
            """
        )
        conn.commit()
    finally:
        conn.close()


init_results_db()


def extract_json_array(raw_text: str) -> list:
    cleaned = raw_text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)

    start = cleaned.find("[")
    end = cleaned.rfind("]")
    if start != -1 and end != -1 and end > start:
        cleaned = cleaned[start : end + 1]

    data = json.loads(cleaned)
    if not isinstance(data, list) or not data:
        raise ValueError("AI javobi bo‘sh yoki massiv emas.")
    return data


def extract_pdf_pages(
    file_bytes: bytes,
    start_page: int = 1,
    end_page: int = 0,
    max_chars: int = 28000,
) -> tuple[str, int, str]:
    reader = PdfReader(BytesIO(file_bytes))
    total_pages = len(reader.pages)
    if total_pages == 0:
        raise HTTPException(status_code=400, detail="PDF faylda sahifalar topilmadi.")

    p_start = max(1, min(start_page, total_pages))
    p_end = total_pages if end_page <= 0 else max(p_start, min(end_page, total_pages))

    chunks: List[str] = []
    total_chars = 0

    for page_num in range(p_start, p_end + 1):
        txt = (reader.pages[page_num - 1].extract_text() or "").strip()
        if not txt:
            continue
        part = f"\n--- Sahifa {page_num} ---\n{txt}"
        if total_chars + len(part) > max_chars:
            chunks.append(part[: max_chars - total_chars])
            p_end = page_num
            break
        chunks.append(part)
        total_chars += len(part)

    result = "".join(chunks).strip()
    if not result:
        raise HTTPException(
            status_code=400,
            detail="Tanlangan sahifalardan matn o‘qib bo‘lmadi (skanerlangan rasm bo‘lishi mumkin).",
        )
    return result, total_pages, f"{p_start}-{p_end}"


async def send_telegram_summary(chat_id: int, text: str) -> None:
    if not TELEGRAM_BOT_TOKEN or not chat_id:
        return
    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    async with httpx.AsyncClient(timeout=10.0) as http_client:
        try:
            await http_client.post(
                url,
                json={
                    "chat_id": chat_id,
                    "text": text,
                    "parse_mode": "HTML",
                },
            )
        except Exception:
            pass


@app.get("/health")
def health_check():
    return {"status": "ok", "model": GEMINI_MODEL}


@app.post("/api/generate-study-pack", response_model=StudyPackResponse)
async def generate_study_pack(
    subject: str = Form("Umumiy tibbiyot"),
    topic: str = Form("Asosiy mavzular"),
    question_count: int = Form(8),
    start_page: int = Form(1),
    end_page: int = Form(0),
    study_notes: str = Form(""),
    pdf_file: Optional[UploadFile] = File(None),
):
    question_count = max(3, min(20, question_count))
    source_parts: List[str] = []
    total_pdf_pages = 0
    used_pages = ""

    if pdf_file is not None:
        raw_bytes = await pdf_file.read()
        if not raw_bytes:
            raise HTTPException(status_code=400, detail="Yuklangan PDF fayl bo‘sh.")
        if len(raw_bytes) > 25 * 1024 * 1024:
            raise HTTPException(status_code=400, detail="PDF hajmi 25 MB dan oshmasligi kerak.")
        pdf_text, total_pdf_pages, used_pages = extract_pdf_pages(
            raw_bytes, start_page=start_page, end_page=end_page
        )
        source_parts.append(
            f"PDF MATERIAL ({pdf_file.filename}, sahifalar {used_pages}/{total_pdf_pages}):\n{pdf_text}"
        )

    if study_notes.strip():
        source_parts.append(f"TALABA KONSPEKT/TEST MATNI:\n{study_notes.strip()[:12000]}")

    if not source_parts:
        source_parts.append(
            f"Fan: {subject}. Mavzu: {topic}. Darslik va klinik tavsiyalarga mos nazariy + klinik test tuzing."
        )

    combined_source = "\n\n".join(source_parts)

    prompt = f"""
Siz tibbiyot universiteti (davolash ishi) talabalari uchun kuchli o‘quv mentorisiz.
Vazifa: Quyidagi manba asosida {question_count} ta yuqori sifatli ko‘p tanlovli test va bosqichma-bosqich vizual doska ssenariysini yarating.

Talablar:
1. Til: O‘zbekcha (lotin alifbosida), ilmiy-klinik terminlar o‘zbekcha + lotincha ko‘rsatilsin.
2. Har bir savolda 3 yoki 4 ta variant bo‘lsin (id: "a", "b", "c", "d").
3. Har bir savolda 2–3 ta `board_steps` bo‘lsin: mexanizm, muhim raqam/ko‘rsatkich, ko‘p adashiladigan joy va mnemonika.
4. `diagram` qiymati faqat quyidagilardan biri bo‘lsin:
   "bone_marrow_flow", "rbc_cycle", "spleen_clearance", "coronary_diastole", "hr_diastole_tradeoff", "default_scheme".
5. Faqat toza JSON array qaytaring (markdown ``` bloklarsiz).

Fan: {subject}
Mavzu: {topic}

MANBA:
{combined_source}
"""

    try:
        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=0.35,
                response_mime_type="application/json",
            ),
        )
        raw_items = extract_json_array(response.text or "")
        validated: List[QuestionItem] = []

        for idx, item in enumerate(raw_items, start=1):
            item.setdefault("id", f"ai_q_{idx}")
            item.setdefault("subject", subject)
            item.setdefault("topic", topic)
            item.setdefault("category", f"{subject} • AI Doska")
            item.setdefault("latin_tag", "")
            item.setdefault("wrong_feedback", "Bu variantda klinik/fiziologik tafovut bor.")
            item.setdefault("mascot_intro", "Keling, shu savolni tahlil qilamiz.")
            steps = item.get("board_steps") or []
            if not steps:
                steps = [
                    {
                        "step_title": "1-blok • Xulosa",
                        "diagram": "default_scheme",
                        "mascot_say": "Asosiy mexanizmni eslab qoling.",
                        "fact": item.get("wrong_feedback", ""),
                        "metric": "",
                        "mnemonic": "",
                    }
                ]
            item["board_steps"] = steps
            validated.append(QuestionItem.model_validate(item))

        return StudyPackResponse(
            total_pdf_pages=total_pdf_pages,
            used_pages=used_pages,
            questions=validated,
        )

    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail=f"AI test yaratishda xatolik yuz berdi: {exc}",
        )


@app.post("/api/ask-mascot", response_model=AskMascotResponse)
def ask_mascot(req: AskMascotRequest):
    prompt = f"""
Siz MedNoteUZ tibbiy maskot-tyutorisiz. Tibbiyot talabasining savoliga aniq, qisqa, tushunarli va xatosiz javob bering.
O‘zbek tilida (lotin) yozing, kerakli joyda lotincha terminni keltiring.

Kontekst:
- Fan: {req.subject}
- Mavzu: {req.topic}
- Joriy savol: {req.current_question}
- Qo‘shimcha eslatma: {req.context_notes}

Talaba savoli:
{req.user_question}

Javobni faqat quyidagi JSON obyekt ko‘rinishida qaytaring:
{{"answer": "...", "key_takeaway": "..."}}
"""

    try:
        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=0.3,
                response_mime_type="application/json",
            ),
        )
        raw = (response.text or "").strip()
        raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.IGNORECASE)
        parsed = json.loads(raw)
        return AskMascotResponse(
            answer=str(parsed.get("answer", "Tushuntirish tayyorlanmadi.")),
            key_takeaway=str(parsed.get("key_takeaway", "Asosiy mexanizmni takrorlang.")),
        )
    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Maskot javobida xatolik: {exc}",
        )


@app.post("/api/save-result")
async def save_quiz_result(req: SaveResultRequest, background_tasks: BackgroundTasks):
    now_iso = datetime.now(timezone.utc).isoformat()

    conn = sqlite3.connect(DB_PATH)
    try:
        conn.execute(
            """
            INSERT INTO quiz_results
                (telegram_id, subject, score, wrong_count, total_questions, used_pages, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                req.telegram_id,
                req.subject,
                req.score,
                req.wrong_count,
                req.total_questions,
                req.used_pages,
                now_iso,
            ),
        )
        conn.commit()
    finally:
        conn.close()

    summary = (
        f"📊 <b>MedNoteUZ Savol-Doska natijangiz</b>\n\n"
        f"• Fan: <b>{req.subject}</b>\n"
        f"• To‘plangan ball: <b>{req.score}</b>\n"
        f"• Qolgan xatolar: <b>{req.wrong_count}</b>\n"
        f"• Bazadagi savollar: <b>{req.total_questions}</b>"
        + (f"\n• PDF sahifalar: <b>{req.used_pages}</b>" if req.used_pages else "")
    )

    if req.telegram_id:
        background_tasks.add_task(send_telegram_summary, req.telegram_id, summary)

    return {"status": "saved", "saved_at": now_iso, "summary": summary}


@app.get("/api/results/{telegram_id}")
def get_user_results(telegram_id: int, limit: int = 10):
    limit = max(1, min(50, limit))
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute(
            """
            SELECT id, subject, score, wrong_count, total_questions, used_pages, created_at
            FROM quiz_results
            WHERE telegram_id = ?
            ORDER BY id DESC
            LIMIT ?
            """,
            (telegram_id, limit),
        ).fetchall()
        return {"telegram_id": telegram_id, "results": [dict(r) for r in rows]}
    finally:
        conn.close()