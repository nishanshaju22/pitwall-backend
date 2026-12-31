import logging
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException
from psycopg.types.json import Jsonb

from app.db import get_conn
from app.routers.vehicles import DEV_USER_ID
from app.schemas import MessageCreate
from rag.citations import number_citations
from rag.pipeline import HISTORY_MESSAGES, PipelineConfig, answer_question
from rag.vehicle import vehicle_conflict

router = APIRouter()
log = logging.getLogger("uvicorn")

CITATION_FIELDS = ("chunk_id", "doc_id", "make", "model", "year", "page", "score")


@router.post("/{chat_id}/messages", status_code=201)
def send_message(chat_id: UUID, body: MessageCreate, user_id: str = DEV_USER_ID, conn=Depends(get_conn)):
    chat = conn.execute(
        """select c.id, v.make, v.model, v.year
           from chats c left join vehicles v on v.id = c.vehicle_id
           where c.id = %s and c.user_id = %s""",
        (chat_id, user_id)).fetchone()
    
    if chat is None:
        raise HTTPException(404, "chat not found")

    is_first = conn.execute(
        "select not exists (select 1 from messages where chat_id = %s) as first",
        (chat_id,)).fetchone()["first"]

    # The last few turns, so a follow-up can be rewritten into a self-contained search.
    history = conn.execute(
        """select role, content from messages where chat_id = %s
           order by created_at desc, id desc limit %s""",
        (chat_id, HISTORY_MESSAGES)).fetchall()[::-1]

    user_msg = conn.execute(
        """insert into messages (chat_id, role, content)
           values (%s, 'user', %s) returning *""",
        (chat_id, body.content)).fetchone()
    conn.commit()

    vehicle = ({"make": chat["make"], "model": chat["model"], "year": chat["year"]}
               if chat["make"] else None)
    if vehicle is None and body.make and body.model:
        vehicle = {"make": body.make, "model": body.model, "year": body.year}

    # A chat locked to a car only answers for that car: no model call for another make/model.
    if vehicle and (asked := vehicle_conflict(vehicle, body.content)):
        reply = (f"This chat is for your {vehicle['year']} {vehicle['make']} {vehicle['model']}. "
                 "To get an answer about a different car, start a new chat.")
        assistant_msg = conn.execute(
            """insert into messages (chat_id, role, content, trace)
               values (%s, 'assistant', %s, %s) returning *""",
            (chat_id, reply,
             Jsonb({"blocked": "vehicle_mismatch", "vehicle": vehicle, "asked": asked}))
        ).fetchone()
        conn.execute("update chats set updated_at = now() where id = %s", (chat_id,))
        return {"user_message": user_msg, "assistant_message": assistant_msg}

    try:
        result = answer_question(body.content, PipelineConfig(), vehicle=vehicle, history=history)
    except Exception:
        log.exception("answer_question failed for chat %s", chat_id)
        raise HTTPException(502, "could not generate an answer; your question was saved")

    # Show numbered citations [1][2] instead of raw chunk ids; keep the raw text in the trace.
    by_id = {h["chunk_id"]: h for h in result["hits"]}
    answer_text, order = number_citations(result["answer"], set(by_id))
    citations = (
        [{**{k: by_id[i].get(k) for k in CITATION_FIELDS}, "n": n} for n, i in enumerate(order, 1)]
        + [{**{k: h.get(k) for k in CITATION_FIELDS}, "n": None}
           for h in result["hits"] if h["chunk_id"] not in order]
    )
    trace = {
        "vehicle": result["vehicle"],
        "search_query": result["search_query"],
        "standalone_question": result["standalone_question"],
        "needs_history": result["needs_history"],
        "config": result["config"],
        "latency_ms": result["latency_ms"],
        "tokens": result["tokens"],
        "truncated": result["truncated"],
        "invalid_citations": result["invalid_citations"],
        "raw_answer": result["answer"],
    }
    
    assistant_msg = conn.execute(
        """insert into messages (chat_id, role, content, citations, notice, trace)
           values (%s, 'assistant', %s, %s, %s, %s) returning *""",
        (chat_id, answer_text, Jsonb(citations),
         Jsonb(result["notice"]) if result["notice"] else None, Jsonb(trace))).fetchone()

    if is_first:
        text = " ".join(body.content.split())
        conn.execute(
            "update chats set title = %s, summary = %s, updated_at = now() where id = %s",
            (text[:60], text[:200], chat_id))
    else:
        conn.execute("update chats set updated_at = now() where id = %s", (chat_id,))

    return {"user_message": user_msg, "assistant_message": assistant_msg}


@router.get("/{chat_id}/messages")
def list_messages(chat_id: UUID, user_id: str = DEV_USER_ID, conn=Depends(get_conn)):
    return conn.execute(
        """select m.* from messages m
           join chats c on c.id = m.chat_id
           where m.chat_id = %s and c.user_id = %s
           order by m.created_at, m.id""",
        (chat_id, user_id)).fetchall()