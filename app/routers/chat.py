from datetime import datetime, timezone
from uuid import UUID
from fastapi import APIRouter, Depends, HTTPException
from app.db import get_conn
from app.routers.vehicles import DEV_USER_ID
from app.schemas import ChatVehicleUpdate, ChatUpdate

router = APIRouter()

@router.post("", status_code=201)
def create_chat(user_id: str = DEV_USER_ID, conn=Depends(get_conn)):
    title = "new chat"
    summary = "new chat for car maintenance"
    
    return conn.execute(
        """insert into chats (user_id, title, summary)
           values (%s, %s, %s) returning *""",
        (user_id, title, summary)).fetchone()
    
@router.get("", status_code=200)
def get_all_chats(user_id: str = DEV_USER_ID, conn=Depends(get_conn)):
    return conn.execute(
        """
            select * from chats 
            where user_id = %s
            order by created_at desc
        """,
        (user_id,)).fetchall()
    
@router.get("/{chat_id}")
def get_chat(chat_id: UUID, user_id: str = DEV_USER_ID, conn=Depends(get_conn)):
    print(chat_id)
    res = conn.execute(
        """
            select * from chats 
            where id = %s and user_id = %s
        """,
        (chat_id, user_id)).fetchone()
    
    if res is None:
        raise HTTPException(404, "chat not found")
    
    return res

@router.patch("/{chat_id}/vehicle")
def set_chat_vehicle(chat_id: UUID, body: ChatVehicleUpdate, user_id: str = DEV_USER_ID, conn=Depends(get_conn)):
    
    owned = conn.execute(
        "select 1 from vehicles where id = %s and user_id = %s and deleted_at is null",
        (body.vehicle_id, user_id)).fetchone()
    
    if owned is None:
        raise HTTPException(404, "vehicle not found")

    row = conn.execute(
        """update chats set vehicle_id = %s, updated_at = now()
           where id = %s and user_id = %s and vehicle_id is null
           returning *""",
        (body.vehicle_id, chat_id, user_id)).fetchone()
    
    if row is None:
        raise HTTPException(409, "chat not found, or it already has a car")
    
    return row

@router.patch("/{chat_id}")
def update_chat(chat_id: UUID, body: ChatUpdate,
                user_id: str = DEV_USER_ID, conn=Depends(get_conn)):
    changes = body.model_dump(exclude_none=True)
    if not changes:
        raise HTTPException(400, "nothing to update")

    cols = ", ".join(f"{k} = %s" for k in changes)
    row = conn.execute(
        f"""update chats set {cols}, updated_at = now()
            where id = %s and user_id = %s
            returning *""",
        (*changes.values(), chat_id, user_id)).fetchone()

    if row is None:
        raise HTTPException(404, "chat not found")
    return row