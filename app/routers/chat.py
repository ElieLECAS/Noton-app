"""Le chat : une question, le wiki entier, une réponse streamée, ses pages citées.

Événements SSE (``data: {...}``), dans l'ordre : ``stage`` → ``thinking``* → ``message``* →
``sources`` → ``done``. En cas d'échec : ``error``. Le message utilisateur est persisté avant
l'appel ; la réponse ne l'est que si elle existe.
"""
from __future__ import annotations

import json
import logging
from datetime import datetime
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from sqlmodel import Session

from app.config import settings
from app.database import engine, get_session
from app.models.conversation import Conversation
from app.models.message import Message
from app.models.user import UserRead
from app.routers.auth import get_current_user
from app.services import sav_service
from app.services.mistral_service import MistralRateLimitError
from app.services.wiki_chat_service import WikiAnswer, load_history, load_precedent, sse
from app.services.wiki_service import WikiUnavailable, get_snapshot

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/chat", tags=["chat"])


class ChatRequest(BaseModel):
    message: str
    conversation_id: int
    sav: bool = False


def _persist_reply(conversation_id: int, answer) -> Optional[int]:
    """Persiste la réponse dans une session NEUVE : celle de la requête n'est pas garantie
    vivante quand le flux se termine."""
    if not answer.text:
        return None
    try:
        with Session(engine) as session:
            reply = Message(
                conversation_id=conversation_id,
                role="assistant",
                content=answer.text,
                model=answer.model,
                sources=json.dumps(answer.sources, ensure_ascii=False),
                metadata_json={"trace": answer.trace, "anomalies": answer.anomalies, **getattr(answer, "extra", {})},
            )
            session.add(reply)
            conversation = session.get(Conversation, conversation_id)
            if conversation is not None:
                conversation.updated_at = datetime.utcnow()
                session.add(conversation)
            session.commit()
            session.refresh(reply)
            return reply.id
    except Exception:  # noqa: BLE001
        logger.exception("[chat] persistance de la réponse impossible")
        return None


def _tour_sav(session: Session, conversation: Conversation, current_user: UserRead, message: str):
    """Le mode SAV : le même flux SSE, mais l'entretien remplit la fiche (``sav_service``)."""
    history = load_history(session, conversation.id)
    etat = sav_service.charger_etat(
        session, conversation.id, {"username": current_user.username, "email": current_user.email}
    )
    session.add(Message(conversation_id=conversation.id, role="user", content=message))
    conversation.updated_at = datetime.utcnow()
    session.add(conversation)
    session.commit()
    answer = sav_service.SavTurn(
        question=message, history=history, etat=etat, conversation_id=conversation.id, canal="ecrit",
    )
    conversation_id = conversation.id

    async def generate():
        try:
            async for event in answer.run():
                yield event
            message_id = _persist_reply(conversation_id, answer)
            yield sse({"done": True, "message_id": message_id, "trace": answer.trace})
        except MistralRateLimitError as exc:
            yield sse({"error": str(exc)})
        except Exception as exc:  # noqa: BLE001
            logger.exception("[sav] tour en échec")
            yield sse({"error": f"Génération impossible : {exc}"})

    return StreamingResponse(generate(), media_type="text/event-stream")


@router.post("/stream")
async def stream_chat(
    request: ChatRequest,
    current_user: UserRead = Depends(get_current_user),
    session: Session = Depends(get_session),
):
    message = (request.message or "").strip()
    if not message:
        raise HTTPException(status_code=422, detail="Message vide")
    conversation = session.get(Conversation, request.conversation_id)
    if not conversation or conversation.user_id != current_user.id:
        raise HTTPException(status_code=404, detail="Conversation non trouvée")
    if request.sav:
        return _tour_sav(session, conversation, current_user, message)
    try:
        snapshot = get_snapshot()
    except WikiUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc))

    history = load_history(session, conversation.id)
    precedent = load_precedent(session, conversation.id)
    session.add(Message(conversation_id=conversation.id, role="user", content=message))
    conversation.updated_at = datetime.utcnow()
    session.add(conversation)
    session.commit()

    logger.info(
        "[chat] tour — conversation=%s user=%s question=%d car. historique=%d msgs wiki=%s",
        conversation.id,
        current_user.id,
        len(message),
        len(history),
        snapshot.cache_key,
    )
    answer = WikiAnswer(
        question=message, history=history, snapshot=snapshot, model=settings.MODEL_FAST, precedent=precedent
    )
    conversation_id = conversation.id

    async def generate():
        try:
            async for event in answer.run():
                yield event
            message_id = _persist_reply(conversation_id, answer)
            yield sse({"done": True, "message_id": message_id, "trace": answer.trace})
        except MistralRateLimitError as exc:
            yield sse({"error": str(exc)})
        except Exception as exc:  # noqa: BLE001
            logger.exception("[chat] génération en échec")
            yield sse({"error": f"Génération impossible : {exc}"})

    return StreamingResponse(generate(), media_type="text/event-stream")
