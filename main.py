import hmac
import os
import time
from pathlib import Path
from typing import List, Optional
from urllib.parse import unquote

import anthropic
import psycopg
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from psycopg.types.json import Jsonb
from pydantic import BaseModel, Field

load_dotenv()

api_key = os.getenv("ANTHROPIC_API_KEY")
database_url = os.getenv("DATABASE_URL")
app_password = os.getenv("APP_PASSWORD")
if not api_key:
    raise RuntimeError("ANTHROPIC_API_KEY manquante dans le fichier .env")
if not database_url:
    raise RuntimeError("DATABASE_URL manquante dans le fichier .env")
if not app_password:
    raise RuntimeError("APP_PASSWORD manquant dans le fichier .env")

client = anthropic.Anthropic(api_key=api_key)

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

BASE_DIR = Path(__file__).parent


class Message(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    model: str
    max_tokens: int
    messages: List[Message]
    system: Optional[str] = None


class VocabList(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    words: List[str] = Field(min_length=1, max_length=30000)


def require_password(x_app_password: str = Header(default="")):
    # Le navigateur encode le mot de passe pour accepter les accents
    given = unquote(x_app_password).encode("utf-8")
    if not hmac.compare_digest(given, app_password.encode("utf-8")):
        time.sleep(1)  # ralentit les essais au hasard
        raise HTTPException(status_code=401, detail="Mot de passe incorrect.")


table_ready = False


def run_query(sql, params=()):
    """Ouvre une connexion, exécute la requête et renvoie les lignes."""
    global table_ready
    try:
        with psycopg.connect(database_url, connect_timeout=15) as conn:
            if not table_ready:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS vocab_lists (
                        id SERIAL PRIMARY KEY,
                        name TEXT NOT NULL,
                        words JSONB NOT NULL,
                        created_at TIMESTAMPTZ NOT NULL DEFAULT now()
                    )
                    """
                )
                table_ready = True
            cursor = conn.execute(sql, params)
            return cursor.fetchall() if cursor.description else []
    except psycopg.Error as e:
        print("Erreur base de données :", type(e).__name__)
        raise HTTPException(status_code=503, detail="Base de données indisponible.")


@app.get("/")
def serve_frontend():
    # no-cache : le navigateur vérifie à chaque ouverture s'il y a une nouvelle version
    return FileResponse(BASE_DIR / "index.html", headers={"Cache-Control": "no-cache"})


@app.get("/api/check", dependencies=[Depends(require_password)])
def check():
    return {"ok": True}


@app.get("/api/lists", dependencies=[Depends(require_password)])
def get_lists():
    rows = run_query(
        "SELECT id, name, jsonb_array_length(words), created_at "
        "FROM vocab_lists ORDER BY created_at DESC"
    )
    return [
        {"id": r[0], "name": r[1], "count": r[2], "created_at": r[3].isoformat()}
        for r in rows
    ]


@app.get("/api/lists/{list_id}", dependencies=[Depends(require_password)])
def get_list(list_id: int):
    rows = run_query("SELECT name, words FROM vocab_lists WHERE id = %s", (list_id,))
    if not rows:
        raise HTTPException(status_code=404, detail="Liste introuvable.")
    return {"name": rows[0][0], "words": rows[0][1]}


@app.post("/api/lists", dependencies=[Depends(require_password)])
def save_list(data: VocabList):
    rows = run_query(
        "INSERT INTO vocab_lists (name, words) VALUES (%s, %s) RETURNING id",
        (data.name, Jsonb(data.words)),
    )
    return {"id": rows[0][0]}


@app.delete("/api/lists/{list_id}", dependencies=[Depends(require_password)])
def delete_list(list_id: int):
    run_query("DELETE FROM vocab_lists WHERE id = %s", (list_id,))
    return {"ok": True}


@app.post("/api/chat", dependencies=[Depends(require_password)])
def chat(req: ChatRequest):
    try:
        params = {
            "model": req.model,
            "max_tokens": req.max_tokens,
            "messages": [{"role": m.role, "content": m.content} for m in req.messages],
        }
        if req.system:
            params["system"] = req.system

        response = client.messages.create(**params)

        return {"content": [{"text": response.content[0].text}]}

    except anthropic.APIStatusError as e:
        raise HTTPException(status_code=e.status_code, detail=str(e.message))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
