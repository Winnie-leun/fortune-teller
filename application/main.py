#!/usr/bin/env python3
"""占卜师网页：表单建立会话，之后多轮对话。

FORTUNE_MODEL_PATH 指向合并后的模型或 LoRA adapter 时才加载模型。
没设置时走 demo mode，返回固定话术，方便先把界面跑起来。
"""

from __future__ import annotations

import inspect
import os
import sys
import threading
import traceback
import uuid
from datetime import date
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from persona import demo_followup, demo_opening, opening_user, session_system  # noqa: E402
from zodiac import chart_from_date  # noqa: E402

CONCERNS = ["General", "Love", "Career", "Money", "Health", "Family"]
GENDERS = ["Female", "Male", "Non-binary", "Prefer not to say"]
TEMPERATURE = 0.7
TOP_P = 0.9

app = FastAPI(title="Lyra Fortune Teller")
app.mount("/static", StaticFiles(directory=str(ROOT / "static")), name="static")
templates = Jinja2Templates(directory=str(ROOT / "templates"))

_sessions: dict[str, dict] = {}
_session_lock = threading.Lock()
_model_lock = threading.Lock()
_model = None
_tokenizer = None
_loaded_path = None


@app.exception_handler(HTTPException)
async def http_error(_request: Request, exc: HTTPException):
    detail = exc.detail if isinstance(exc.detail, str) else "Request failed."
    return JSONResponse(status_code=exc.status_code, content={"error": detail})


def render_page(request: Request):
    context = {"request": request}
    parameters = list(inspect.signature(templates.TemplateResponse).parameters)
    if parameters and parameters[0] == "request":
        return templates.TemplateResponse(request, "index.html", context)
    return templates.TemplateResponse("index.html", context)


def model_path() -> str:
    return os.environ.get("FORTUNE_MODEL_PATH", "").strip()


def max_new_tokens() -> int:
    raw = os.environ.get("FORTUNE_MAX_NEW_TOKENS", "256").strip()
    try:
        return max(32, min(int(raw), 512))
    except ValueError:
        return 256


def canonical(value: str, options: list[str]) -> str | None:
    key = value.strip().lower()
    for option in options:
        if option.lower() == key:
            return option
    return None


def clean_name(value: str) -> str:
    name = " ".join((value or "").split())
    if not name or len(name) > 40 or any(ord(ch) < 32 for ch in name):
        raise HTTPException(status_code=400, detail="Enter a name of 1 to 40 characters.")
    return name


def parse_birth(value: str) -> str:
    try:
        year, month, day = (int(part) for part in (value or "").split("-"))
        born = date(year, month, day)
    except (TypeError, ValueError):
        raise HTTPException(status_code=400, detail="Enter a real birth date.") from None
    if born.year < 1920 or born > date.today():
        raise HTTPException(status_code=400, detail="Enter a birth date between 1920 and today.")
    return born.isoformat()


def clip_messages(messages: list[dict], limit: int = 16) -> list[dict]:
    system = messages[:1] if messages and messages[0].get("role") == "system" else []
    rest = messages[len(system) :]
    if len(rest) > limit:
        rest = rest[-limit:]
    return system + rest


def load_model(path: str):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    folder = Path(path)
    if not folder.exists():
        raise RuntimeError(f"Model path does not exist: {path}")
    four_bit = os.environ.get("FORTUNE_LOAD_4BIT", "").strip().lower() in {"1", "true", "yes"}
    if four_bit and not torch.cuda.is_available():
        raise RuntimeError("4-bit loading needs a CUDA GPU.")
    if not torch.cuda.is_available():
        print("警告: 没有 CUDA。7B 模型在这台机器上可能会很慢或无法载入。")

    if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        dtype = torch.bfloat16
    elif torch.cuda.is_available():
        dtype = torch.float16
    else:
        dtype = torch.float32
    kwargs = {"low_cpu_mem_usage": True}
    if torch.cuda.is_available():
        kwargs["device_map"] = "auto"
    if four_bit:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype if dtype != torch.float32 else torch.float16,
        )
    else:
        kwargs["torch_dtype"] = dtype

    adapter_file = folder / "adapter_config.json"
    if adapter_file.exists():
        config = __import__("json").loads(adapter_file.read_text(encoding="utf-8"))
        base = os.environ.get("FORTUNE_BASE_MODEL", "").strip() or config.get("base_model_name_or_path")
        if not base:
            raise RuntimeError("Adapter config has no base model. Set FORTUNE_BASE_MODEL.")
        token_source = folder if (folder / "tokenizer_config.json").exists() else base
        tokenizer = AutoTokenizer.from_pretrained(token_source, use_fast=True)
        base_model = AutoModelForCausalLM.from_pretrained(base, **kwargs)
        from peft import PeftModel

        model = PeftModel.from_pretrained(base_model, folder)
    else:
        tokenizer = AutoTokenizer.from_pretrained(folder, use_fast=True)
        model = AutoModelForCausalLM.from_pretrained(folder, **kwargs)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model.config.use_cache = True
    model.eval()
    return model, tokenizer


def get_model():
    """没设置路径时返回 None，调用方改用固定话术。"""
    global _model, _tokenizer, _loaded_path
    path = model_path()
    if not path:
        return None
    with _model_lock:
        if _model is not None and _loaded_path == path:
            return _model, _tokenizer
        model, tokenizer = load_model(path)
        _model, _tokenizer = model, tokenizer
        _loaded_path = path
        return _model, _tokenizer


def generate_reply(messages: list[dict]) -> str:
    import torch

    loaded = get_model()
    if loaded is None:
        raise RuntimeError("No model is configured.")
    model, tokenizer = loaded
    prompt = tokenizer.apply_chat_template(
        clip_messages(messages), tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer(prompt, return_tensors="pt")
    device = next(model.parameters()).device
    inputs = {key: value.to(device) for key, value in inputs.items()}
    with _model_lock:
        with torch.inference_mode():
            output_ids = model.generate(
                **inputs,
                do_sample=True,
                temperature=TEMPERATURE,
                top_p=TOP_P,
                max_new_tokens=max_new_tokens(),
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
    new_tokens = output_ids[0, inputs["input_ids"].shape[-1] :]
    reply = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
    return reply or "The sky flickered. Ask me once more."


def remember(sid: str, record: dict) -> None:
    with _session_lock:
        _sessions[sid] = record
        if len(_sessions) > 200:
            oldest = min(_sessions, key=lambda key: _sessions[key]["created"])
            _sessions.pop(oldest, None)


def public_profile(profile: dict) -> dict:
    return {
        "name": profile["name"],
        "sign": profile["sign"],
        "element": profile["element"],
        "modality": profile["modality"],
        "concern": profile["concern"],
    }


@app.get("/")
def index(request: Request):
    return render_page(request)


@app.get("/health")
def health():
    path = model_path()
    return {
        "demo_mode": not bool(path),
        "model_path": path or None,
        "model_loaded": _model is not None,
    }


@app.post("/start")
def start(body: dict):
    name = clean_name(str(body.get("name", "")))
    gender = canonical(str(body.get("gender", "")), GENDERS)
    concern = canonical(str(body.get("concern", "")), CONCERNS)
    birth = parse_birth(str(body.get("birth", "")))
    if gender is None:
        raise HTTPException(status_code=400, detail="Choose a gender from the list.")
    if concern is None:
        raise HTTPException(status_code=400, detail="Choose a concern from the list.")

    year, month, day = (int(part) for part in birth.split("-"))
    chart = chart_from_date(month, day)
    profile = {
        "name": name,
        "gender": gender,
        "birth": birth,
        "concern": concern,
        "year": year,
        **chart,
    }
    messages = [
        {"role": "system", "content": session_system(profile)},
        {"role": "user", "content": opening_user(concern)},
    ]
    mode = "demo"
    try:
        if get_model() is None:
            reply = demo_opening(profile)
        else:
            mode = "model"
            reply = generate_reply(messages)
    except HTTPException:
        raise
    except Exception as exc:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"The reading failed: {exc}") from exc

    messages.append({"role": "assistant", "content": reply})
    sid = str(uuid.uuid4())
    remember(
        sid,
        {"messages": messages, "profile": profile, "created": date.today().toordinal(), "turns": 0},
    )
    return {
        "session_id": sid,
        "reply": reply,
        "mode": mode,
        "profile": public_profile(profile),
    }


@app.post("/chat")
def chat(body: dict):
    sid = str(body.get("sid", "")).strip()
    message = str(body.get("message", "")).strip()
    if not message or len(message) > 1000:
        raise HTTPException(status_code=400, detail="Enter a message of 1 to 1000 characters.")
    with _session_lock:
        session = _sessions.get(sid)
    if session is None:
        raise HTTPException(status_code=404, detail="This reading has expired. Start again.")

    session["messages"].append({"role": "user", "content": message})
    session["turns"] += 1
    mode = "demo"
    try:
        if get_model() is None:
            reply = demo_followup(session["profile"], message, session["turns"])
        else:
            mode = "model"
            reply = generate_reply(session["messages"])
    except HTTPException:
        raise
    except Exception as exc:
        session["messages"].pop()
        session["turns"] -= 1
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"The reading failed: {exc}") from exc

    session["messages"].append({"role": "assistant", "content": reply})
    session["messages"] = clip_messages(session["messages"])
    return {"reply": reply, "mode": mode}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "main:app",
        host=os.environ.get("HOST", "0.0.0.0"),
        port=int(os.environ.get("PORT", "6006")),
        reload=False,
    )
