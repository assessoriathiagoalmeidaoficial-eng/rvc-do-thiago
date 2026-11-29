import os
import json
import time
import uuid
import shutil
import tempfile
import subprocess
from pathlib import Path
from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
import httpx

app = FastAPI(title="RVC do Thiago Launcher")

state = {
    "status": "offline",
    "detail": "Desconectado",
    "tunnel_url": "",
    "secret": "",
    "kernel_id": "",
    "token": "",
    "last_check": 0.0,
}

RUNNER_TEMPLATE = r'''
import os, re, time, shutil, zipfile, threading, subprocess, uuid, json
from pathlib import Path
from urllib import request as urlreq

os.environ["MPLBACKEND"] = "Agg"

CALLBACK_URL = "__CALLBACK_URL__"
CALLBACK_SECRET = "__CALLBACK_SECRET__"

def report(detail, status="starting"):
    try:
        payload = json.dumps({"secret": CALLBACK_SECRET, "detail": detail, "status": status}).encode()
        req = urlreq.Request(f"{CALLBACK_URL}/api/kaggle/progress", data=payload, headers={"Content-Type": "application/json"}, method="POST")
        urlreq.urlopen(req, timeout=10)
    except Exception as e:
        print("Aviso progress:", e)

def sh(cmd, cwd=None):
    print("▶", cmd)
    env = {**os.environ, "MPLBACKEND": "Agg"}
    res = subprocess.run(cmd, shell=True, cwd=cwd, env=env, text=True, capture_output=True)
    if res.returncode != 0:
        err = (res.stderr or res.stdout or "")[-600:]
        raise RuntimeError(f"Falha em '{cmd[:45]}': {err}")

try:
    report("1/4 • Preparando sistema e baixando Applio...")
    sh("apt-get update -qq && apt-get install -y -qq ffmpeg libportaudio2 openssh-client")
    os.chdir("/tmp")
    if not Path("/tmp/Applio").exists():
        sh("git clone --depth 1 https://github.com/IAHispano/Applio.git")
    os.chdir("/tmp/Applio")

    report("2/4 • Instalando PyTorch e dependências (2 a 3 min)...")
    sh("pip install --no-cache-dir -q uv fastapi uvicorn python-multipart")
    if not Path("/tmp/Applio/.venv").exists():
        sh("python3 -m uv venv .venv --python 3.12")
    sh("python3 -m uv pip install --no-cache -q -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu128 --index-strategy unsafe-best-match --python .venv/bin/python")

    report("3/4 • Baixando modelos base (RMVPE e ContentVec)...")
    sh(".venv/bin/python core.py prerequisites --models --pretraineds-hifigan")
    sh("wget -q https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 -O /usr/local/bin/cloudflared && chmod +x /usr/local/bin/cloudflared")

    SERVER_CODE = """
import os, re, uuid, shutil, zipfile, subprocess, threading
from pathlib import Path
from typing import List
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

os.environ["MPLBACKEND"] = "Agg"

APPLIO_DIR = Path("/tmp/Applio")
PYTHON_BIN = str(APPLIO_DIR / ".venv" / "bin" / "python")
LOGS_DIR = APPLIO_DIR / "logs"
DATASETS_DIR = APPLIO_DIR / "assets" / "datasets"
TEMP_DIR = Path("/tmp/rvc_thiago")
TEMP_DIR.mkdir(parents=True, exist_ok=True)
DATASETS_DIR.mkdir(parents=True, exist_ok=True)
STOP_FLAG = Path("/tmp/rvc_stop.flag")

app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=True, allow_methods=["*"], allow_headers=["*"])

train_state = {"running": False, "status": "idle", "stage": "", "model_name": "", "logs": []}

def add_log(line):
    line = line.strip()
    if line:
        train_state["logs"].append(line)
        train_state["logs"] = train_state["logs"][-80:]

def sanitize_name(name):
    return re.sub(r"[^a-zA-Z0-9_-]", "_", name.strip()) or "modelo_voz"

def find_model_files(model_name):
    d = LOGS_DIR / model_name
    if not d.exists(): return None, None
    pths = [p for p in d.glob("*.pth") if not p.name.startswith(("G_", "D_"))]
    pth = (d / f"{model_name}.pth") if (d / f"{model_name}.pth").exists() else (max(pths, key=lambda p: p.stat().st_mtime) if pths else None)
    idxs = list(d.glob("*.index"))
    idx = (d / f"{model_name}.index") if (d / f"{model_name}.index").exists() else (max(idxs, key=lambda p: p.stat().st_mtime) if idxs else None)
    return pth, idx

def run_cmd(cmd):
    add_log("▶ " + " ".join(cmd))
    env = {**os.environ, "MPLBACKEND": "Agg"}
    p = subprocess.Popen(cmd, cwd=str(APPLIO_DIR), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    failed = False
    for line in p.stdout:
        add_log(line)
        if "Training failed for model" in line:
            failed = True
    if p.wait() != 0 or failed:
        raise RuntimeError("Falha ao executar comando (veja detalhes acima)")

def worker(model_name, dataset_dir, sr, epochs, batch):
    try:
        train_state.update({"running": True, "status": "running", "model_name": model_name, "logs": []})
        save_every = max(50, min(100, epochs // 3))
        train_state["stage"] = "1/4 • Pré-processando áudios..."
        run_cmd([PYTHON_BIN, "core.py", "preprocess", "--model-name", model_name, "--dataset-path", str(dataset_dir), "--sample-rate", str(sr), "--cpu-cores", "4"])
        shutil.rmtree(dataset_dir, ignore_errors=True)
        train_state["stage"] = "2/4 • Extraindo pitch (RMVPE)..."
        run_cmd([PYTHON_BIN, "core.py", "extract", "--model-name", model_name, "--sample-rate", str(sr), "--cpu-cores", "4", "--gpu", "0", "--f0-method", "rmvpe", "--embedder-model", "contentvec"])
        train_state["stage"] = f"3/4 • Treinando ({epochs} épocas)..."
        run_cmd([PYTHON_BIN, "core.py", "train", "--model-name", model_name, "--sample-rate", str(sr), "--gpu", "0", "--batch-size", str(batch), "--save-every-epoch", str(save_every), "--total-epoch", str(epochs), "--save-only-latest", "--pretrained"])
        pth, _ = find_model_files(model_name)
        if not pth:
            raise RuntimeError("O treinamento não gerou o arquivo .pth.")
        train_state["stage"] = "4/4 • Criando arquivo .index..."
        run_cmd([PYTHON_BIN, "core.py", "index", "--model-name", model_name, "--index-algorithm", "Auto"])
        train_state["stage"] = "Concluído!"
        train_state["status"] = "completed"
    except Exception as e:
        train_state["status"] = "error"
        train_state["stage"] = f"Erro: {e}"
        add_log(f"❌ {e}")
    finally:
        train_state["running"] = False

def resume_worker(model_name, sr, epochs, batch):
    try:
        train_state.update({"running": True, "status": "running", "model_name": model_name, "logs": []})
        save_every = max(50, min(100, epochs // 3))
        train_state["stage"] = f"♻️ Continuando treino até {epochs} épocas..."
        run_cmd([PYTHON_BIN, "core.py", "train", "--model-name", model_name, "--sample-rate", str(sr), "--gpu", "0", "--batch-size", str(batch), "--save-every-epoch", str(save_every), "--total-epoch", str(epochs), "--save-only-latest", "--pretrained"])
        pth, _ = find_model_files(model_name)
        if not pth:
            raise RuntimeError("O treinamento não gerou o arquivo .pth.")
        train_state["stage"] = "Atualizando arquivo .index..."
        run_cmd([PYTHON_BIN, "core.py", "index", "--model-name", model_name, "--index-algorithm", "Auto"])
        train_state["stage"] = "Concluído!"
        train_state["status"] = "completed"
    except Exception as e:
        train_state["status"] = "error"
        train_state["stage"] = f"Erro: {e}"
        add_log(f"❌ {e}")
    finally:
        train_state["running"] = False

@app.get("/health")
def health():
    gpu = "GPU Kaggle T4"
    try:
        out = subprocess.check_output(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True).strip().splitlines()
        if out: gpu = out[0]
    except Exception: pass
    return {"ok": True, "gpu": gpu}

@app.post("/shutdown")
def shutdown():
    STOP_FLAG.write_text("1")
    return {"ok": True}

@app.get("/models")
def list_models():
    models = []
    if LOGS_DIR.exists():
        for d in sorted(LOGS_DIR.iterdir()):
            if d.is_dir():
                pth, idx = find_model_files(d.name)
                has_gd = any(d.glob("G_*.pth")) and any(d.glob("D_*.pth"))
                if pth or has_gd:
                    models.append({
                        "name": d.name,
                        "pth": pth.name if pth else "Em treinamento",
                        "has_pth": pth is not None,
                        "has_index": idx is not None,
                        "has_checkpoint": has_gd
                    })
    return {"models": models}

@app.post("/models/upload")
async def upload_model(model_name: str = Form(...), files: List[UploadFile] = File(...)):
    safe = sanitize_name(model_name)
    td = LOGS_DIR / safe
    td.mkdir(parents=True, exist_ok=True)
    for f in files:
        fn = Path(f.filename).name
        dest = td / fn
        with open(dest, "wb") as out: shutil.copyfileobj(f.file, out)
        if fn.lower().endswith(".zip"):
            with zipfile.ZipFile(dest, "r") as zf:
                for m in zf.infolist():
                    if not m.is_dir() and m.filename.endswith((".pth", ".index")):
                        with zf.open(m) as s, open(td / Path(m.filename).name, "wb") as d: shutil.copyfileobj(s, d)
            dest.unlink()
    return {"ok": True}

@app.get("/models/{model_name}/download")
def download_model(model_name: str):
    safe = sanitize_name(model_name)
    pth, idx = find_model_files(safe)
    if not pth: raise HTTPException(404, "Não encontrado")
    zp = TEMP_DIR / f"{safe}_modelo.zip"
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.write(pth, arcname=f"{safe}.pth")
        if idx: zf.write(idx, arcname=f"{safe}.index")
    return FileResponse(zp, filename=f"{safe}_modelo.zip", media_type="application/zip")

@app.get("/models/{model_name}/download-full")
def download_full_training(model_name: str):
    safe = sanitize_name(model_name)
    model_dir = LOGS_DIR / safe
    if not model_dir.exists(): raise HTTPException(404, "Pasta do treino não encontrada.")
    zp = TEMP_DIR / f"{safe}_treino_completo.zip"
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_STORED) as zf:
        for p in model_dir.rglob("*"):
            if p.is_file():
                rel = p.relative_to(model_dir)
                if rel.parts[0] == "eval":
                    continue
                zf.write(p, arcname=str(rel))
    return FileResponse(zp, filename=f"{safe}_treino_completo.zip", media_type="application/zip")

@app.post("/train")
async def start_train(model_name: str = Form(...), epochs: int = Form(150), sample_rate: int = Form(40000), batch_size: int = Form(8), files: List[UploadFile] = File(...)):
    if train_state["running"]: raise HTTPException(409, "Treino já em andamento")
    safe = sanitize_name(model_name)
    dd = DATASETS_DIR / safe
    if dd.exists(): shutil.rmtree(dd)
    dd.mkdir(parents=True, exist_ok=True)
    for f in files:
        dest = dd / Path(f.filename).name
        with open(dest, "wb") as out: shutil.copyfileobj(f.file, out)
        if dest.name.lower().endswith(".zip"):
            with zipfile.ZipFile(dest, "r") as zf: zf.extractall(dd)
            dest.unlink()
    threading.Thread(target=worker, args=(safe, dd, sample_rate, epochs, batch_size), daemon=True).start()
    return {"ok": True}

@app.post("/train/resume")
async def resume_train(model_name: str = Form(...), epochs: int = Form(400), sample_rate: int = Form(40000), batch_size: int = Form(8), backup_zip: UploadFile = File(...)):
    if train_state["running"]: raise HTTPException(409, "Treino já em andamento")
    safe = sanitize_name(model_name)
    model_dir = LOGS_DIR / safe
    if model_dir.exists(): shutil.rmtree(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    zp = TEMP_DIR / f"resume_{uuid.uuid4().hex[:8]}.zip"
    with open(zp, "wb") as out: shutil.copyfileobj(backup_zip.file, out)
    with zipfile.ZipFile(zp, "r") as zf: zf.extractall(model_dir)
    zp.unlink(missing_ok=True)

    fl = model_dir / "filelist.txt"
    if fl.exists():
        txt = fl.read_text(encoding="utf-8", errors="ignore")
        txt = re.sub(r"/[^\s|]*/logs/[^/]+/", f"/tmp/Applio/logs/{safe}/", txt)
        fl.write_text(txt, encoding="utf-8")

    if not (any(model_dir.glob("G_*.pth")) and any(model_dir.glob("D_*.pth"))):
        raise HTTPException(400, "Esse .zip não tem os arquivos G_*.pth e D_*.pth para continuar o treino.")

    threading.Thread(target=resume_worker, args=(safe, sample_rate, epochs, batch_size), daemon=True).start()
    return {"ok": True}

@app.get("/train/status")
def train_status():
    return train_state

@app.post("/infer")
async def infer(model_name: str = Form(...), pitch: int = Form(0), index_rate: float = Form(0.75), protect: float = Form(0.33), f0_method: str = Form("rmvpe"), audio: UploadFile = File(...)):
    safe = sanitize_name(model_name)
    pth, idx = find_model_files(safe)
    if not pth: raise HTTPException(404, "Modelo não encontrado")
    jid = uuid.uuid4().hex[:10]
    in_p = TEMP_DIR / f"in_{jid}{Path(audio.filename).suffix or '.wav'}"
    out_p = TEMP_DIR / f"out_{jid}.wav"
    with open(in_p, "wb") as f: shutil.copyfileobj(audio.file, f)
    cmd = [PYTHON_BIN, "core.py", "infer", "--input-path", str(in_p), "--output-path", str(out_p), "--pth-path", str(pth), "--index-path", str(idx) if idx else "", "--pitch", str(pitch), "--index-rate", str(index_rate), "--volume-envelope", "1", "--protect", str(protect), "--f0-method", f0_method, "--embedder-model", "contentvec"]
    env = {**os.environ, "MPLBACKEND": "Agg"}
    res = subprocess.run(cmd, cwd=str(APPLIO_DIR), env=env, capture_output=True, text=True)
    if res.returncode != 0 or not out_p.exists(): raise HTTPException(500, res.stderr[-400:])
    return FileResponse(out_p, filename=f"{safe}_convertido.wav", media_type="audio/wav")
"""

    Path("/tmp/server.py").write_text(SERVER_CODE)

    report("4/4 • Abrindo túnel seguro com o App...")
    env = {**os.environ, "MPLBACKEND": "Agg"}
    api_proc = subprocess.Popen(["uvicorn", "server:app", "--host", "127.0.0.1", "--port", "8000"], cwd="/tmp", env=env)
    time.sleep(2)

    tunnel = None
    tunnel_url = None
    last_logs = []

    for attempt in range(3):
        proto_args = ["--protocol", "http2"] if attempt < 2 else []
        tunnel = subprocess.Popen(
            ["cloudflared", "tunnel", "--no-autoupdate", *proto_args, "--url", "http://127.0.0.1:8000"],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
        )
        t_start = time.time()
        for line in tunnel.stdout:
            last_logs.append(line.strip())
            last_logs = last_logs[-10:]
            m = re.search(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com", line)
            if m:
                tunnel_url = m.group(0)
                break
            if time.time() - t_start > 25:
                break
        if tunnel_url:
            break
        try:
            tunnel.terminate()
        except Exception:
            pass
        time.sleep(3)

    if not tunnel_url:
        tunnel = subprocess.Popen(
            ["ssh", "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null", "-o", "ServerAliveInterval=30", "-R", "80:127.0.0.1:8000", "nokey@localhost.run"],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
        )
        t_start = time.time()
        for line in tunnel.stdout:
            last_logs.append(line.strip())
            last_logs = last_logs[-10:]
            m = re.search(r"https://[a-zA-Z0-9-]+\.lhr\.life", line)
            if m:
                tunnel_url = m.group(0)
                break
            if time.time() - t_start > 25:
                break

    if not tunnel_url:
        raise RuntimeError("Não foi possível abrir o túnel: " + " | ".join(last_logs[-4:]))

    threading.Thread(target=lambda p: [None for _ in p.stdout], args=(tunnel,), daemon=True).start()

    payload = json.dumps({"url": tunnel_url, "secret": CALLBACK_SECRET}).encode()
    for _ in range(5):
        try:
            req = urlreq.Request(f"{CALLBACK_URL}/api/kaggle/register", data=payload, headers={"Content-Type": "application/json"}, method="POST")
            urlreq.urlopen(req, timeout=15)
            break
        except Exception:
            time.sleep(3)

    while not Path("/tmp/rvc_stop.flag").exists():
        time.sleep(5)

    tunnel.terminate()
    api_proc.terminate()
except Exception as e:
    report(f"Erro no Kaggle: {e}", status="error")
    raise
'''

class StartReq(BaseModel):
    username: str
    token: str

class RegisterReq(BaseModel):
    url: str
    secret: str

class ProgressReq(BaseModel):
    secret: str
    detail: str
    status: str = "starting"

@app.get("/", response_class=HTMLResponse)
def home():
    return Path("index.html").read_text(encoding="utf-8")

@app.post("/api/kaggle/start")
def start_kaggle(req: StartReq, request: Request):
    username = req.username.strip().lower()
    token = req.token.strip()
    if not username or not token:
        raise HTTPException(400, "Informe o usuário e o token do Kaggle.")

    render_url = os.environ.get("RENDER_EXTERNAL_URL")
    if render_url:
        callback_url = render_url.rstrip("/")
    else:
        proto = request.headers.get("x-forwarded-proto", "https")
        callback_url = f"{proto}://{request.headers.get('host')}"

    secret = uuid.uuid4().hex
    slug = "rvc-thiago-engine"
    kernel_id = f"{username}/{slug}"

    state.update({
        "status": "starting",
        "detail": "Enviando motor RVC para o Kaggle...",
        "tunnel_url": "",
        "secret": secret,
        "kernel_id": kernel_id,
        "token": token,
        "last_check": time.time(),
    })

    work_dir = Path(tempfile.mkdtemp())
    try:
        meta = {
            "id": kernel_id,
            "title": "RVC Thiago Engine",
            "code_file": "runner.py",
            "language": "python",
            "kernel_type": "script",
            "is_private": True,
            "enable_gpu": True,
            "enable_tpu": False,
            "enable_internet": True,
            "machine_shape": "NvidiaTeslaT4",
            "dataset_sources": [],
            "competition_sources": [],
            "kernel_sources": [],
            "model_sources": []
        }
        (work_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
        script = RUNNER_TEMPLATE.replace("__CALLBACK_URL__", callback_url).replace("__CALLBACK_SECRET__", secret)
        (work_dir / "runner.py").write_text(script)

        env = {**os.environ, "KAGGLE_API_TOKEN": token}
        res = subprocess.run(["kaggle", "kernels", "push", "-p", str(work_dir)], env=env, capture_output=True, text=True, timeout=45)
        if res.returncode != 0:
            msg = (res.stderr or res.stdout).strip()
            state.update({"status": "error", "detail": f"Erro no Kaggle: {msg}"})
            raise HTTPException(400, msg)

        state["detail"] = "Kaggle na fila / ligando máquina GPU T4..."
        return {"ok": True, "kernel_id": kernel_id}
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)

@app.post("/api/kaggle/progress")
def update_progress(req: ProgressReq):
    if req.secret != state["secret"]:
        raise HTTPException(403, "Segredo inválido")
    if state["status"] != "online":
        state["detail"] = req.detail
        if req.status in ("starting", "error"):
            state["status"] = req.status
    return {"ok": True}

@app.post("/api/kaggle/register")
def register_tunnel(req: RegisterReq):
    if req.secret != state["secret"]:
        raise HTTPException(403, "Segredo inválido")
    state["tunnel_url"] = req.url.rstrip("/")
    state["status"] = "online"
    state["detail"] = "Conectado ao Kaggle GPU!"
    return {"ok": True}

@app.get("/api/kaggle/status")
async def get_status():
    if state["tunnel_url"]:
        try:
            async with httpx.AsyncClient(timeout=5) as client:
                r = await client.get(f"{state['tunnel_url']}/health")
                if r.status_code == 200:
                    data = r.json()
                    return {
                        "status": "online",
                        "detail": f"Online • {data.get('gpu', 'GPU Kaggle')}",
                        "tunnel_url": state["tunnel_url"]
                    }
        except Exception:
            state.update({"status": "offline", "detail": "Sessão Kaggle encerrada.", "tunnel_url": ""})
    elif state["status"] == "starting" and state["token"] and (time.time() - state["last_check"] > 15):
        state["last_check"] = time.time()
        try:
            env = {**os.environ, "KAGGLE_API_TOKEN": state["token"]}
            r = subprocess.run(["kaggle", "kernels", "status", state["kernel_id"]], env=env, capture_output=True, text=True, timeout=10)
            out = (r.stdout or "").lower()
            if "error" in out or "complete" in out or "cancel" in out:
                state["status"] = "error"
                state["detail"] = "Sessão Kaggle encerrada/cancelada. Toque em Ligar novamente."
        except Exception:
            pass
    return {"status": state["status"], "detail": state["detail"], "tunnel_url": state["tunnel_url"]}

@app.post("/api/kaggle/stop")
async def stop_kaggle():
    if state["tunnel_url"]:
        try:
            async with httpx.AsyncClient(timeout=5) as client:
                await client.post(f"{state['tunnel_url']}/shutdown")
        except Exception:
            pass
    state.update({"status": "offline", "detail": "Desligado pelo usuário", "tunnel_url": ""})
    return {"ok": True}
