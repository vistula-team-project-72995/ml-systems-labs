import io, json, threading, time, webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import numpy as np, onnxruntime as ort
from PIL import Image, ImageOps

ROOT = Path("project")
CLASSES = json.loads((ROOT / "splits/splits.json").read_text())["classes"]
M = json.loads((ROOT / "results/metrics.json").read_text())
B = M["budget_checks"]
ACC = M[B["best_deployable_variant"]]["acc_mean"] * 100
STATS = f"{B['size_mb']:.2f} MB INT8 ONNX · {B['latency_1t_median_ms']:.2f} ms CPU (1t p50) · {ACC:.2f}% 5-fold CV acc"

SESS = ort.InferenceSession(str(ROOT / "models/final_student_mobilenetv2_int8.onnx"), providers=["CPUExecutionProvider"])
INP = SESS.get_inputs()[0].name
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
PLOTS = {"ablation_metrics.png", "confusion_matrices.png", "budget_tradeoff.png", "latency_comparison.png", "class_distribution.png"}

HTML = """<!doctype html><html><head><meta charset="utf-8"><title>Azerbaijani Dish Classifier</title>
<style>
body{font-family:system-ui,sans-serif;max-width:860px;margin:28px auto;padding:0 16px;background:#f8fafc;color:#0f172a}
.card{background:#fff;border-radius:12px;padding:20px;box-shadow:0 1px 6px rgba(0,0,0,.08);margin-bottom:20px}
h1{margin:0 0 6px;font-size:24px}.sub{color:#475569;margin:0 0 16px;font-size:14px}
#prev{max-width:280px;max-height:280px;border-radius:8px;margin-top:12px;display:none}
.bar{display:grid;grid-template-columns:90px 1fr 52px;gap:8px;align-items:center;margin:6px 0;font-size:14px}
.bar div{background:#e2e8f0;border-radius:6px;height:14px;overflow:hidden}.bar i{display:block;height:100%;background:#2563eb}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:12px}.grid img{width:100%;border-radius:8px;border:1px solid #e2e8f0}
</style></head><body>
<div class="card"><h1>Azerbaijani Dish Classifier</h1><p class="sub">__STATS__</p>
<input type="file" id="f" accept="image/*"><br><img id="prev"><div id="res" style="margin-top:12px"></div></div>
<div class="card"><h2 style="margin:0 0 12px;font-size:18px">Evaluation Charts</h2><div class="grid">
<img src="/results/ablation_metrics.png"><img src="/results/budget_tradeoff.png">
<img src="/results/confusion_matrices.png"><img src="/results/latency_comparison.png"></div></div>
<script>
const inp=document.getElementById('f'),img=document.getElementById('prev'),res=document.getElementById('res');
inp.onchange=async()=>{
  const file=inp.files[0];if(!file)return;
  img.src=URL.createObjectURL(file);img.style.display='block';res.textContent='Running INT8 model...';
  const r=await fetch('/predict',{method:'POST',body:file}),d=await r.json();
  if(!r.ok){res.textContent='Error: '+d.error;return;}
  res.innerHTML='<h3>Prediction: '+d.top.toUpperCase()+' <small style="color:#64748b">('+d.ms+' ms)</small></h3>'+
    d.scores.map(s=>'<div class="bar"><span>'+s.label+'</span><div><i style="width:'+s.prob+'%"></i></div><b>'+s.prob.toFixed(1)+'%</b></div>').join('');
};
</script></body></html>""".replace("__STATS__", STATS)

def predict(raw: bytes) -> dict:
    im = ImageOps.exif_transpose(Image.open(io.BytesIO(raw))).convert("RGB")
    w, h = im.size
    nw, nh = (256, round(256 * h / w)) if w < h else (round(256 * w / h), 256)
    im = im.resize((nw, nh), Image.Resampling.BILINEAR)
    l, t = (nw - 224) // 2, (nh - 224) // 2
    arr = (np.asarray(im.crop((l, t, l + 224, t + 224)), dtype=np.float32) / 255.0 - MEAN) / STD
    x = np.transpose(arr, (2, 0, 1))[None, ...]
    t0 = time.perf_counter()
    logits = SESS.run(None, {INP: x})[0][0]
    ms = (time.perf_counter() - t0) * 1000
    probs = np.exp(logits - np.max(logits)); probs /= probs.sum()
    order = np.argsort(probs)[::-1]
    return {"top": CLASSES[int(order[0])], "ms": round(ms, 2),
            "scores": [{"label": CLASSES[int(i)], "prob": round(float(probs[i]) * 100, 1)} for i in order]}

class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def _send(self, code, data, ctype):
        self.send_response(code); self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data))); self.end_headers(); self.wfile.write(data)
    def do_GET(self):
        if self.path in ("/", "/index.html"): return self._send(200, HTML.encode(), "text/html; charset=utf-8")
        if self.path.startswith("/results/"):
            p = ROOT / "results" / Path(self.path).name
            if p.name in PLOTS and p.exists(): return self._send(200, p.read_bytes(), "image/png")
        self._send(404, b"Not found", "text/plain")
    def do_POST(self):
        if self.path != "/predict": return self._send(404, b"Not found", "text/plain")
        try:
            body = self.rfile.read(int(self.headers.get("Content-Length", "0")))
            self._send(200, json.dumps(predict(body)).encode(), "application/json")
        except Exception as e:
            self._send(400, json.dumps({"error": str(e)}).encode(), "application/json")

class Srv(ThreadingHTTPServer): allow_reuse_address = True

print("Demo running at http://127.0.0.1:7860  (Ctrl+C to stop)")
threading.Timer(0.5, lambda: webbrowser.open("http://127.0.0.1:7860")).start()
Srv(("127.0.0.1", 7860), H).serve_forever()
