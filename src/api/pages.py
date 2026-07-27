"""The chatbot single-page UI, served by src/api/app.py."""


def get_chatbot_html() -> str:
    return _CHATBOT_HTML


_CHATBOT_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Research Paper Q&A</title>
<style>
  :root { --bg:#0f1115; --panel:#171a21; --line:#262b36; --text:#e7e9ee; --muted:#9aa3b2; --accent:#4f8cff; }
  * { box-sizing: border-box; }
  body { margin:0; font:15px/1.5 -apple-system,Segoe UI,Roboto,sans-serif; background:var(--bg); color:var(--text); }
  header { padding:18px 24px; border-bottom:1px solid var(--line); display:flex; align-items:center; gap:16px; }
  header h1 { font-size:17px; margin:0; font-weight:600; }
  header .modes { margin-left:auto; display:flex; gap:8px; }
  .mode { padding:6px 12px; border:1px solid var(--line); border-radius:6px; background:var(--panel);
          color:var(--muted); cursor:pointer; font-size:13px; }
  .mode.active { color:#fff; border-color:var(--accent); background:#1d2740; }
  main { max-width:820px; margin:0 auto; padding:24px; }
  #log { display:flex; flex-direction:column; gap:16px; min-height:50vh; }
  .msg { padding:12px 16px; border-radius:10px; max-width:90%; white-space:pre-wrap; }
  .user { align-self:flex-end; background:#1d2740; }
  .bot { align-self:flex-start; background:var(--panel); border:1px solid var(--line); }
  .sources { margin-top:8px; font-size:12px; color:var(--muted); }
  .sources span { display:inline-block; background:#202635; padding:2px 7px; border-radius:4px; margin:2px 4px 0 0; }
  .meta { font-size:11px; color:var(--muted); margin-top:6px; }
  form { display:flex; gap:10px; margin-top:20px; position:sticky; bottom:18px; }
  input[type=text] { flex:1; padding:12px 14px; border-radius:8px; border:1px solid var(--line);
                     background:var(--panel); color:var(--text); font-size:15px; }
  button { padding:0 18px; border:0; border-radius:8px; background:var(--accent); color:#fff;
           font-weight:600; cursor:pointer; }
  button:disabled { opacity:.5; cursor:default; }
  #clear { background:transparent; border:1px solid var(--line); color:var(--muted); padding:0 14px; font-size:13px; }
  #clear:hover { border-color:var(--muted); color:var(--text); }
</style>
</head>
<body>
<header>
  <h1>Research Paper Q&A</h1>
  <div class="modes" id="modes"></div>
</header>
<main>
  <div id="log"></div>
  <form id="form">
    <input type="text" id="q" placeholder="Ask about the papers..." autocomplete="off" autofocus>
    <button id="clear" type="button">Clear</button>
    <button id="send" type="submit">Send</button>
  </form>
</main>
<script>
let sessionId = (crypto.randomUUID && crypto.randomUUID()) || String(Math.random());
let mode = "rag";
const log = document.getElementById("log");

async function loadModes() {
  const wrap = document.getElementById("modes");
  let modes = [{id:"rag",name:"RAG"},{id:"finetune",name:"Fine-tuned"},{id:"combined",name:"Combined"}];
  try { const r = await fetch("/modes"); if (r.ok) modes = await r.json(); } catch (e) {}
  wrap.innerHTML = "";
  modes.forEach(m => {
    const b = document.createElement("button");
    b.className = "mode" + (m.id === mode ? " active" : "");
    b.textContent = m.name;
    b.onclick = () => { mode = m.id; [...wrap.children].forEach(c => c.classList.remove("active")); b.classList.add("active"); };
    wrap.appendChild(b);
  });
}

function bubble(cls, text) {
  const d = document.createElement("div");
  d.className = "msg " + cls;
  d.textContent = text;
  log.appendChild(d);
  d.scrollIntoView({behavior:"smooth", block:"end"});
  return d;
}

document.getElementById("form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const input = document.getElementById("q");
  const question = input.value.trim();
  if (!question) return;
  input.value = "";
  const send = document.getElementById("send");
  send.disabled = true;
  bubble("user", question);
  const thinking = bubble("bot", "...");
  try {
    const r = await fetch("/chat", {
      method:"POST", headers:{"Content-Type":"application/json"},
      body: JSON.stringify({question, mode, session_id: sessionId})
    });
    const data = await r.json();
    if (!r.ok) { thinking.textContent = data.detail || "Something went wrong."; return; }
    thinking.textContent = data.answer;
    if (data.sources && data.sources.length) {
      const s = document.createElement("div");
      s.className = "sources";
      s.innerHTML = "Sources: " + data.sources.map(x => "<span>" + x + "</span>").join("");
      thinking.appendChild(s);
    }
    const meta = document.createElement("div");
    meta.className = "meta";
    meta.textContent = data.mode + " · " + data.latency_seconds + "s";
    thinking.appendChild(meta);
  } catch (err) {
    thinking.textContent = "Could not reach the server.";
  } finally {
    send.disabled = false;
    input.focus();
  }
});

document.getElementById("clear").addEventListener("click", () => {
  log.innerHTML = "";
  sessionId = (crypto.randomUUID && crypto.randomUUID()) || String(Math.random());
});

loadModes();
</script>
</body>
</html>"""
