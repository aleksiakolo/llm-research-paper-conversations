"""
src/api/pages.py
================
Server-rendered HTML for the Visentia demo surface: a shared top nav, the
Ophthalmology Assistant chatbot, and the Prior Authorization workflow.

Why this exists:
    The FastAPI backend (src/api/app.py) needs to hand the browser complete,
    self-contained pages. Visentia ships as an on-device, PHI-safe app, so the
    frontend must run *fully offline* — no CDN, no Google Fonts, no framework
    bundle. Every page is therefore a single HTML string built from vanilla
    HTML + CSS + JS with the brand palette inlined as CSS custom properties.

    Keeping the markup here (rather than in template files) means there is one
    importable place per page, the routes in app.py stay thin, and the import
    check the build runs (`from src.api.pages import ...`) is enough to catch a
    syntax slip before the server ever boots.

Design notes:
    - get_nav_html(active) renders the fixed 58px top bar shared by both pages;
      each page calls it with its own active key so the correct link is
      underlined. Pages reserve space with body{padding-top:58px}.
    - The brand palette lives in a single :root block emitted by _brand_css()
      so the two pages stay visually identical and the colours match the
      official Visentia spec exactly.
    - All network calls use fetch/async-await against the documented JSON
      contracts. User- and model-supplied strings are written with textContent
      (never innerHTML) so retrieved chunks and letters cannot inject markup.
"""


def _brand_css() -> str:
    """Return the shared :root palette + base resets used by every page.

    Centralising the palette here guarantees the chatbot and prior-auth pages
    render with identical, spec-exact Visentia colours and typography stacks.
    No external font is referenced — only system / Georgia fallbacks — so the
    page renders the same with or without network access.
    """
    return """
  :root {
    --ink:    #0A1628;
    --navy:   #1B2E4B;
    --blue:   #0040C1;
    --teal:   #1D9E75;
    --amber:  #EF9F27;
    --red:    #D85A30;
    --gray:   #4B5563;
    --light:  #F5F7FA;
    --border: #E5E7EB;
    --white:  #FFFFFF;
    --serif:  'Instrument Serif', Georgia, 'Times New Roman', serif;
    --sans:   system-ui, -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;
  }
  * { box-sizing: border-box; }
  html, body { margin: 0; }
  body {
    font-family: var(--sans);
    background: var(--light);
    color: var(--ink);
    padding-top: 58px;
  }
  h1, h2, h3 { font-family: var(--serif); font-weight: 400; }
  a { color: var(--blue); text-decoration: none; }
  :focus-visible { outline: 2px solid var(--blue); outline-offset: 2px; }
  button { font-family: var(--sans); }

  /* ---------- Shared top navigation ---------- */
  .v-nav {
    position: fixed; top: 0; left: 0; right: 0; height: 58px; z-index: 100;
    background: var(--ink); color: var(--white);
    display: flex; align-items: center; justify-content: space-between;
    padding: 0 22px;
  }
  .v-nav .v-brand { display: flex; align-items: center; gap: 9px; }
  .v-nav .v-brand .dot {
    width: 9px; height: 9px; border-radius: 50%; background: var(--teal);
    display: inline-block;
  }
  .v-nav .v-brand .name {
    color: var(--white); font-weight: 600; font-size: 17px; letter-spacing: 0.2px;
  }
  .v-nav .v-center { display: flex; gap: 28px; }
  .v-nav .v-center a {
    color: rgba(255,255,255,0.72); font-size: 14px; font-weight: 500;
    padding: 19px 2px 17px; border-bottom: 2px solid transparent;
  }
  .v-nav .v-center a:hover { color: var(--white); }
  .v-nav .v-center a.active {
    color: var(--white);
    border-bottom: 2px solid var(--teal);
    box-shadow: inset 0 -1px 0 var(--blue);
  }
  .v-nav .v-badge {
    border: 1px solid var(--teal); color: var(--teal);
    font-size: 11px; font-weight: 600; letter-spacing: 0.3px;
    padding: 5px 11px; border-radius: 999px; white-space: nowrap;
  }
"""


def get_nav_html(active: str) -> str:
    """Return the shared fixed top-nav bar HTML, marking the active section.

    Args:
        active: Which section to underline — "chatbot" or "prior-auth".

    Both pages embed this at the top of <body>. The matching centre link gets
    the teal/blue active underline; the right pill advertises the on-device
    model. The bar is 58px tall on the brand deep-navy (--ink) background.
    """
    chat_active = "active" if active == "chatbot" else ""
    auth_active = "active" if active == "prior-auth" else ""
    return f"""<nav class="v-nav">
  <div class="v-brand">
    <span class="dot"></span>
    <span class="name">Visentia</span>
  </div>
  <div class="v-center">
    <a href="/chatbot" class="{chat_active}">Ophthalmology Assistant</a>
    <a href="/prior-auth" class="{auth_active}">Prior Authorization</a>
  </div>
  <div class="v-badge">Powered by Llama 3.2</div>
</nav>"""


def get_chatbot_html() -> str:
    """Return the complete Ophthalmology Assistant page (GET /chatbot).

    A two-column chat surface: a 60% conversation column on the left and a 40%
    collapsible retrieved-context panel on the right. RAG / Fine-tuned /
    Combined mode tabs sit under the header, five suggestion chips seed the
    input, and every /chat request carries a per-load crypto.randomUUID session
    id. All model and chunk text is rendered with textContent for safety.
    """
    nav = get_nav_html("chatbot")
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Visentia — Ophthalmology Assistant</title>
<style>
{_brand_css()}
  .wrap {{ max-width: 1180px; margin: 0 auto; padding: 22px; }}

  .head {{
    display: flex; align-items: center; justify-content: space-between;
    gap: 16px; margin-bottom: 14px;
  }}
  .head .titles {{ display: flex; align-items: center; gap: 12px; }}
  .head h1 {{ font-size: 30px; margin: 0; color: var(--ink); }}
  .head .kb-badge {{
    background: var(--light); border: 1px solid var(--border); color: var(--gray);
    font-size: 11px; font-weight: 600; padding: 5px 10px; border-radius: 999px;
  }}
  .btn-clear {{
    border: 1px solid var(--border); background: var(--white); color: var(--gray);
    font-size: 13px; padding: 8px 14px; border-radius: 8px; cursor: pointer;
  }}
  .btn-clear:hover {{ border-color: var(--red); color: var(--red); }}

  .tabs {{ display: flex; gap: 26px; border-bottom: 1px solid var(--border); margin-bottom: 18px; }}
  .tab {{
    background: none; border: none; cursor: pointer; font-size: 14px; font-weight: 600;
    color: var(--gray); padding: 10px 2px; border-bottom: 2px solid transparent;
  }}
  .tab:hover {{ color: var(--ink); }}
  .tab.active {{ color: var(--blue); border-bottom: 2px solid var(--teal); }}

  .cols {{ display: flex; gap: 18px; align-items: stretch; }}
  .col-chat {{ flex: 0 0 60%; max-width: 60%; }}
  .col-ctx  {{ flex: 1 1 40%; }}

  .card {{
    background: var(--white); border: 1px solid var(--border); border-radius: 10px;
  }}

  .messages {{
    height: 60vh; min-height: 420px; overflow-y: auto; padding: 20px;
    display: flex; flex-direction: column; gap: 14px;
  }}
  .empty {{
    margin: auto; text-align: center; color: var(--gray); font-size: 14px; max-width: 340px;
    line-height: 1.5;
  }}
  .msg {{ max-width: 82%; }}
  .msg .bubble {{
    padding: 11px 15px; border-radius: 12px; font-size: 14px; line-height: 1.5;
    white-space: pre-wrap; word-wrap: break-word;
  }}
  .msg .meta {{ font-size: 11px; color: var(--gray); margin-top: 5px; }}
  .msg.user {{ align-self: flex-end; }}
  .msg.user .meta {{ text-align: right; }}
  .msg.user .bubble {{ background: var(--navy); color: var(--white); border-bottom-right-radius: 4px; }}
  .msg.assistant {{ align-self: flex-start; }}
  .msg.assistant .bubble {{
    background: var(--light); color: var(--ink);
    border: 1px solid var(--border); border-bottom-left-radius: 4px;
  }}
  .msg.error .bubble {{
    background: #fff4f1; color: var(--red); border: 1px solid var(--red);
  }}

  .typing .bubble {{ display: inline-flex; gap: 5px; align-items: center; }}
  .typing .dot {{
    width: 7px; height: 7px; border-radius: 50%; background: var(--gray);
    opacity: 0.4; animation: vblink 1.2s infinite both;
  }}
  .typing .dot:nth-child(2) {{ animation-delay: 0.2s; }}
  .typing .dot:nth-child(3) {{ animation-delay: 0.4s; }}
  @keyframes vblink {{ 0%,80%,100% {{ opacity: 0.3; }} 40% {{ opacity: 1; }} }}

  .chips {{ display: flex; flex-wrap: wrap; gap: 8px; padding: 12px 16px 0; }}
  .chip {{
    border: 1px solid var(--border); background: var(--white); color: var(--gray);
    font-size: 12px; padding: 7px 11px; border-radius: 999px; cursor: pointer;
    line-height: 1.2;
  }}
  .chip:hover {{ border-color: var(--teal); color: var(--ink); }}

  .input-row {{ display: flex; gap: 10px; padding: 14px 16px; border-top: 1px solid var(--border); }}
  #question {{
    flex: 1; padding: 11px 14px; font-size: 14px; font-family: inherit;
    border: 1px solid var(--border); border-radius: 8px;
  }}
  #question:focus {{ outline: none; border-color: var(--blue); }}
  #ask {{
    padding: 11px 22px; font-size: 14px; font-weight: 600; border: none;
    border-radius: 8px; background: var(--teal); color: var(--white); cursor: pointer;
  }}
  #ask:hover:not(:disabled) {{ filter: brightness(0.94); }}
  #ask:disabled {{ opacity: 0.55; cursor: not-allowed; }}

  /* ---------- Retrieved-context panel ---------- */
  .ctx-head {{
    display: flex; align-items: center; justify-content: space-between;
    padding: 14px 16px; cursor: pointer; user-select: none;
  }}
  .ctx-head h2 {{ font-size: 15px; margin: 0; color: var(--ink); }}
  .ctx-head .count {{
    font-size: 11px; font-weight: 600; color: var(--blue);
    background: var(--light); border: 1px solid var(--border);
    padding: 3px 9px; border-radius: 999px;
  }}
  .ctx-head .caret {{ color: var(--gray); font-size: 12px; margin-left: 8px; }}
  .ctx-body {{ padding: 0 16px 16px; }}
  .ctx-body.collapsed {{ display: none; }}
  .ctx-empty {{ font-size: 13px; color: var(--gray); }}
  .chunk {{
    background: var(--light); border: 1px solid var(--border); border-radius: 8px;
    padding: 11px 13px; margin-bottom: 10px;
  }}
  .chunk .src {{ font-size: 12px; font-weight: 600; color: var(--navy); }}
  .chunk .score {{
    float: right; font-size: 11px; color: var(--teal); font-weight: 600;
  }}
  .chunk .txt {{ font-size: 12px; color: var(--gray); margin-top: 6px; line-height: 1.45; }}

  @media (max-width: 880px) {{
    .cols {{ flex-direction: column; }}
    .col-chat, .col-ctx {{ flex: 1 1 auto; max-width: 100%; }}
  }}
</style>
</head>
<body>
{nav}
<div class="wrap">

  <div class="head">
    <div class="titles">
      <h1>Ophthalmology Assistant</h1>
      <span class="kb-badge">Ophthalmology KB</span>
    </div>
    <button class="btn-clear" id="clearBtn" onclick="clearConversation()">Clear conversation</button>
  </div>

  <div class="tabs" id="tabs">
    <button class="tab active" data-mode="rag" onclick="setMode('rag')">RAG</button>
    <button class="tab" data-mode="finetune" onclick="setMode('finetune')">Fine-tuned</button>
    <button class="tab" data-mode="combined" onclick="setMode('combined')">Combined</button>
  </div>

  <div class="cols">
    <!-- LEFT: chat -->
    <section class="col-chat card">
      <div class="messages" id="messages">
        <div class="empty" id="emptyState">
          Ask an ophthalmology question to begin. Switch modes above to compare
          retrieval, the fine-tuned model, and the combined pipeline.
        </div>
      </div>
      <div class="chips" id="chips"></div>
      <div class="input-row">
        <input id="question" type="text" placeholder="Ask an ophthalmology question..."
               onkeydown="if(event.key==='Enter')sendMessage()" />
        <button id="ask" onclick="sendMessage()">Send</button>
      </div>
    </section>

    <!-- RIGHT: retrieved context -->
    <aside class="col-ctx card">
      <div class="ctx-head" onclick="toggleCtx()">
        <h2>Retrieved Context</h2>
        <span>
          <span class="count" id="ctxCount">0 chunks</span>
          <span class="caret" id="ctxCaret">&#9654;</span>
        </span>
      </div>
      <div class="ctx-body collapsed" id="ctxBody">
        <div class="ctx-empty" id="ctxEmpty">No context retrieved yet.</div>
      </div>
    </aside>
  </div>

</div>

<script>
  // ---- Session: a fresh id per page load, sent with every /chat request ----
  let SESSION_ID = crypto.randomUUID();

  let currentMode = "rag";
  const MODE_NAMES = {{ rag: "RAG", finetune: "Fine-tuned", combined: "Combined" }};

  const CHIPS = [
    "What is wet AMD and how is it treated?",
    "What OCT findings indicate need for injection?",
    "How does treat and extend protocol work?",
    "What are Medicare's criteria for Eylea?",
    "What is the fastest Formula 1 car?"
  ];

  // ---- Chips: clicking fills the input and submits ----
  function renderChips() {{
    const box = document.getElementById("chips");
    box.innerHTML = "";
    CHIPS.forEach(function (text) {{
      const b = document.createElement("button");
      b.className = "chip";
      b.type = "button";
      b.textContent = text;
      b.addEventListener("click", function () {{
        document.getElementById("question").value = text;
        sendMessage();
      }});
      box.appendChild(b);
    }});
  }}

  function setMode(mode) {{
    currentMode = mode;
    document.querySelectorAll(".tab").forEach(function (t) {{
      t.classList.toggle("active", t.dataset.mode === mode);
    }});
  }}

  // ---- Collapsible context panel ----
  let ctxOpen = false;
  function toggleCtx() {{
    ctxOpen = !ctxOpen;
    document.getElementById("ctxBody").classList.toggle("collapsed", !ctxOpen);
    document.getElementById("ctxCaret").innerHTML = ctxOpen ? "&#9660;" : "&#9654;";
  }}

  function clearConversation() {{
    SESSION_ID = crypto.randomUUID();
    const messages = document.getElementById("messages");
    messages.innerHTML = '<div class="empty" id="emptyState">' +
      'Conversation cleared. Ask an ophthalmology question to begin.</div>';
    document.getElementById("ctxCount").textContent = "0 chunks";
    const body = document.getElementById("ctxBody");
    body.innerHTML = '<div class="ctx-empty" id="ctxEmpty">No context retrieved yet.</div>';
  }}

  function addMessage(text, role, meta) {{
    const empty = document.getElementById("emptyState");
    if (empty) empty.remove();

    const wrap = document.createElement("div");
    wrap.className = "msg " + role;

    const bubble = document.createElement("div");
    bubble.className = "bubble";
    bubble.textContent = text;          // textContent: never inject markup
    wrap.appendChild(bubble);

    if (meta) {{
      const m = document.createElement("div");
      m.className = "meta";
      m.textContent = meta;
      wrap.appendChild(m);
    }}

    const messages = document.getElementById("messages");
    messages.appendChild(wrap);
    messages.scrollTop = messages.scrollHeight;
    return wrap;
  }}

  // ---- Animated three-dot typing bubble ----
  function addTyping() {{
    const empty = document.getElementById("emptyState");
    if (empty) empty.remove();
    const wrap = document.createElement("div");
    wrap.className = "msg assistant typing";
    wrap.innerHTML =
      '<div class="bubble"><span class="dot"></span><span class="dot"></span>' +
      '<span class="dot"></span></div>';
    const messages = document.getElementById("messages");
    messages.appendChild(wrap);
    messages.scrollTop = messages.scrollHeight;
    return wrap;
  }}

  function renderChunks(chunks) {{
    const count = document.getElementById("ctxCount");
    const body = document.getElementById("ctxBody");
    const n = chunks ? chunks.length : 0;
    count.textContent = n + (n === 1 ? " chunk" : " chunks");

    body.innerHTML = "";
    if (!n) {{
      const e = document.createElement("div");
      e.className = "ctx-empty";
      e.textContent = "No context retrieved.";
      body.appendChild(e);
      return;
    }}
    chunks.forEach(function (c) {{
      const card = document.createElement("div");
      card.className = "chunk";

      const src = document.createElement("div");
      src.className = "src";
      src.textContent = c.source || "Unknown source";

      if (c.score !== undefined && c.score !== null) {{
        const sc = document.createElement("span");
        sc.className = "score";
        sc.textContent = "score " + Number(c.score).toFixed(3);
        src.appendChild(sc);
      }}

      const txt = document.createElement("div");
      txt.className = "txt";
      txt.textContent = c.text || "";

      card.appendChild(src);
      card.appendChild(txt);
      body.appendChild(card);
    }});
  }}

  async function sendMessage() {{
    const input = document.getElementById("question");
    const btn = document.getElementById("ask");
    const question = input.value.trim();
    if (!question) return;

    addMessage(question, "user", null);
    input.value = "";
    btn.disabled = true;
    const typing = addTyping();

    try {{
      const resp = await fetch("/chat", {{
        method: "POST",
        headers: {{ "Content-Type": "application/json" }},
        body: JSON.stringify({{
          question: question,
          mode: currentMode,
          knowledge_base: "ophthalmology",
          session_id: SESSION_ID
        }})
      }});

      const data = await resp.json();
      typing.remove();

      if (!resp.ok) {{
        const msg = (data && data.detail) ? data.detail
          : ("Request failed (" + resp.status + ").");
        addMessage(msg, "error", "error");
        return;
      }}

      const latency = (data.latency_seconds != null)
        ? Number(data.latency_seconds).toFixed(2) + "s" : "";
      const meta = (MODE_NAMES[data.mode] || data.mode) +
        (latency ? "  ·  " + latency : "");
      addMessage(data.answer, "assistant", meta);
      renderChunks(data.retrieved_chunks);
    }} catch (err) {{
      typing.remove();
      addMessage("Network error: " + err.message, "error", "error");
    }} finally {{
      btn.disabled = false;
      input.focus();
    }}
  }}

  renderChips();
</script>
</body>
</html>"""


def get_prior_auth_html() -> str:
    """Return the complete Prior Authorization workflow page (GET /prior-auth).

    A two-step flow. Step 1 lists patients in a filterable table, computes a
    client-side status badge, and shows a selected-patient card plus a bounded
    injection-date picker. Step 2 appears after generation: a readable,
    editable letter on the left and a colour-coded approval assessment with a
    criteria checklist on the right, ending in PDF download / request-changes
    actions. All patient and letter text is rendered with textContent.
    """
    nav = get_nav_html("prior-auth")
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Visentia — Prior Authorization</title>
<style>
{_brand_css()}
  .wrap {{ max-width: 1180px; margin: 0 auto; padding: 22px; }}

  .page-head h1 {{ font-size: 30px; margin: 0 0 4px; color: var(--ink); }}
  .page-head p {{ color: var(--gray); margin: 0 0 18px; font-size: 14px; }}

  /* ---------- Step indicator ---------- */
  .steps {{ display: flex; gap: 14px; margin-bottom: 20px; }}
  .step {{
    display: flex; align-items: center; gap: 9px; font-size: 13px; font-weight: 600;
    color: var(--gray); background: var(--white); border: 1px solid var(--border);
    padding: 9px 16px; border-radius: 999px;
  }}
  .step .num {{
    width: 22px; height: 22px; border-radius: 50%; background: var(--border);
    color: var(--gray); display: inline-flex; align-items: center; justify-content: center;
    font-size: 12px;
  }}
  .step.active {{ color: var(--ink); border-color: var(--blue); }}
  .step.active .num {{ background: var(--blue); color: var(--white); }}

  .card {{
    background: var(--white); border: 1px solid var(--border); border-radius: 10px;
    padding: 18px;
  }}
  h2.sec {{ font-size: 19px; margin: 0 0 14px; color: var(--ink); }}

  /* ---------- Search + table ---------- */
  #patientSearch {{
    width: 100%; padding: 11px 14px; font-size: 14px; font-family: inherit;
    border: 1px solid var(--border); border-radius: 8px; margin-bottom: 14px;
  }}
  #patientSearch:focus {{ outline: none; border-color: var(--blue); }}

  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  thead th {{
    text-align: left; color: var(--gray); font-weight: 600; font-size: 11px;
    text-transform: uppercase; letter-spacing: 0.04em;
    padding: 9px 10px; border-bottom: 1px solid var(--border);
  }}
  tbody td {{ padding: 11px 10px; border-bottom: 1px solid var(--border); color: var(--ink); }}
  tbody tr {{ cursor: pointer; border-left: 3px solid transparent; }}
  tbody tr:hover {{ background: var(--light); }}
  tbody tr.selected {{ background: var(--light); border-left: 3px solid var(--navy); }}

  .badge {{
    display: inline-block; font-size: 11px; font-weight: 600;
    padding: 4px 10px; border-radius: 999px;
  }}
  .badge.blue  {{ color: var(--blue);  background: rgba(0,64,193,0.10); }}
  .badge.teal  {{ color: var(--teal);  background: rgba(29,158,117,0.12); }}
  .badge.amber {{ color: #9a6209;      background: rgba(239,159,39,0.16); }}
  .badge.red   {{ color: var(--red);   background: rgba(216,90,48,0.12); }}
  .badge.green {{ color: var(--teal);  background: rgba(29,158,117,0.12); }}

  /* ---------- Selected patient card ---------- */
  .selected-card {{ display: flex; gap: 18px; margin-top: 18px; }}
  .selected-card .demo {{ flex: 1; }}
  .selected-card .demo .pname {{ font-family: var(--serif); font-size: 22px; color: var(--ink); }}
  .kv {{ display: flex; gap: 8px; font-size: 13px; padding: 5px 0; }}
  .kv .k {{ color: var(--gray); min-width: 150px; }}
  .kv .v {{ color: var(--ink); }}
  .fhir-ref {{
    align-self: flex-start; background: var(--light); border: 1px solid var(--border);
    color: var(--gray); font-size: 11px; font-weight: 600; padding: 7px 12px;
    border-radius: 8px; white-space: nowrap;
  }}

  /* ---------- Date picker + generate ---------- */
  .datebar {{ margin-top: 18px; }}
  .datebar label {{ display: block; font-size: 13px; font-weight: 600; color: var(--ink); margin-bottom: 6px; }}
  #injectionDate {{
    padding: 10px 12px; font-size: 14px; font-family: inherit;
    border: 1px solid var(--border); border-radius: 8px;
  }}
  #injectionDate:focus {{ outline: none; border-color: var(--blue); }}
  #weeksOut {{ margin-left: 12px; font-size: 13px; color: var(--gray); }}

  .btn-navy {{
    display: block; width: 100%; margin-top: 18px; padding: 13px;
    font-size: 15px; font-weight: 600; border: none; border-radius: 8px;
    background: var(--navy); color: var(--white); cursor: pointer;
  }}
  .btn-navy:hover:not(:disabled) {{ filter: brightness(1.12); }}
  .btn-navy:disabled {{ opacity: 0.5; cursor: not-allowed; }}

  /* ---------- Step 2 ---------- */
  #step2 {{ margin-top: 26px; }}
  #step2.hidden {{ display: none; }}
  .cols {{ display: flex; gap: 18px; align-items: flex-start; }}
  .col-letter {{ flex: 0 0 58%; max-width: 58%; }}
  .col-assess {{ flex: 1 1 42%; }}

  .letter-head {{ display: flex; align-items: center; justify-content: space-between; margin-bottom: 12px; }}
  .letter-head h2 {{ font-size: 19px; margin: 0; color: var(--ink); }}
  .btn-edit {{
    border: 1px solid var(--border); background: var(--white); color: var(--gray);
    font-size: 13px; padding: 7px 14px; border-radius: 8px; cursor: pointer;
  }}
  .btn-edit:hover {{ border-color: var(--blue); color: var(--blue); }}
  .letter-body p {{ font-size: 14px; line-height: 1.6; color: var(--ink); margin: 0 0 12px; }}
  #letterEdit {{
    width: 100%; min-height: 360px; font-family: inherit; font-size: 14px;
    line-height: 1.6; padding: 12px; border: 1px solid var(--border); border-radius: 8px;
  }}
  #letterEdit:focus {{ outline: none; border-color: var(--blue); }}

  .approval {{
    font-size: 14px; font-weight: 700; padding: 10px 14px; border-radius: 8px;
    margin-bottom: 16px; text-align: center;
  }}
  .approval.green {{ color: var(--teal);  background: rgba(29,158,117,0.12); border: 1px solid var(--teal); }}
  .approval.amber {{ color: #9a6209;      background: rgba(239,159,39,0.16); border: 1px solid var(--amber); }}
  .approval.red   {{ color: var(--red);   background: rgba(216,90,48,0.12); border: 1px solid var(--red); }}

  .check {{ display: flex; gap: 11px; padding: 11px 0; border-bottom: 1px solid var(--border); }}
  .check .icon {{ font-size: 15px; line-height: 1.3; }}
  .check .icon.met  {{ color: var(--teal); }}
  .check .icon.warn {{ color: var(--amber); }}
  .check .icon.fail {{ color: var(--red); }}
  .check .crit {{ font-size: 13px; font-weight: 600; color: var(--ink); }}
  .check .note {{ font-size: 12px; color: var(--gray); margin-top: 3px; line-height: 1.4; }}

  .assess-footer {{ font-size: 11px; color: var(--gray); margin-top: 14px; }}
  .assess-actions {{ display: flex; gap: 10px; margin-top: 18px; }}
  .btn-teal {{
    flex: 1; padding: 12px; font-size: 14px; font-weight: 600; border: none;
    border-radius: 8px; background: var(--teal); color: var(--white); cursor: pointer;
  }}
  .btn-teal:hover {{ filter: brightness(0.94); }}
  .btn-outline {{
    flex: 1; padding: 12px; font-size: 14px; font-weight: 600;
    border: 1px solid var(--border); border-radius: 8px;
    background: var(--white); color: var(--gray); cursor: pointer;
  }}
  .btn-outline:hover {{ border-color: var(--blue); color: var(--blue); }}

  .notice {{ font-size: 13px; color: var(--gray); padding: 10px 0; }}

  @media (max-width: 880px) {{
    .cols, .selected-card {{ flex-direction: column; }}
    .col-letter, .col-assess {{ flex: 1 1 auto; max-width: 100%; }}
  }}
</style>
</head>
<body>
{nav}
<div class="wrap">

  <div class="page-head">
    <h1>Prior Authorization</h1>
    <p>Generate payer-ready prior authorization requests from the patient's FHIR record.</p>
  </div>

  <div class="steps" id="steps">
    <div class="step active" id="stepInd1"><span class="num">1</span> Step 1 — Select Patient</div>
    <div class="step" id="stepInd2"><span class="num">2</span> Step 2 — Review &amp; Generate</div>
  </div>

  <!-- STEP 1 -->
  <section class="card" id="step1">
    <h2 class="sec">Select Patient</h2>
    <input id="patientSearch" type="text" placeholder="Search patients by name..."
           oninput="filterPatients()" />
    <table>
      <thead>
        <tr>
          <th>Name</th><th>DOB</th><th>Diagnosis</th><th>Payer</th>
          <th>Last Injection</th><th>Injections</th><th>Status</th>
        </tr>
      </thead>
      <tbody id="patientRows">
        <tr><td colspan="7" class="notice">Loading patients...</td></tr>
      </tbody>
    </table>

    <div id="selectedCard"></div>

    <div class="datebar" id="dateBar" style="display:none;">
      <label for="injectionDate">Requested Injection Date</label>
      <input id="injectionDate" type="date" onchange="updateWeeks()" />
      <span id="weeksOut"></span>
    </div>

    <button class="btn-navy" id="generateBtn" disabled onclick="generate()">
      Generate Prior Authorization Request
    </button>
  </section>

  <!-- STEP 2 -->
  <section id="step2" class="hidden">
    <div class="cols">
      <!-- LEFT: letter -->
      <div class="col-letter card">
        <div class="letter-head">
          <h2>Prior Authorization Letter — Review Required</h2>
          <button class="btn-edit" id="editBtn" onclick="toggleEdit()">Edit</button>
        </div>
        <div class="letter-body" id="letterView"></div>
        <textarea id="letterEdit" style="display:none;"></textarea>
      </div>

      <!-- RIGHT: assessment -->
      <aside class="col-assess card">
        <div class="approval" id="approvalBadge"></div>
        <div id="checklist"></div>
        <div class="assess-footer" id="assessFooter"></div>
        <div class="assess-actions">
          <button class="btn-teal" id="downloadBtn" onclick="downloadPdf()">Approve &amp; Download PDF</button>
          <button class="btn-outline" onclick="requestChanges()">Request Changes</button>
        </div>
      </aside>
    </div>
  </section>

</div>

<script>
  // ---- Client state ----
  let PATIENTS = [];
  let selectedId = null;
  let editing = false;

  // ---- Date helpers (bounded picker) ----
  function isoDate(d) {{
    const y = d.getFullYear();
    const m = String(d.getMonth() + 1).padStart(2, "0");
    const day = String(d.getDate()).padStart(2, "0");
    return y + "-" + m + "-" + day;
  }}

  function initDatePicker() {{
    const today = new Date();
    const min = new Date(today);
    const max = new Date(today); max.setDate(max.getDate() + 365);
    const def = new Date(today); def.setDate(def.getDate() + 28);
    const input = document.getElementById("injectionDate");
    input.min = isoDate(min);
    input.max = isoDate(max);
    input.value = isoDate(def);
    updateWeeks();
  }}

  function updateWeeks() {{
    const input = document.getElementById("injectionDate");
    if (!input.value) {{ document.getElementById("weeksOut").textContent = ""; return; }}
    const today = new Date(); today.setHours(0, 0, 0, 0);
    const target = new Date(input.value + "T00:00:00");
    const days = Math.round((target - today) / 86400000);
    const weeks = Math.round(days / 7);
    document.getElementById("weeksOut").textContent =
      weeks + (weeks === 1 ? " week from today" : " weeks from today");
  }}

  // ---- Status badge (computed client-side) ----
  function statusBadge(p) {{
    if (p.treatment_naive) {{
      return {{ label: "Treatment Naive", cls: "blue" }};
    }}
    const payer = (p.payer || "").toLowerCase();
    if (payer.indexOf("medicare") !== -1 && !p.treatment_naive) {{
      // Medicare LCD requires a bevacizumab step. No documented trial = hard
      // requirement (red); a documented trial still needs adequacy review (amber).
      if (!p.step_therapy_documented) {{
        return {{ label: "Step Therapy Required", cls: "red" }};
      }}
      return {{ label: "Step Therapy Review", cls: "amber" }};
    }}
    return {{ label: "Active", cls: "teal" }};
  }}

  // ---- Load patients ----
  async function loadPatients() {{
    try {{
      const resp = await fetch("/patients");
      const data = await resp.json();
      if (!resp.ok) {{
        renderRows([], (data && data.detail) || "Failed to load patients.");
        return;
      }}
      PATIENTS = Array.isArray(data) ? data : [];
      renderRows(PATIENTS, null);
    }} catch (err) {{
      renderRows([], "Network error: " + err.message);
    }}
  }}

  function renderRows(list, message) {{
    const body = document.getElementById("patientRows");
    body.innerHTML = "";
    if (message) {{
      const tr = document.createElement("tr");
      const td = document.createElement("td");
      td.colSpan = 7; td.className = "notice"; td.textContent = message;
      tr.appendChild(td); body.appendChild(tr);
      return;
    }}
    if (!list.length) {{
      const tr = document.createElement("tr");
      const td = document.createElement("td");
      td.colSpan = 7; td.className = "notice"; td.textContent = "No matching patients.";
      tr.appendChild(td); body.appendChild(tr);
      return;
    }}
    list.forEach(function (p) {{
      const tr = document.createElement("tr");
      tr.dataset.id = p.patient_id;
      if (p.patient_id === selectedId) tr.classList.add("selected");

      const cells = [
        p.name || "",
        p.date_of_birth || "",
        p.primary_diagnosis || "",
        p.payer || "",
        p.last_injection_date || (p.treatment_naive ? "Treatment naive" : "—"),
        (p.prior_injections_count != null ? String(p.prior_injections_count) : "0")
      ];
      cells.forEach(function (text) {{
        const td = document.createElement("td");
        td.textContent = text;
        tr.appendChild(td);
      }});

      const tdStatus = document.createElement("td");
      const sb = statusBadge(p);
      const span = document.createElement("span");
      span.className = "badge " + sb.cls;
      span.textContent = sb.label;
      tdStatus.appendChild(span);
      tr.appendChild(tdStatus);

      tr.addEventListener("click", function () {{ selectPatient(p.patient_id); }});
      body.appendChild(tr);
    }});
  }}

  function filterPatients() {{
    const q = document.getElementById("patientSearch").value.trim().toLowerCase();
    const filtered = PATIENTS.filter(function (p) {{
      return (p.name || "").toLowerCase().indexOf(q) !== -1;
    }});
    renderRows(filtered, null);
  }}

  function findPatient(id) {{
    return PATIENTS.find(function (p) {{ return p.patient_id === id; }});
  }}

  // ---- Selection + selected-patient card ----
  function selectPatient(id) {{
    selectedId = id;
    document.querySelectorAll("#patientRows tr").forEach(function (tr) {{
      tr.classList.toggle("selected", tr.dataset.id === id);
    }});
    renderSelectedCard(findPatient(id));
    document.getElementById("dateBar").style.display = "block";
    document.getElementById("generateBtn").disabled = false;
  }}

  function addKv(parent, key, value) {{
    const row = document.createElement("div");
    row.className = "kv";
    const k = document.createElement("span"); k.className = "k"; k.textContent = key;
    const v = document.createElement("span"); v.className = "v"; v.textContent = value;
    row.appendChild(k); row.appendChild(v); parent.appendChild(row);
  }}

  function renderSelectedCard(p) {{
    const host = document.getElementById("selectedCard");
    host.innerHTML = "";
    if (!p) return;

    const card = document.createElement("div");
    card.className = "selected-card";

    const demo = document.createElement("div");
    demo.className = "demo";
    const name = document.createElement("div");
    name.className = "pname"; name.textContent = p.name || "";
    demo.appendChild(name);

    addKv(demo, "Date of Birth", p.date_of_birth || "—");
    addKv(demo, "Age", (p.age != null ? String(p.age) : "—"));
    addKv(demo, "Gender", p.gender || "—");
    addKv(demo, "Diagnosis", (p.primary_diagnosis || "—") +
      (p.icd_code ? "  (" + p.icd_code + ")" : ""));
    addKv(demo, "Requested Drug", (p.requested_drug || "—") +
      (p.drug_dose ? "  " + p.drug_dose : ""));
    addKv(demo, "Payer", p.payer || "—");
    addKv(demo, "OCT Finding", p.oct_finding || "—");
    const history = p.treatment_naive
      ? "Treatment naive"
      : ((p.prior_injections_count != null ? p.prior_injections_count : 0) +
         " prior injections" +
         (p.last_injection_date ? " · last " + p.last_injection_date : ""));
    addKv(demo, "Injection History", history);

    const ref = document.createElement("div");
    ref.className = "fhir-ref";
    ref.textContent = "FHIR Reference: " + (p.fhir_reference || "—");

    card.appendChild(demo);
    card.appendChild(ref);
    host.appendChild(card);
  }}

  // ---- Generate prior auth ----
  let lastResult = null;

  async function generate() {{
    const btn = document.getElementById("generateBtn");
    const date = document.getElementById("injectionDate").value;
    if (!selectedId || !date) return;

    btn.disabled = true;
    btn.textContent = "Generating...";
    try {{
      const resp = await fetch("/generate-prior-auth", {{
        method: "POST",
        headers: {{ "Content-Type": "application/json" }},
        body: JSON.stringify({{
          patient_id: selectedId,
          injection_date: date,
          mode: "combined"
        }})
      }});
      const data = await resp.json();
      if (!resp.ok) {{
        alert((data && data.detail) || ("Generation failed (" + resp.status + ")."));
        return;
      }}
      lastResult = data;
      renderStep2(data);
    }} catch (err) {{
      alert("Network error: " + err.message);
    }} finally {{
      btn.disabled = false;
      btn.textContent = "Generate Prior Authorization Request";
    }}
  }}

  // ---- Step 2 render ----
  function renderStep2(data) {{
    // Step indicator: Step 2 becomes active.
    document.getElementById("stepInd1").classList.remove("active");
    document.getElementById("stepInd2").classList.add("active");

    renderLetter(data.letter || "");

    const APPROVAL = {{
      green: "Likely Approved",
      amber: "Review Required",
      red: "Step Therapy Issue"
    }};
    const badge = document.getElementById("approvalBadge");
    const color = (data.approval_color || "amber").toLowerCase();
    badge.className = "approval " + (APPROVAL[color] ? color : "amber");
    badge.textContent = data.approval_message ||
      APPROVAL[color] || data.approval_likelihood || "Review Required";

    renderChecklist(data.criteria_checklist || []);

    const footer = document.getElementById("assessFooter");
    footer.textContent = "Clinical data sourced from FHIR record: " +
      (data.fhir_reference || "—");

    const step2 = document.getElementById("step2");
    step2.classList.remove("hidden");
    step2.scrollIntoView({{ behavior: "smooth", block: "start" }});
  }}

  // ---- Letter: readable paragraphs <-> editable textarea ----
  function renderLetter(text) {{
    editing = false;
    document.getElementById("editBtn").textContent = "Edit";
    const view = document.getElementById("letterView");
    const edit = document.getElementById("letterEdit");
    view.style.display = "block";
    edit.style.display = "none";
    edit.value = text;

    view.innerHTML = "";
    text.split(/\\n\\s*\\n/).forEach(function (para) {{
      const trimmed = para.trim();
      if (!trimmed) return;
      const p = document.createElement("p");
      p.textContent = trimmed;   // textContent: no markup injection
      view.appendChild(p);
    }});
  }}

  function toggleEdit() {{
    const view = document.getElementById("letterView");
    const edit = document.getElementById("letterEdit");
    const btn = document.getElementById("editBtn");
    if (!editing) {{
      editing = true;
      view.style.display = "none";
      edit.style.display = "block";
      btn.textContent = "Save edits";
    }} else {{
      // Save: re-render the edited text as formatted paragraphs.
      renderLetter(edit.value);
    }}
  }}

  function currentLetterContent() {{
    // The textarea is the single source of truth: it holds the saved text and
    // any in-progress edits, so the possibly-edited letter goes to /generate-pdf.
    return document.getElementById("letterEdit").value;
  }}

  function renderChecklist(items) {{
    const host = document.getElementById("checklist");
    host.innerHTML = "";
    items.forEach(function (item) {{
      const row = document.createElement("div");
      row.className = "check";

      const icon = document.createElement("div");
      icon.className = "icon";
      if (item.met === true) {{ icon.classList.add("met"); icon.textContent = "\\u2713"; }}
      else if (item.met === false) {{ icon.classList.add("fail"); icon.textContent = "\\u2717"; }}
      else {{ icon.classList.add("warn"); icon.textContent = "\\u26A0"; }}

      const body = document.createElement("div");
      const crit = document.createElement("div");
      crit.className = "crit"; crit.textContent = item.criterion || "";
      body.appendChild(crit);
      if (item.note) {{
        const note = document.createElement("div");
        note.className = "note"; note.textContent = item.note;
        body.appendChild(note);
      }}

      row.appendChild(icon);
      row.appendChild(body);
      host.appendChild(row);
    }});
  }}

  // ---- Actions ----
  async function downloadPdf() {{
    if (!selectedId) return;
    const date = document.getElementById("injectionDate").value;
    const btn = document.getElementById("downloadBtn");
    btn.disabled = true;
    const original = btn.textContent;
    btn.textContent = "Preparing PDF...";
    try {{
      const resp = await fetch("/generate-pdf", {{
        method: "POST",
        headers: {{ "Content-Type": "application/json" }},
        body: JSON.stringify({{
          patient_id: selectedId,
          injection_date: date,
          letter_content: currentLetterContent()
        }})
      }});
      if (!resp.ok) {{
        let detail = "PDF generation failed (" + resp.status + ").";
        try {{ const d = await resp.json(); if (d && d.detail) detail = d.detail; }} catch (e) {{}}
        alert(detail);
        return;
      }}
      const blob = await resp.blob();
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = "prior_authorization_" + selectedId + ".pdf";
      document.body.appendChild(a);
      a.click();
      document.body.removeChild(a);
      URL.revokeObjectURL(url);
    }} catch (err) {{
      alert("Network error: " + err.message);
    }} finally {{
      btn.disabled = false;
      btn.textContent = original;
    }}
  }}

  function requestChanges() {{
    // Send the reviewer back to the editable letter to revise before re-submitting.
    document.getElementById("letterEdit").focus();
    if (!editing) toggleEdit();
  }}

  // ---- Boot ----
  initDatePicker();
  loadPatients();
</script>
</body>
</html>"""
