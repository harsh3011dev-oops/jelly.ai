"""Lightweight, zero-dependency mobile-friendly Web Remote Control for Jelly (served at GET /)."""

DASHBOARD_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>Jelly Remote Control</title>
<style>
  :root {
    --bg: #0b1020; --card: #131a2e; --border: #232f4f;
    --text: #eef2ff; --muted: #93a4c8; --accent: #38bdf8;
    --green: #22c55e; --red: #ef4444; --purple: #a855f7;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
    background: radial-gradient(circle at top, #162040 0%, var(--bg) 55%);
    color: var(--text); min-height: 100vh; padding: 18px 14px 36px;
  }
  .wrap { max-width: 680px; margin: 0 auto; }
  header { display: flex; align-items: center; justify-content: space-between; gap: 12px; margin-bottom: 14px; }
  h1 { margin: 0; font-size: 1.35rem; letter-spacing: .2px; }
  .pill {
    font-size: .78rem; padding: 5px 10px; border-radius: 999px;
    border: 1px solid var(--border); background: var(--card); color: var(--muted);
    display: inline-flex; align-items: center; gap: 6px;
  }
  .dot { width: 8px; height: 8px; border-radius: 50%; background: var(--red); display: inline-block; }
  .dot.ok { background: var(--green); box-shadow: 0 0 8px var(--green); }
  .card {
    background: rgba(19,26,46,.94); border: 1px solid var(--border);
    border-radius: 14px; padding: 14px; margin-bottom: 12px;
  }
  .row { display: flex; gap: 8px; flex-wrap: wrap; }
  .row > input { flex: 1 1 200px; }
  input[type="text"] {
    width: 100%; background: #0c1326; color: var(--text);
    border: 1px solid var(--border); border-radius: 10px; padding: 10px 12px;
    font-size: .95rem; outline: none;
  }
  input[type="text"]:focus { border-color: var(--accent); }
  button {
    border: 0; border-radius: 10px; padding: 10px 14px; font-size: .92rem;
    font-weight: 600; cursor: pointer; color: #fff; background: var(--accent);
    transition: opacity .15s, transform .06s;
  }
  button:active { transform: scale(.98); }
  button:disabled { opacity: .5; cursor: wait; }
  .btn-stop { background: var(--red); flex: 1 1 160px; font-size: 1rem; padding: 13px; }
  .btn-reset { background: #334155; }
  .btn-music { background: var(--purple); }
  .btn-video { background: #0ea5e9; }
  .stats { display: grid; grid-template-columns: repeat(auto-fit, minmax(120px, 1fr)); gap: 8px; margin-top: 10px; }
  .stat { background: #0c1326; border: 1px solid var(--border); border-radius: 10px; padding: 8px 10px; }
  .stat b { display: block; font-size: .98rem; color: var(--text); margin-top: 2px; }
  .stat span { font-size: .72rem; color: var(--muted); text-transform: uppercase; letter-spacing: .5px; }
  .label { font-size: .78rem; color: var(--muted); margin-bottom: 6px; font-weight: 600; text-transform: uppercase; letter-spacing: .5px; }
  .answer {
    margin-top: 10px; background: #0c1326; border: 1px solid var(--border);
    border-radius: 10px; padding: 12px; white-space: pre-wrap; line-height: 1.45;
    font-size: .93rem; min-height: 44px;
  }
  .meta { font-size: .76rem; color: var(--muted); margin-top: 6px; display: flex; gap: 10px; flex-wrap: wrap; }
  .check { display: inline-flex; align-items: center; gap: 6px; font-size: .84rem; color: var(--muted); margin-top: 8px; }
  .logs {
    background: #060913; border: 1px solid var(--border); border-radius: 10px;
    padding: 10px; font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: .78rem; line-height: 1.45; max-height: 220px; overflow-y: auto;
    color: #cbd5e1; white-space: pre-wrap;
  }
  .log-row { border-bottom: 1px dashed rgba(148,163,184,.12); padding: 2px 0; }
  .log-k { color: var(--accent); font-weight: 700; }
  .btn-sm { padding: 6px 10px; font-size: .78rem; background: #334155; }
  footer { text-align: center; font-size: .8rem; color: var(--muted); margin-top: 16px; }
  a { color: var(--accent); text-decoration: none; }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <h1>Jelly Remote Control</h1>
    <span class="pill"><span id="statusDot" class="dot"></span><span id="statusTxt">Checking...</span></span>
  </header>

  <div class="card">
    <div class="row">
      <button class="btn-stop" id="stopBtn" onclick="stopMedia()">STOP MUSIC / VIDEO</button>
      <button class="btn-reset" onclick="resetSession()">Reset Chat</button>
    </div>
    <div class="stats">
      <div class="stat"><span>Now Playing</span><b id="nowPlaying">Idle</b></div>
      <div class="stat"><span>Free RAM</span><b id="freeRam">-</b></div>
      <div class="stat"><span>Free Disk</span><b id="freeDisk">-</b></div>
      <div class="stat"><span>College Chunks</span><b id="ragChunks">-</b></div>
    </div>
  </div>

  <div class="card">
    <div class="label">Ask Jelly</div>
    <form class="row" onsubmit="event.preventDefault(); askJelly();">
      <input id="askInput" type="text" placeholder="Who is chairman of PIET? / Explain neural networks" />
      <button type="submit" id="askBtn">Ask</button>
    </form>
    <label class="check"><input type="checkbox" id="speakPi" checked /> Speak answer on Raspberry Pi Bluetooth speaker</label>
    <div id="answerBox" class="answer">Ready.</div>
    <div id="metaBox" class="meta"></div>
  </div>

  <div class="card">
    <div class="label">Play Music (Pi Bluetooth Speaker)</div>
    <form class="row" onsubmit="event.preventDefault(); playSong();">
      <input id="songInput" type="text" placeholder="Song name, e.g. Kesariya" />
      <button class="btn-music" type="submit" id="songBtn">Play Song</button>
    </form>
  </div>

  <div class="card">
    <div class="label">Play Video (ESP32 TFT + Pi Audio)</div>
    <form class="row" onsubmit="event.preventDefault(); playVideo();">
      <input id="videoInput" type="text" placeholder="Topic or YouTube URL, e.g. solar system" />
      <button class="btn-video" type="submit" id="videoBtn">Stream Info</button>
    </form>
    <div id="videoHint" class="meta"></div>
  </div>

  <div class="card">
    <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:6px;">
      <div class="label" style="margin:0;">Live Server Logs</div>
      <div style="display:flex;gap:6px;">
        <button class="btn-sm" onclick="testPromptVoice()">Test Speaker</button>
        <button class="btn-sm" onclick="clearLogs()">Clear</button>
      </div>
    </div>
    <div id="logsBox" class="logs">Waiting for logs...</div>
  </div>

  <footer>
    <a href="/docs">API Docs (/docs)</a> &nbsp;•&nbsp;
    <a href="/health">Health JSON</a> &nbsp;•&nbsp;
    <a href="/v1/music/status">Music Status</a> &nbsp;•&nbsp;
    <a href="/v1/logs">Logs JSON</a>
  </footer>
</div>

<script>
const $ = id => document.getElementById(id);

async function refreshStatus() {
  try {
    const [hr, mr] = await Promise.all([fetch('/health'), fetch('/v1/music/status')]);
    const h = await hr.json();
    const m = await mr.json();
    $('statusDot').className = 'dot ok';
    $('statusTxt').textContent = 'Online';
    $('freeRam').textContent = (h.free_ram_mb ?? '-') + ' MB';
    $('freeDisk').textContent = (h.free_disk_gb ?? '-') + ' GB';
    $('ragChunks').textContent = h.college_chunks ?? '-';
    $('nowPlaying').textContent = m.playing ? (m.title || 'Playing') : 'Idle';
  } catch (e) {
    $('statusDot').className = 'dot';
    $('statusTxt').textContent = 'Offline';
  }
}

async function stopMedia() {
  const btn = $('stopBtn');
  btn.disabled = true;
  try {
    const r = await fetch('/v1/music/stop', { method: 'POST' });
    const d = await r.json();
    $('answerBox').textContent = `Stopped (${d.processes_stopped ?? 0} process(es) terminated).`;
    $('metaBox').textContent = '';
    await refreshStatus();
  } catch (e) {
    $('answerBox').textContent = 'Stop failed: ' + e.message;
  } finally {
    btn.disabled = false;
  }
}

async function resetSession() {
  try {
    await fetch('/v1/session/reset', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ session_id: 'web-remote' })
    });
    $('answerBox').textContent = 'Session reset. Ask a new question.';
    $('metaBox').textContent = '';
  } catch (e) {
    $('answerBox').textContent = 'Reset failed: ' + e.message;
  }
}

async function runChat(message, wantTts) {
  const r = await fetch('/v1/chat', {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ session_id: 'web-remote', message, want_tts: wantTts })
  });
  return await r.json();
}

async function askJelly() {
  const q = $('askInput').value.trim();
  if (!q) return;
  const speak = $('speakPi').checked;
  $('askBtn').disabled = true;
  $('answerBox').textContent = 'Thinking...';
  $('metaBox').textContent = '';
  try {
    const d = await runChat(q, speak);
    $('answerBox').textContent = d.answer || '(empty)';
    $('metaBox').textContent = `Route: ${d.route} • State: ${d.truth_state} • ${d.latency_ms} ms`;
    if (speak && d.tts_pi_play_url) fetch(d.tts_pi_play_url).catch(() => {});
  } catch (e) {
    $('answerBox').textContent = 'Error: ' + e.message;
  } finally {
    $('askBtn').disabled = false;
  }
}

async function playSong() {
  const q = $('songInput').value.trim();
  if (!q) return;
  $('songBtn').disabled = true;
  $('answerBox').textContent = 'Starting song: ' + q + '...';
  try {
    const d = await runChat('play song ' + q, false);
    $('answerBox').textContent = d.answer || 'Done';
    $('metaBox').textContent = `Route: ${d.route} • ${d.latency_ms} ms`;
    await refreshStatus();
  } catch (e) {
    $('answerBox').textContent = 'Music error: ' + e.message;
  } finally {
    $('songBtn').disabled = false;
  }
}

async function playVideo() {
  const q = $('videoInput').value.trim();
  if (!q) return;
  $('videoBtn').disabled = true;
  $('videoHint').textContent = 'Resolving video...';
  try {
    const d = await runChat('play video ' + q, false);
    $('answerBox').textContent = d.answer || 'Done';
    $('metaBox').textContent = `Route: ${d.route} • ${d.latency_ms} ms`;
    if (d.video_frames_url) {
      $('videoHint').innerHTML = `Ready: <code>${d.video_frames_url}</code> (use ESP32 voice for TFT screen playback)`;
    } else {
      $('videoHint').textContent = 'No video URL found.';
    }
  } catch (e) {
    $('videoHint').textContent = 'Video error: ' + e.message;
  } finally {
    $('videoBtn').disabled = false;
  }
}

async function refreshLogs() {
  try {
    const r = await fetch('/v1/logs?limit=60');
    const d = await r.json();
    const box = $('logsBox');
    const items = d.logs || [];
    if (!items.length) {
      box.textContent = 'No logs yet.';
      return;
    }
    const atBottom = box.scrollHeight - box.scrollTop - box.clientHeight < 40;
    box.innerHTML = items.map(x =>
      `<div class="log-row">[${x.ts}] <span class="log-k">${x.kind}</span> ${x.msg.replace(/</g,'&lt;')}</div>`
    ).join('');
    if (atBottom) box.scrollTop = box.scrollHeight;
  } catch (e) {}
}

async function clearLogs() {
  try {
    await fetch('/v1/logs/clear', { method: 'POST' });
    await refreshLogs();
  } catch (e) {}
}

async function testPromptVoice() {
  try {
    await fetch('/v1/tts/next_question/play_pi?fps=12');
    await refreshLogs();
  } catch (e) {}
}

refreshStatus();
refreshLogs();
setInterval(refreshStatus, 4000);
setInterval(refreshLogs, 2000);
</script>
</body>
</html>
"""
