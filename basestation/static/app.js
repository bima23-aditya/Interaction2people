/* Base Station UI — tanpa library eksternal (bisa dipakai offline di lapangan) */
"use strict";

const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => [...r.querySelectorAll(s)];

// ------------------------------------------------------------------ ikon (SVG garis)
const P = {
  plus: '<path d="M12 5v14M5 12h14"/>',
  play: '<path d="M7 5l12 7-12 7z" fill="currentColor"/>',
  square: '<rect x="6" y="6" width="12" height="12" rx="2" fill="currentColor"/>',
  record: '<circle cx="12" cy="12" r="6" fill="currentColor"/>',
  recoff: '<circle cx="12" cy="12" r="7"/><path d="M5 5l14 14"/>',
  grid: '<rect x="4" y="4" width="7" height="7" rx="1.5"/><rect x="13" y="4" width="7" height="7" rx="1.5"/><rect x="4" y="13" width="7" height="7" rx="1.5"/><rect x="13" y="13" width="7" height="7" rx="1.5"/>',
  folder: '<path d="M3 7a2 2 0 012-2h4l2 2h8a2 2 0 012 2v8a2 2 0 01-2 2H5a2 2 0 01-2-2z"/>',
  sliders: '<path d="M4 6h10M18 6h2M4 12h4M12 12h8M4 18h12M20 18h0"/><circle cx="16" cy="6" r="2"/><circle cx="10" cy="12" r="2"/><circle cx="18" cy="18" r="2"/>',
  book: '<path d="M4 5a2 2 0 012-2h13v16H6a2 2 0 00-2 2z"/><path d="M4 19V5"/>',
  alert: '<path d="M12 3l10 18H2z"/><path d="M12 10v5M12 18v.5"/>',
  info: '<circle cx="12" cy="12" r="9"/><path d="M12 11v6M12 7.5v.5"/>',
  x: '<path d="M6 6l12 12M18 6L6 18"/>',
  gear: '<circle cx="12" cy="12" r="3"/><path d="M19.4 15a1.7 1.7 0 00.3 1.8l.1.1a2 2 0 11-2.8 2.8l-.1-.1a1.7 1.7 0 00-1.8-.3 1.7 1.7 0 00-1 1.5V21a2 2 0 11-4 0v-.1a1.7 1.7 0 00-1.1-1.5 1.7 1.7 0 00-1.8.3l-.1.1a2 2 0 11-2.8-2.8l.1-.1a1.7 1.7 0 00.3-1.8 1.7 1.7 0 00-1.5-1H3a2 2 0 110-4h.1a1.7 1.7 0 001.5-1.1 1.7 1.7 0 00-.3-1.8l-.1-.1a2 2 0 112.8-2.8l.1.1a1.7 1.7 0 001.8.3H9a1.7 1.7 0 001-1.5V3a2 2 0 114 0v.1a1.7 1.7 0 001 1.5 1.7 1.7 0 001.8-.3l.1-.1a2 2 0 112.8 2.8l-.1.1a1.7 1.7 0 00-.3 1.8V9a1.7 1.7 0 001.5 1H21a2 2 0 110 4h-.1a1.7 1.7 0 00-1.5 1z"/>',
  expand: '<path d="M4 9V4h5M20 9V4h-5M4 15v5h5M20 15v5h-5"/>',
  trash: '<path d="M4 7h16M10 11v6M14 11v6M6 7l1 13h10l1-13M9 7V4h6v3"/>',
  search: '<circle cx="11" cy="11" r="7"/><path d="M20 20l-4-4"/>',
  refresh: '<path d="M20 11a8 8 0 10-2.3 5.7M20 4v7h-7"/>',
  download: '<path d="M12 4v11M7 10l5 5 5-5M5 20h14"/>',
  check: '<path d="M5 12l5 5 9-10"/>',
  sheet: '<rect x="4" y="3" width="16" height="18" rx="2"/><path d="M4 9h16M4 15h16M10 3v18"/>',
  video: '<rect x="3" y="6" width="13" height="12" rx="2"/><path d="M16 10l5-3v10l-5-3"/>',
  file: '<path d="M6 3h8l4 4v14H6z"/><path d="M14 3v4h4"/>',
  cam: '<rect x="3" y="6" width="13" height="12" rx="2"/><path d="M16 10l5-3v10l-5-3"/>',
  user: '<circle cx="12" cy="8" r="4"/><path d="M4 21a8 8 0 0116 0"/>',
};
function svg(name) {
  return `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">${P[name] || ""}</svg>`;
}
function icons(root = document) {
  $$("i[data-i]", root).forEach(el => { if (!el.dataset.done) { el.innerHTML = svg(el.dataset.i); el.dataset.done = 1; } });
}

// ------------------------------------------------------------------ data kelas
const CLASS_COLOR = { "hand shake": "#50c850", hugging: "#ff78c8", kick: "#ff6a1a", pointting: "#00c8ff",
  punching: "#ff3b3b", push: "#ffa000", random: "#aaaaaa" };
const CLASS_NAME = { "hand shake": "Hand Shake", hugging: "Hugging", kick: "Kick", pointting: "Pointing",
  punching: "Punching", push: "Push", random: "Random" };
const cname = c => CLASS_NAME[c] || c;

let SYS = null;
let lastEvt = 0;
let lastCams = [];
const lockUntil = {};      // cam_id -> waktu; abaikan nilai saklar dari server sesaat setelah diklik
let pollOk = true;

// ------------------------------------------------------------------ util
async function api(path, opts = {}) {
  const o = { headers: { "Content-Type": "application/json" }, ...opts };
  if (o.body && typeof o.body !== "string") o.body = JSON.stringify(o.body);
  const r = await fetch(path, o);
  let j = {};
  try { j = await r.json(); } catch (e) { /* kosong */ }
  if (!r.ok || j.ok === false) throw new Error(j.error || `Gagal (${r.status})`);
  return j;
}
function toast(title, msg = "", kind = "", ms = 4500) {
  const t = document.createElement("div");
  t.className = `toast ${kind}`;
  t.innerHTML = `<b>${title}</b>${msg}`;
  $("#toasts").prepend(t);
  setTimeout(() => t.remove(), ms);
  while ($("#toasts").children.length > 4) $("#toasts").lastChild.remove();
}
const esc = s => String(s ?? "").replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const hms = s => [Math.floor(s / 3600), Math.floor(s / 60) % 60, s % 60].map(v => String(v).padStart(2, "0")).join(":");
function openModal(id) { $(id).classList.add("show"); }
function closeModal(el) { el.closest(".modal").classList.remove("show"); }
document.addEventListener("click", e => {
  const c = e.target.closest("[data-close]");
  if (c) closeModal(c);
  if (e.target.classList.contains("modal")) e.target.classList.remove("show");
});
document.addEventListener("keydown", e => { if (e.key === "Escape") $$(".modal.show").forEach(m => m.classList.remove("show")); });

function confirmBox(title, msg) {
  return new Promise(res => {
    $("#confirm-title").textContent = title;
    $("#confirm-msg").innerHTML = msg;
    openModal("#modal-confirm");
    const ok = $("#confirm-ok");
    const modal = $("#modal-confirm");
    const done = v => { modal.classList.remove("show"); ok.onclick = null; obs.disconnect(); res(v); };
    ok.onclick = () => done(true);
    const obs = new MutationObserver(() => { if (!modal.classList.contains("show")) done(false); });
    obs.observe(modal, { attributes: true });
  });
}

// suara peringatan (WebAudio, tanpa file)
let actx = null;
function beep() {
  if (!SYS || !SYS.settings.sound_alert) return;
  try {
    actx = actx || new (window.AudioContext || window.webkitAudioContext)();
    [0, 0.22].forEach((d, i) => {
      const o = actx.createOscillator(), g = actx.createGain();
      o.type = "square"; o.frequency.value = i ? 660 : 880;
      g.gain.setValueAtTime(0.0001, actx.currentTime + d);
      g.gain.exponentialRampToValueAtTime(0.15, actx.currentTime + d + 0.02);
      g.gain.exponentialRampToValueAtTime(0.0001, actx.currentTime + d + 0.18);
      o.connect(g).connect(actx.destination);
      o.start(actx.currentTime + d); o.stop(actx.currentTime + d + 0.2);
    });
  } catch (e) { /* abaikan */ }
}

// ------------------------------------------------------------------ tabs
$$(".tab").forEach(b => b.addEventListener("click", () => {
  $$(".tab").forEach(x => x.classList.toggle("active", x === b));
  $$(".page").forEach(p => p.classList.toggle("active", p.id === "page-" + b.dataset.tab));
  if (b.dataset.tab === "data") loadData();
  if (b.dataset.tab === "settings") fillSettings();
}));

// ------------------------------------------------------------------ jam
function tickClock() {
  const d = new Date();
  $("#clock").textContent = d.toLocaleTimeString("id-ID", { hour12: false });
  $("#date").textContent = d.toLocaleDateString("id-ID", { weekday: "short", day: "2-digit", month: "short", year: "numeric" });
}
setInterval(tickClock, 1000); tickClock();

// ------------------------------------------------------------------ kartu kamera
function createCard(c) {
  const el = document.createElement("div");
  el.className = "cam";
  el.dataset.id = c.id;
  const bars = SYS.classes.map(k => `
    <div class="bar" data-k="${esc(k)}">
      <div class="bar-name">${SYS.settings.danger_classes.includes(k) ? '<span class="dz" title="berbahaya"></span>' : '<span class="dz" style="background:transparent"></span>'}${cname(k)}</div>
      <div class="bar-track"><div class="bar-fill" style="background:${CLASS_COLOR[k] || "#888"}"></div><div class="bar-th"></div></div>
      <div class="bar-val">–</div>
    </div>`).join("");
  el.innerHTML = `
    <div class="cam-head">
      <i data-i="cam" class="muted"></i>
      <div class="cam-title"><span class="cam-name"></span><span class="cam-src"></span></div>
      <span class="spacer"></span>
      <span class="pill rec rec-pill" style="display:none"></span>
      <span class="pill state-pill"></span>
      <span class="fps"></span>
      <button class="icon-btn" data-act="full" title="Layar penuh"><i data-i="expand"></i></button>
      <button class="icon-btn" data-act="edit" title="Pengaturan kamera"><i data-i="gear"></i></button>
    </div>
    <div class="cam-view">
      <img alt="">
      <div class="vid-rec"><i data-i="record"></i>MEREKAM VIDEO</div>
      <div class="cam-badge"><span class="b-persons"></span><span class="b-res muted"></span></div>
      <div class="cam-overlay"><div class="ov-in"></div></div>
    </div>
    <div class="cam-result">
      <span class="result-label">—</span><span class="tag-danger" style="display:none">BERBAHAYA</span>
      <span class="result-conf"></span>
    </div>
    <div class="result-status"></div>
    <div class="bars">${bars}</div>
    <div class="cam-session"></div>
    <div class="cam-foot">
      <button class="btn sm" data-act="toggle"></button>
      <span class="spacer"></span>
      <label class="switch" title="Simpan 2 file Excel (RAW per detik & PERUBAHAN)"><input type="checkbox" data-sw="excel"><span class="sl"></span>Simpan Excel</label>
      <label class="switch" title="Rekam video saat kegiatan berbahaya terdeteksi"><input type="checkbox" data-sw="video"><span class="sl"></span>Video Bahaya</label>
    </div>`;
  icons(el);
  el.addEventListener("click", e => {
    const b = e.target.closest("[data-act]");
    if (!b) return;
    const act = b.dataset.act, cam = lastCams.find(x => x.id === c.id);
    if (act === "toggle" || act === "start") toggleCam(cam);
    if (act === "edit") openCamSettings(cam);
    if (act === "full") (el.requestFullscreen ? el.requestFullscreen() : null);
  });
  $$("input[data-sw]", el).forEach(sw => sw.addEventListener("change", async () => {
    lockUntil[c.id] = Date.now() + 2000;
    const body = sw.dataset.sw === "excel" ? { record_excel: sw.checked } : { record_video: sw.checked };
    try {
      await api(`/api/cameras/${c.id}`, { method: "PATCH", body });
      const nm = sw.dataset.sw === "excel" ? "Simpan Excel" : "Video bahaya";
      toast(`${nm} ${sw.checked ? "dinyalakan" : "dimatikan"}`, `<span class="muted">${esc(c.name)}</span>`);
    } catch (err) { toast("Gagal", err.message, "err"); sw.checked = !sw.checked; }
  }));
  return el;
}

async function toggleCam(c) {
  const on = c.state !== "mati" && c.state !== "error";
  try {
    await api(`/api/cameras/${c.id}/${on ? "stop" : "start"}`, { method: "POST" });
    if (on && c.session) toast("Kamera dihentikan", "Data rekaman sedang disimpan…");
  } catch (e) { toast("Gagal", e.message, "err"); }
}

function updateCard(el, c) {
  const live = c.state === "aktif";
  $(".cam-name", el).textContent = c.name;
  $(".cam-src", el).textContent = /^\d+$/.test(c.source) ? `Index ${c.source}` : c.source.split(/[\\/]/).pop();
  $(".cam-src", el).title = c.source;
  const pill = $(".state-pill", el);
  const st = { aktif: ["live", "LIVE"], mati: ["off", "MATI"], error: ["err", "ERROR"],
    menghubungkan: ["wait", "MENGHUBUNGKAN"], "memuat model": ["wait", "MEMUAT MODEL"] }[c.state] || ["off", c.state];
  pill.className = `pill state-pill ${st[0]}`; pill.textContent = st[1];
  $(".fps", el).textContent = live ? `${c.fps.toFixed(1)} FPS` : "";
  const rp = $(".rec-pill", el);
  rp.style.display = c.session ? "" : "none";
  rp.textContent = c.session ? `REC ${hms(c.session_elapsed)}` : "";

  // stream video
  const img = $("img", el);
  if (live && el.dataset.stream !== "1") { img.src = `/video/${c.id}?t=${Date.now()}`; el.dataset.stream = "1"; }
  if (!live && el.dataset.stream === "1") { img.removeAttribute("src"); el.dataset.stream = "0"; }
  const ov = $(".cam-overlay", el), ovi = $(".ov-in", el);
  const ovKey = c.state + (c.error || "");
  if (live) ov.style.display = "none";
  else if (ov.dataset.key !== ovKey) {
    ov.style.display = "";
    if (c.state === "mati") ovi.innerHTML = `<div>Kamera belum berjalan</div><button class="btn primary big" data-act="start"><i data-i="play"></i>Mulai Deteksi</button>`;
    else if (c.state === "error") ovi.innerHTML = `<div class="err">${esc(c.error)}</div><button class="btn primary" data-act="start"><i data-i="refresh"></i>Coba Lagi</button>`;
    else ovi.innerHTML = `<div class="spinner"></div><div>${c.state === "menghubungkan" ? "Menghubungkan ke kamera…" : "Memuat model YOLO-Pose…<br><span class='small'>Pertama kali bisa lebih lama (mengunduh model)</span>"}</div>`;
    icons(ovi);
  }
  ov.dataset.key = live ? "" : ovKey;
  $(".vid-rec", el).classList.toggle("show", !!c.video_recording);
  $(".b-persons", el).textContent = live ? `👤 ${c.persons} orang` : "";
  $(".b-res", el).textContent = live ? c.resolution : "";
  $(".cam-badge", el).style.display = live ? "" : "none";

  // hasil
  const lab = $(".result-label", el), conf = $(".result-conf", el);
  if (!live) { lab.textContent = "—"; lab.style.color = ""; conf.textContent = ""; }
  else if (c.label) { lab.textContent = cname(c.label); lab.style.color = CLASS_COLOR[c.label]; conf.textContent = `${(c.best_p * 100).toFixed(0)}%`; }
  else if (c.probs) { lab.textContent = "Tidak yakin"; lab.style.color = "var(--muted)"; conf.textContent = `${(c.best_p * 100).toFixed(0)}%`; }
  else { lab.textContent = c.status.startsWith("Mengumpulkan") ? "Mengumpulkan data…" : (c.status || "—"); lab.style.color = "var(--muted)"; conf.textContent = ""; }
  conf.style.color = lab.style.color;
  $(".tag-danger", el).style.display = c.danger ? "" : "none";
  $(".result-status", el).textContent = live ? (c.label ? `Kegiatan terdeteksi di atas ambang ${(SYS.settings.threshold * 100).toFixed(0)}%` : c.status) : (c.state === "mati" ? "Tekan Mulai untuk menjalankan deteksi." : "");
  el.classList.toggle("danger", !!c.danger);

  // bar probabilitas
  const th = SYS.settings.threshold * 100;
  const top = c.probs ? c.probs.indexOf(Math.max(...c.probs)) : -1;
  $$(".bar", el).forEach((b, i) => {
    const p = c.probs ? c.probs[i] * 100 : 0;
    $(".bar-fill", b).style.width = `${p}%`;
    $(".bar-th", b).style.left = `${th}%`;
    $(".bar-val", b).textContent = c.probs ? `${p.toFixed(1)}%` : "–";
    b.classList.toggle("top", i === top);
  });

  // sesi rekam
  const ses = $(".cam-session", el);
  ses.classList.toggle("show", !!c.session);
  if (c.session) {
    const parts = [`📁 <b>${esc(c.folder)}/${esc(c.session)}</b>`, `⏱ ${hms(c.session_elapsed)}`];
    if (c.record_excel && c.segment) parts.push(`Segmen: <b>${esc(c.segment.label)}</b> ${c.segment.duration} dtk`);
    if (c.record_video) parts.push(`🎥 ${c.videos_saved} video`);
    ses.innerHTML = parts.join("<span class='muted'>·</span>");
  }

  // tombol & saklar
  const tb = $("[data-act=toggle]", el);
  const running = c.state !== "mati" && c.state !== "error";
  const want = running ? "stop" : "play";
  if (tb.dataset.mode !== want) {
    tb.dataset.mode = want;
    tb.innerHTML = running ? `<i data-i="square"></i>Hentikan` : `<i data-i="play"></i>Mulai`;
    tb.className = running ? "btn sm" : "btn sm primary";
    icons(tb);
  }
  if (!lockUntil[c.id] || Date.now() > lockUntil[c.id]) {
    $("[data-sw=excel]", el).checked = c.record_excel;
    $("[data-sw=video]", el).checked = c.record_video;
  }
}

function renderCams(list) {
  lastCams = list;
  const grid = $("#cam-grid");
  const ids = new Set(list.map(c => c.id));
  $$(".cam", grid).forEach(el => { if (!ids.has(el.dataset.id)) { $("img", el).removeAttribute("src"); el.remove(); } });
  list.forEach(c => {
    let el = $(`.cam[data-id="${c.id}"]`, grid);
    if (!el) { el = createCard(c); grid.appendChild(el); }
    updateCard(el, c);
  });
  $("#empty").classList.toggle("show", list.length === 0);
  grid.style.display = list.length ? "" : "none";
  const live = list.filter(c => c.state === "aktif").length;
  const rec = list.filter(c => c.session).length;
  $("#chip-live").textContent = `${live} / ${list.length}`;
  $("#chip-rec").textContent = rec ? `${rec} kamera` : "Tidak";
  $("#chip-rec-wrap").classList.toggle("on", rec > 0);
}

// ------------------------------------------------------------------ log kejadian
function addEvents(evts, quiet = false) {
  const box = $("#events");
  if (evts.length && box.querySelector(".muted.pad")) box.innerHTML = "";
  evts.forEach(e => {
    const d = document.createElement("div");
    d.className = `ev ${e.kind}`;
    let msg = esc(e.msg);
    if (e.kind === "danger") msg = `<b style="color:${CLASS_COLOR[e.cls]}">${esc(e.cls_name)}</b> ${(e.conf * 100).toFixed(0)}% — ${msg}`;
    if (e.kind === "video") msg = `<b>${esc(e.cls_name)}</b> — ${msg} · <a data-video="${esc(e.file)}">putar</a>`;
    d.innerHTML = `<div class="ev-bar"></div><div><div class="ev-top"><b>${esc(e.cam)}</b><span class="ev-time">${e.time}</span></div><div class="ev-msg">${msg}</div></div>`;
    box.prepend(d);
    if (quiet) return;
    if (e.kind === "danger") { toast(`⚠ ${esc(e.cam)}: ${esc(e.cls_name)} ${(e.conf * 100).toFixed(0)}%`, "Kegiatan berbahaya terdeteksi", "danger", 6000); beep(); }
    if (e.kind === "error") toast(`${esc(e.cam)} bermasalah`, esc(e.msg), "err", 8000);
  });
  while (box.children.length > 150) box.lastChild.remove();
}
$("#events").addEventListener("click", e => { const a = e.target.closest("[data-video]"); if (a) playVideo(a.dataset.video); });
$("#btn-clear-log").onclick = () => { $("#events").innerHTML = '<div class="muted pad">Belum ada kejadian.</div>'; };

// ------------------------------------------------------------------ polling status
async function poll() {
  try {
    const r = await fetch(`/api/status?since=${lastEvt}`);
    const j = await r.json();
    renderCams(j.cameras);
    if (j.events.length) { lastEvt = j.events[j.events.length - 1].id; addEvents(j.events, pollOk === "first"); }
    if (!pollOk) toast("Terhubung kembali ke server", "");
    pollOk = true;
    $("#conn").classList.remove("off");
  } catch (e) {
    if (pollOk) toast("Koneksi ke server terputus", "Pastikan jendela terminal Base Station masih berjalan.", "err", 8000);
    pollOk = false;
    $("#conn").classList.add("off");
  }
  setTimeout(poll, 500);
}

// ------------------------------------------------------------------ tambah kamera
function openAdd() {
  $("#add-source").value = ""; $("#add-name").value = "";
  $("#scan-results").innerHTML = "";
  $("#scan-msg").textContent = "Memeriksa index 0–7, butuh beberapa detik.";
  $$("#quick-idx button").forEach(b => b.classList.remove("sel"));
  openModal("#modal-add");
  setTimeout(() => $("#add-source").focus(), 50);
}
window.openAdd = openAdd;
$("#btn-add").onclick = openAdd;
$("#quick-idx").innerHTML = [0, 1, 2, 3, 4, 5].map(i => `<button type="button" data-q="${i}" title="Index ${i}">${i}</button>`).join("");
$("#quick-idx").onclick = e => {
  const b = e.target.closest("[data-q]"); if (!b) return;
  $("#add-source").value = b.dataset.q;
  $$("#quick-idx button").forEach(x => x.classList.toggle("sel", x === b));
};
$("#btn-scan").onclick = async () => {
  const btn = $("#btn-scan");
  btn.disabled = true; $("#scan-msg").innerHTML = '<span class="spinner" style="display:inline-block;width:14px;height:14px;border-width:2px;vertical-align:-2px"></span> Mencari kamera…';
  try {
    const j = await api("/api/scan");
    const box = $("#scan-results");
    if (!j.cameras.length) { $("#scan-msg").textContent = "Tidak ada kamera ditemukan. Periksa kabel USB, lalu coba lagi."; box.innerHTML = ""; return; }
    $("#scan-msg").textContent = `${j.cameras.length} kamera ditemukan — klik untuk memilih.`;
    box.innerHTML = j.cameras.map(c => `
      <button type="button" class="scan-item ${c.in_use ? "used" : ""}" data-idx="${c.index}" ${c.in_use ? "disabled" : ""}>
        <div class="thumb">${c.thumb ? `<img src="${c.thumb}">` : (c.in_use ? "sedang dipakai" : "tanpa gambar")}</div>
        <div class="cap"><b>Index ${c.index}</b> <span class="muted">${c.in_use ? "· sudah aktif" : c.resolution || ""}</span></div>
      </button>`).join("");
  } catch (e) { $("#scan-msg").textContent = "Gagal mencari: " + e.message; }
  finally { btn.disabled = false; }
};
$("#scan-results").onclick = e => {
  const it = e.target.closest(".scan-item:not(.used)"); if (!it) return;
  $$(".scan-item").forEach(x => x.classList.toggle("sel", x === it));
  $("#add-source").value = it.dataset.idx;
};
$("#btn-add-confirm").onclick = async () => {
  const source = $("#add-source").value.trim();
  if (!source) { toast("Index kamera belum diisi", "Pilih kamera dari hasil pencarian atau ketik index (0, 1, 2 …).", "err"); return; }
  try {
    const j = await api("/api/cameras", { method: "POST", body: {
      source, name: $("#add-name").value.trim(), start: $("#add-start").checked,
      record_excel: $("#add-excel").checked, record_video: $("#add-video").checked, mirror: $("#add-mirror").checked } });
    closeModal($("#btn-add-confirm"));
    toast("Kamera ditambahkan", esc(j.camera.name));
  } catch (e) { toast("Tidak bisa menambah kamera", e.message, "err"); }
};
$("#add-source").addEventListener("keydown", e => { if (e.key === "Enter") $("#btn-add-confirm").click(); });

// ------------------------------------------------------------------ pengaturan kamera
let editCam = null;
function openCamSettings(c) {
  editCam = c;
  $("#cam-name").value = c.name;
  $("#cam-src").textContent = `Sumber: ${/^\d+$/.test(c.source) ? "index " + c.source : c.source}  ·  Folder data: data/${c.folder}/`;
  $("#cam-mirror").checked = c.mirror;
  $("#cam-loop").checked = c.loop_video;
  $("#cam-loop-wrap").style.display = c.is_file ? "" : "none";
  openModal("#modal-cam");
}
$("#btn-cam-save").onclick = async () => {
  try {
    await api(`/api/cameras/${editCam.id}`, { method: "PATCH", body: { name: $("#cam-name").value, mirror: $("#cam-mirror").checked, loop_video: $("#cam-loop").checked } });
    closeModal($("#btn-cam-save")); toast("Tersimpan", "");
  } catch (e) { toast("Gagal", e.message, "err"); }
};
$("#btn-cam-remove").onclick = async () => {
  const c = editCam;
  closeModal($("#btn-cam-remove"));
  if (!(await confirmBox("Hapus kamera?", `Kamera <b>${esc(c.name)}</b> akan dihentikan dan dihapus dari daftar.<br>Data yang sudah terekam <b>tidak</b> ikut terhapus.`))) return;
  try { await api(`/api/cameras/${c.id}`, { method: "DELETE" }); toast("Kamera dihapus", esc(c.name)); }
  catch (e) { toast("Gagal", e.message, "err"); }
};

// ------------------------------------------------------------------ tombol semua
const all = (action, msg) => async () => { try { await api("/api/all", { method: "POST", body: { action } }); toast(msg, ""); } catch (e) { toast("Gagal", e.message, "err"); } };
$("#btn-start-all").onclick = all("start", "Semua kamera dimulai");
$("#btn-stop-all").onclick = all("stop", "Semua kamera dihentikan");
$("#btn-rec-all").onclick = all("record_on", "Rekam Excel & video dinyalakan untuk semua kamera");
$("#btn-norec-all").onclick = all("record_off", "Rekam dimatikan — hanya deteksi realtime");
$("#grid-cols").onchange = e => { $("#cam-grid").dataset.cols = e.target.value; try { localStorage.setItem("cols", e.target.value); } catch (x) { /* */ } };
try { const v = localStorage.getItem("cols"); if (v) { $("#grid-cols").value = v; $("#cam-grid").dataset.cols = v; } } catch (x) { /* */ }

// ------------------------------------------------------------------ data rekaman
async function loadData() {
  const box = $("#data-tree");
  box.innerHTML = '<div class="muted pad">Memuat…</div>';
  try {
    const j = await (await fetch("/api/data")).json();
    $("#disk-info").textContent = `Folder: ${j.root} · Sisa disk: ${j.disk_free} dari ${j.disk_total}`;
    if (!j.tree.length) { box.innerHTML = '<div class="empty show" style="display:block"><h2>Belum ada data</h2><p>Nyalakan saklar <b>Simpan Excel</b> atau <b>Video Bahaya</b> pada kamera untuk mulai merekam.</p></div>'; return; }
    const liveSes = new Set(lastCams.filter(c => c.session).map(c => `${c.folder}/${c.session}`));
    box.innerHTML = j.tree.map((cam, ci) => `
      <details class="data-cam" ${ci < 3 ? "open" : ""}>
        <summary><i data-i="cam"></i>${esc(cam.camera)} <span class="muted small">${cam.sessions.length} sesi</span></summary>
        ${cam.sessions.map(s => `
          <div class="session">
            <div class="session-h"><i data-i="folder" class="muted"></i><b>${esc(s.name)}</b>
              ${liveSes.has(s.path) ? '<span class="badge-live">SEDANG MEREKAM</span>' : ""}
              <span class="muted small">${s.files.length} file · ${s.n_video} video</span>
              <span class="spacer"></span>
              <button class="btn sm" data-open="${esc(s.path)}"><i data-i="folder"></i>Buka folder</button>
              ${liveSes.has(s.path) ? "" : `<button class="btn sm danger-ghost" data-del="${esc(s.path)}"><i data-i="trash"></i>Hapus</button>`}
            </div>
            <div class="files">${s.files.map(f => `
              <div class="file ${f.kind}"><i data-i="${f.kind === "excel" ? "sheet" : f.kind === "video" ? "video" : "file"}"></i>
                <span class="fname" title="${esc(f.path)}">${esc(f.path.split("/").slice(2).join("/"))}</span>
                <span class="fmeta">${f.size} · ${f.mtime}</span>
                ${f.kind === "video" ? `<button class="btn sm" data-play="${esc(f.path)}"><i data-i="play"></i>Putar</button>` : ""}
                <a class="btn sm" href="/data/${encodeURI(f.path)}?dl=1"><i data-i="download"></i>Unduh</a>
              </div>`).join("") || '<div class="muted small">Belum ada file (Excel ditulis setiap beberapa detik).</div>'}
            </div>
          </div>`).join("") || '<div class="pad muted">Belum ada sesi.</div>'}
      </details>`).join("");
    icons(box);
  } catch (e) { box.innerHTML = `<div class="pad red">Gagal memuat data: ${esc(e.message)}</div>`; }
}
$("#data-tree").addEventListener("click", async e => {
  const pl = e.target.closest("[data-play]"); if (pl) return playVideo(pl.dataset.play);
  const op = e.target.closest("[data-open]");
  if (op) { try { await api("/api/open_folder", { method: "POST", body: { path: op.dataset.open } }); } catch (x) { toast("Gagal membuka folder", x.message, "err"); } }
  const del = e.target.closest("[data-del]");
  if (del && await confirmBox("Hapus sesi?", `Folder <b>${esc(del.dataset.del)}</b> beserta Excel &amp; videonya akan dihapus <b>permanen</b>.`)) {
    try { await api("/api/data/delete", { method: "POST", body: { path: del.dataset.del } }); toast("Sesi dihapus", ""); loadData(); }
    catch (x) { toast("Gagal", x.message, "err"); }
  }
});
$("#btn-refresh-data").onclick = loadData;
$("#btn-open-root").onclick = async () => { try { await api("/api/open_folder", { method: "POST", body: {} }); } catch (x) { toast("Gagal membuka folder", x.message, "err"); } };
function playVideo(path) {
  $("#video-title").textContent = path.split("/").pop();
  $("#video-player").src = `/data/${encodeURI(path)}`;
  $("#video-dl").href = `/data/${encodeURI(path)}?dl=1`;
  openModal("#modal-video");
}
new MutationObserver(() => { if (!$("#modal-video").classList.contains("show")) { $("#video-player").pause(); } }).observe($("#modal-video"), { attributes: true });

// ------------------------------------------------------------------ pengaturan
function fillSettings() {
  const s = SYS.settings, f = $("#settings-form");
  ["pose_model", "imgsz", "lstm_model", "threshold", "conf", "window", "stride", "video_pre", "video_post",
    "video_max", "excel_save_every", "stream_fps"].forEach(k => { if (f.elements[k]) f.elements[k].value = s[k]; });
  ["half", "sound_alert", "autostart"].forEach(k => { f.elements[k].checked = !!s[k]; });
  const res = `${s.cam_width}x${s.cam_height}`;
  if (![...f.elements.cam_res.options].some(o => o.value === res)) f.elements.cam_res.add(new Option(res.replace("x", " × "), res));
  f.elements.cam_res.value = res;
  if (![...f.elements.pose_model.options].some(o => o.value === s.pose_model)) f.elements.pose_model.add(new Option(s.pose_model, s.pose_model));
  f.elements.pose_model.value = s.pose_model;
  $("#danger-checks").innerHTML = SYS.classes.filter(c => c !== "random").map(c =>
    `<label><input type="checkbox" value="${esc(c)}" ${s.danger_classes.includes(c) ? "checked" : ""}>${cname(c)}</label>`).join("");
  updateRangeVals();
}
function updateRangeVals() {
  $$(".val[data-for]").forEach(v => { v.textContent = `${Math.round($("#settings-form").elements[v.dataset.for].value * 100)}%`; });
}
$("#settings-form").addEventListener("input", updateRangeVals);
$("#btn-save-settings").onclick = async () => {
  const f = $("#settings-form"), num = k => Number(f.elements[k].value);
  const [w, h] = f.elements.cam_res.value.split("x").map(Number);
  const body = {
    pose_model: f.elements.pose_model.value, imgsz: num("imgsz"), lstm_model: f.elements.lstm_model.value,
    half: f.elements.half.checked, threshold: num("threshold"), conf: num("conf"), window: num("window"), stride: num("stride"),
    danger_classes: $$("#danger-checks input:checked").map(i => i.value),
    video_pre: num("video_pre"), video_post: num("video_post"), video_max: num("video_max"),
    excel_save_every: num("excel_save_every"), cam_width: w, cam_height: h, stream_fps: num("stream_fps"),
    sound_alert: f.elements.sound_alert.checked, autostart: f.elements.autostart.checked,
  };
  try {
    const j = await api("/api/settings", { method: "POST", body });
    SYS.settings = j.settings;
    $$(".cam").forEach(el => el.remove());  // gambar ulang kartu (tanda kelas berbahaya)
    renderLegend();
    toast("Pengaturan disimpan", j.note);
  } catch (e) { toast("Gagal menyimpan", e.message, "err"); }
};

// ------------------------------------------------------------------ mulai
async function init() {
  icons();
  try { SYS = await (await fetch("/api/system")).json(); }
  catch (e) { toast("Server tidak merespon", "Jalankan dulu Base Station (python basestation/app.py).", "err", 15000); setTimeout(init, 3000); return; }
  $("#chip-device").textContent = SYS.device.startsWith("cuda") ? `GPU · ${SYS.gpu || "CUDA"}` : SYS.device.toUpperCase();
  $("#chip-device").parentElement.title = `Model LSTM: ${SYS.lstm}`;
  renderLegend();
  pollOk = "first";
  poll();
}
function renderLegend() {
  $("#legend").innerHTML = SYS.classes.map(c => `<div class="legend-row"><span class="sw" style="background:${CLASS_COLOR[c]}"></span>${cname(c)}${SYS.settings.danger_classes.includes(c) ? '<span class="dtag">BERBAHAYA</span>' : '<span class="dtag" style="color:var(--muted)">NORMAL</span>'}</div>`).join("");
}
init();
