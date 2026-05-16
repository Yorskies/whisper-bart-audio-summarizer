// Tabs
const tabBtns = document.querySelectorAll('.tab-btn');
const tabContents = document.querySelectorAll('.tab-content');
tabBtns.forEach(btn => {
  btn.addEventListener('click', () => {
    tabBtns.forEach(b => b.classList.remove('active'));
    tabContents.forEach(c => c.classList.remove('active'));
    btn.classList.add('active');
    document.getElementById('tab-' + btn.dataset.tab).classList.add('active');
  });
});

// Loading overlay helpers
const loadingEl = document.getElementById('loading');
function showLoading(){ loadingEl.classList.remove('hidden'); }
function hideLoading(){ loadingEl.classList.add('hidden'); }

// Upload form & dropzone
const dz = document.getElementById('dropzone');
const fileInput = document.getElementById('fileInput');
const fileInfo = document.getElementById('fileInfo');
const fiName = document.getElementById('fiName');
const fiSize = document.getElementById('fiSize');

function formatBytes(bytes){
  if(bytes === 0) return '0 B';
  const k = 1024, sizes = ['B','KB','MB','GB','TB'];
  const i = Math.floor(Math.log(bytes) / Math.log(k));
  return parseFloat((bytes / Math.pow(k, i)).toFixed(2)) + ' ' + sizes[i];
}

function setFileInfo(file){
  if(!file){ fileInfo.classList.add('hidden'); return; }
  fiName.textContent = file.name;
  fiSize.textContent = formatBytes(file.size);
  fileInfo.classList.remove('hidden');
}

dz.addEventListener('click', () => fileInput.click());
dz.addEventListener('keydown', (e) => { if(e.key === 'Enter' || e.key === ' ') fileInput.click(); });
dz.addEventListener('dragover', (e) => { e.preventDefault(); dz.classList.add('hover'); });
dz.addEventListener('dragleave', () => dz.classList.remove('hover'));
dz.addEventListener('drop', (e) => {
  e.preventDefault(); dz.classList.remove('hover');
  const file = e.dataTransfer.files?.[0]; if(file){ fileInput.files = e.dataTransfer.files; setFileInfo(file); }
});
fileInput.addEventListener('change', () => setFileInfo(fileInput.files?.[0]));

document.getElementById('clearUpload').addEventListener('click', () => {
  fileInput.value = '';
  setFileInfo(null);
});

// Submit upload: just show loading, let browser navigate
const uploadForm = document.getElementById('uploadForm');
uploadForm.addEventListener('submit', (e) => {
  if(!fileInput.files || fileInput.files.length === 0){
    alert('Pilih file audio terlebih dahulu.');
    e.preventDefault();
    return;
  }
  showLoading();
});

// Recorder
let mediaRecorder = null;
let recChunks = [];
let recTimer = null;
let recSec = 0;

const btnRec = document.getElementById('btnRec');
const btnStop = document.getElementById('btnStop');
const recDot = document.getElementById('recDot');
const recTimerEl = document.getElementById('recTimer');
const recViz = document.getElementById('recViz');

function tick(){
  recSec++;
  const mm = String(Math.floor(recSec/60)).padStart(2,'0');
  const ss = String(recSec%60).padStart(2,'0');
  recTimerEl.textContent = `${mm}:${ss}`;
}

function setRecUI(active){
  document.querySelector('.recorder').classList.toggle('rec-on', active);
  btnRec.disabled = active;
  btnStop.disabled = !active;
}

btnRec.addEventListener('click', async () => {
  try{
    const stream = await navigator.mediaDevices.getUserMedia({audio:true});
    recChunks = [];
    mediaRecorder = new MediaRecorder(stream, { mimeType: 'audio/webm' });
    mediaRecorder.ondataavailable = e => { if(e.data && e.data.size>0) recChunks.push(e.data); };
    mediaRecorder.onstop = async () => {
      const blob = new Blob(recChunks, {type: 'audio/webm'});
      await sendRecording(blob);
      // stop tracks
      stream.getTracks().forEach(t => t.stop());
    };
    mediaRecorder.start(250);
    recSec = 0; recTimerEl.textContent = '00:00';
    recTimer = setInterval(tick, 1000);
    setRecUI(true);
  }catch(err){
    console.error(err);
    alert('Gagal mengakses mikrofon. Cek izin browser.');
  }
});

btnStop.addEventListener('click', () => {
  try{
    if(mediaRecorder && mediaRecorder.state !== 'inactive'){
      mediaRecorder.stop();
    }
  }catch(e){}
  if(recTimer){ clearInterval(recTimer); recTimer = null; }
  setRecUI(false);
  showLoading();
});

async function sendRecording(blob){
  // POST ke /record-audio/ sebagai multipart
  const fd = new FormData();
  fd.append('audio_data', blob, 'recorded_audio.webm');
  try{
    const resp = await fetch('/record-audio/', { method:'POST', body: fd });
    const html = await resp.text();
    // render halaman hasil
    document.open(); document.write(html); document.close();
  }catch(err){
    console.error(err);
    hideLoading();
    alert('Gagal mengirim rekaman.');
  }
}

// Subtle breathing for bars when recording
let rafId = null;
function animateBars(){
  const bars = Array.from(recViz.children);
  let t0 = performance.now();
  function loop(now){
    const t = (now - t0) / 1000;
    bars.forEach((b, i) => {
      const h = 8 + (Math.sin(t*2 + i*0.6)*0.5 + 0.5) * 38;
      b.style.height = `${h}px`;
    });
    rafId = requestAnimationFrame(loop);
  }
  loop(t0);
}
animateBars();
