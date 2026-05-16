(function(){
  function qs(sel){ return document.querySelector(sel); }
  function qsa(sel){ return Array.from(document.querySelectorAll(sel)); }

  async function copyText(str){
    try{
      await navigator.clipboard.writeText(str);
      toast('Tersalin ke clipboard ✅');
    }catch(e){
      const ta = document.createElement('textarea');
      ta.value = str; document.body.appendChild(ta);
      ta.select(); document.execCommand('copy'); ta.remove();
      toast('Tersalin ke clipboard ✅');
    }
  }

  function toast(msg){
    let t = document.createElement('div');
    t.className = 'toast';
    t.textContent = msg;
    Object.assign(t.style,{
      position:'fixed', left:'50%', bottom:'26px', transform:'translateX(-50%)',
      background:'rgba(15,22,45,.92)', border:'1px solid #1b2550', color:'#eef2ff',
      padding:'10px 14px', borderRadius:'12px', zIndex:60,
      boxShadow:'0 10px 30px rgba(0,0,0,.35)'
    });
    document.body.appendChild(t);
    setTimeout(()=>{ t.style.opacity='0'; t.style.transition='opacity .3s'; }, 1400);
    setTimeout(()=> t.remove(), 1800);
  }

  function buildTranscriptText(){
    const rows = qsa('#transcriptBox .seg-row');
    const lines = [];
    rows.forEach(r=>{
      const pill = r.querySelector('.pill')?.textContent?.trim() || 'SPK';
      const ts = r.querySelector('.time')?.textContent?.trim() || '';
      const tx = r.querySelector('.seg-text')?.textContent?.trim() || '';
      lines.push(`${pill} ${ts} ${tx}`);
    });
    return lines.join('\n');
  }

  function copySummary(){
    const raw = qs('#summaryRaw')?.innerText?.trim() || '';
    const bullets = qsa('#summaryBullets li').map(li => '- ' + li.innerText.trim());
    copyText([raw, '', ...bullets].join('\n'));
  }

  function copyTranscript(){
    copyText(buildTranscriptText());
  }

  // Optional: public API to toggle loading overlay
  window.TFBI = {
    showLoading(){ qs('#loading')?.classList.remove('hidden'); },
    hideLoading(){ qs('#loading')?.classList.add('hidden'); }
  };

  // Bind buttons
  qs('#copySummary')?.addEventListener('click', copySummary);
  qs('#copyTranscript')?.addEventListener('click', copyTranscript);
})();
