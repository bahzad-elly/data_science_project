(function(){
  const secs=[...document.querySelectorAll("section")], links=[...document.querySelectorAll(".side a[data-s]")];
  function show(id){ if(!secs.some(s=>s.id===id)) id="overview";
    secs.forEach(s=>s.classList.toggle("show",s.id===id)); links.forEach(a=>a.classList.toggle("active",a.dataset.s===id)); window.scrollTo(0,0); }
  links.forEach(a=>a.addEventListener("click",e=>{e.preventDefault(); history.replaceState(null,"","#"+a.dataset.s); show(a.dataset.s);}));
  show(location.hash.slice(1)||"overview");

  // scenario pills (comparison)
  document.querySelectorAll("[data-scn]").forEach(b=>b.addEventListener("click",()=>{
    document.querySelectorAll("[data-scn]").forEach(x=>x.classList.toggle("on",x===b));
    ["E2","R","E4"].forEach(s=>{document.getElementById("cvimg-"+s).style.display=s===b.dataset.scn?"block":"none";document.getElementById("cvtab-"+s).style.display=s===b.dataset.scn?"block":"none";});
  }));
  // EDA picker
  document.querySelectorAll("[data-eda]").forEach(b=>b.addEventListener("click",()=>{
    document.querySelectorAll("[data-eda]").forEach(x=>x.classList.toggle("on",x===b));
    document.querySelectorAll(".edaitem").forEach(x=>x.style.display=x.id==="eda-"+b.dataset.eda?"block":"none");
  }));

  // prediction
  const form=document.getElementById("pf"), out=document.getElementById("result"); let example=null;
  const esc=s=>String(s).replace(/[&<>]/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;"}[c]));
  function payload(){ const o={}; new FormData(form).forEach((v,k)=>o[k]=v); o.Weekend=form.elements.Weekend.checked?1:0; if(example) o._example=1; return o; }
  async function predict(){
    form.querySelectorAll("input").forEach(i=>i.classList.remove("bad"));
    const r=await fetch("/api/predict",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(payload())});
    const j=await r.json().catch(()=>({ok:false,errors:["Unexpected server response"]}));
    if(!j.ok){ out.innerHTML='<h2 class="err">Please correct the input</h2><ul class="clean">'+j.errors.map(e=>"<li>"+esc(e)+"</li>").join("")+"</ul>";
      j.errors.forEach(e=>{ const m=Object.keys(form.elements).find(k=>isNaN(k)&&e.toLowerCase().startsWith((form.elements[k].dataset.lab||"").toLowerCase())&&form.elements[k].dataset.lab); if(m) form.elements[m].classList.add("bad"); }); return; }
    const pct=Math.min(100,Math.max(0,j.score*100));
    out.innerHTML='<div class="res"><div class="big">'+j.score.toFixed(3)+' <small style="font-size:14px;color:#64748B;font-weight:400">model score (0–1) · not a calibrated probability</small></div>'+
      '<div class="gauge"><div class="mk" style="left:'+(j.threshold*100)+'%"><span>threshold '+j.threshold+'</span></div><div class="dot" style="left:'+pct+'%"></div></div>'+
      '<div class="dec '+(j.flagged?'yes':'no')+'">'+(j.flagged?'Purchase likely — score ≥ '+j.threshold:'Purchase not flagged — score < '+j.threshold)+'</div>'+
      '<p class="caption">Context from the held-out test set: among sessions scoring ≥ '+j.threshold+', '+Math.round(j.context.precision*100)+' % actually bought (precision) and '+Math.round(j.context.recall*100)+
      ' % of all buyers scored above it (recall); the overall purchase rate is '+(j.context.base_rate*100).toFixed(1)+' %. A flagged session is far from certain to buy.</p>'+
      (j.from_training_example?'<div class="note warn"><b>Training example:</b> these inputs are a real training session, which the model has seen, so its score is optimistic.</div>':'')+
      (j.warnings.length?'<div class="note warn"><b>Warnings</b><ul class="clean">'+j.warnings.map(w=>"<li>"+esc(w)+"</li>").join("")+"</ul></div>":"")+
      '<p class="caption">Limits: trained on completed sessions only; not validated for live prediction; PageValues is not an input; ExitRates/BounceRates availability at prediction time is uncertain.</p></div>';
  }
  form.addEventListener("submit",e=>{e.preventDefault(); predict();});
  form.addEventListener("input",()=>{example=null;});
  async function load(label){ const j=await (await fetch("/api/example?label="+label)).json();
    Object.entries(j.values).forEach(([k,v])=>{const el=form.elements[k]; if(!el) return; if(el.type==="checkbox") el.checked=!!v; else el.value=v;}); example=true;
    out.innerHTML='<p class="caption">Loaded a real <b>training</b> session (actual outcome: '+j.actual+'). Press <b>Predict</b>.</p>'; }
  document.getElementById("ex1").addEventListener("click",()=>load(1)); document.getElementById("ex0").addEventListener("click",()=>load(0));
})();
// optional demo link: /?demo=buyer#predict loads a training example and predicts (used for screenshots / a quick demo)
(async function(){ const d=new URLSearchParams(location.search).get("demo"); if(!d) return; await new Promise(r=>setTimeout(r,200));
  document.getElementById(d==="buyer"?"ex1":"ex0").click(); await new Promise(r=>setTimeout(r,900)); document.getElementById("pf").requestSubmit(); })();
