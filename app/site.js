"use strict";
const $ = id => document.getElementById(id);
const paths = {
  scan:"M8 3H4a1 1 0 0 0-1 1v4m13-5h4a1 1 0 0 1 1 1v4M3 16v4a1 1 0 0 0 1 1h4m8 0h4a1 1 0 0 0 1-1v-4M2 12h20",
  chart:"M4 3v17h17M9 15v-4m5 4V5m5 10V8",
  flask:"M9 3h6m-5 0v7L4 19q-1 2 2 2h12q3 0 2-2l-6-9V3m-7 12h10",
  help:"M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0M9 9a3 3 0 1 1 4 2.85q-1 .45-1 2.15m0 3v.1",
  down:"m6 9 6 6 6-6",left:"m15 6-6 6 6 6",right:"m9 6 6 6-6 6",
  full:"M8 3H3v5m13-5h5v5M3 16v5h5m8 0h5v-5",
  shuffle:"M3 6h2c7 0 7 12 14 12h2m-3-3 3 3-3 3M3 18h2c2 0 3-1 5-3m4-6c2-2 3-3 5-3h2m-3-3 3 3-3 3",
  image:"M5 3h14q2 0 2 2v14q0 2-2 2H5q-2 0-2-2V5q0-2 2-2M3 17l5-5 4 4 4-6 5 6M11 8a1.5 1.5 0 1 0-3 0 1.5 1.5 0 1 0 3 0",
  layers:"m2 7 10-5 10 5-10 5zM2 12l10 5 10-5M2 17l10 5 10-5",
  split:"M10 3v18m4-18v18M7 5H3v14h4m10-14h4v14h-4",
  zoom:"M18 10.5a7.5 7.5 0 1 1-15 0 7.5 7.5 0 1 1 15 0M16 16l5 5M7 10.5h7M10.5 7v7",
  move:"m8 8-4 4 4 4m8-8 4 4-4 4",
  close:"M6 6l12 12M6 18 18 6",
  target:"M21 12a9 9 0 1 1-18 0 9 9 0 1 1 18 0M12 1v5m0 12v5M1 12h5m12 0h5m-8 0a3 3 0 1 1-6 0 3 3 0 1 1 6 0"
};
function icon(key){
  return '<svg aria-hidden="true" width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="'+paths[key]+'"/></svg>';
}
document.querySelectorAll("[data-i]").forEach(i=>i.innerHTML=icon(i.dataset.i));
$("help").onclick=()=>$("info").showModal();
const pretty = s => s==="good" ? "Normal" : s==="broken_small" ? "Small break" :
  s==="broken_large" ? "Large break" : (s.charAt(0).toUpperCase()+s.slice(1)).replaceAll("_"," ");
const percent = v => (100*v).toFixed(1)+"%";
const dec = v => Math.abs(v)>=10 ? Number(v).toFixed(3) : Number(v).toFixed(4);
const unique = list => [...new Set(list)];
const src = (c,kind) => "/image/"+c.index+"/"+kind;
let data, cats, current, group, page, selected, running=false, foreign=null, live=null;
const saved = {}, lab = () => page==="lab";
const views = ["inspect","results","lab"];
const scores = () => live || (lab() ? current.pair : current.scores);
function options(el,items,value){
  el.replaceChildren(...items.map(([k,label])=>new Option(label,k)));
  el.value=value;
}
function message(text=""){
  $("message").textContent=text;
  $("message").hidden=!text;
}
function view(){
  const route=location.hash.slice(1);
  page=views.includes(route)?route:"inspect";
  document.querySelectorAll("nav a").forEach(a=>{
    if(a.hash==="#"+page) a.setAttribute("aria-current","page");
    else a.removeAttribute("aria-current");
  });
  $("work").hidden=page==="results";
  $("results").hidden=page!=="results";
  $("catBox").hidden=$("gallery").hidden=lab();
  $("labTitle").hidden=$("labControls").hidden=!lab();
  $("work").classList.toggle("lab",lab());
  $("mode").className="";
  $("mode").textContent="Saved predictions";
  message();
  if(page==="results"){
    $("mode").textContent="Saved evaluation";
    $("source").textContent="T4 · t4-002";
    results();
  }else{
    selected=lab()?"CAE-8":"PatchCore";
    choose(saved[page] || data.cases.find(c=>c.id===(lab()?"bottle/test/broken_large/013.png":"bottle/test/broken_small/000.png")));
    requestAnimationFrame(scrollState);
  }
}
function choose(c){
  if(!c) return;
  if(foreign) URL.revokeObjectURL(foreign);
  live=foreign=null;
  message();
  saved[page]=current=c;
  const all=data.cases.filter(x=>x.cat===c.cat);
  group=all.filter(x=>x.defect===c.defect);
  $("cat").value=c.cat;
  options($("defect"),unique(all.map(x=>x.defect)).sort((a,b)=>(b==="good")-(a==="good")).map(d=>[d,pretty(d)]),c.defect);
  options($("sample"),group.map(x=>[x.index,"Sample "+x.num]),c.index);
  $("source").textContent=c.id;
  for(const id of ["original","under"]) showImage($(id),src(c,"source"));
  $("original").alt=pretty(c.cat)+" · "+pretty(c.defect)+" "+c.num;
  $("photos").style.setProperty("--point","50% 50%");
  for(const b of $("strip").children) b.setAttribute("aria-pressed",b.dataset.cat===c.cat);
  if(!lab()) reveal();
  draw();
}
function showImage(img, path){
  if(img.getAttribute("src")===path && img.naturalWidth) return;
  img.style.visibility="hidden";
  img.onload=()=>{img.style.visibility="visible";};
  img.src=path;
}
function mask(){
  $("truth").disabled=!!foreign || current.defect==="good";
  for(const id of ["mask","secondMask"]){
    const img=$(id);
    img.hidden=$("truth").disabled || !$("truth").checked;
    if(!img.hidden) showImage(img,src(current,"mask"));
  }
}
function draw(){
  $("work").classList.toggle("external",!!foreign);
  $("externalTag").hidden=!foreign;
  mask();
  const byModel=scores(), models=Object.keys(byModel);
  const n=models.filter(m=>byModel[m].alert).length;
  $("count").textContent=n+" of "+models.length+" flagged";
  $("mode").textContent=live?"Live CPU inference":"Saved predictions";
  $("mode").classList.toggle("live",!!live);
  $("decTitle").textContent=lab()?"Bottleneck width":"Model decisions";
  $("reset").hidden=!live;
  $("rerun").hidden=!!foreign;
  $("models").replaceChildren(...models.map(name=>{
    const s=byModel[name], b=document.createElement("button");
    b.className="modelGrid";
    b.setAttribute("aria-pressed",name===selected);
    b.title="Show "+name+" map · "+s.score+" "+(s.alert?">":"≤")+" "+s.cutoff;
    b.innerHTML="<span>"+name+"</span><strong>"+dec(s.score)+"</strong><strong>"+dec(s.cutoff)+
      '</strong><span class="status '+(s.alert?"alert":"")+'">'+(s.alert?"Alert":"Clear")+"</span>";
    b.onclick=()=>{
      selected=name;
      for(const row of $("models").children) row.setAttribute("aria-pressed",row===b);
      focusMap();
    };
    return b;
  }));
  focusMap();
}
function focusMap(){
  const s=scores()[selected];
  const family=selected.startsWith("VAE")?"VAE":selected;
  $("mapTitle").textContent=selected+" heatmap";
  showImage($("heat"),live?s.map:src(current,data.families.indexOf(family)));
  $("heat").alt=selected+" anomaly map for "+$("original").alt;
  const bad=current.defect!=="good";
  const verdict=foreign?(s.alert?"Above cutoff":"Below or equal to cutoff"):
    bad?(s.alert?"Defect detected":"Defect missed"):(s.alert?"False alarm":"Normal image cleared");
  let text=s.hit!=null && bad ? (s.hit?"Peak inside":"Peak outside")+" the mask · Defect covers "+
    (100*current.area).toFixed(2)+"% of the image." : "This normal sample has no defect mask.";
  if(lab()){
    text="Mean of the 502 largest pixel errors. ";
    if(foreign) text+="External image. No ground truth is available.";
    else if(live) text+="Saved score "+dec(current.pair[selected].score)+". Decision "+
      (s.alert===current.pair[selected].alert?"matches":"differs from")+" the saved run.";
    else text+="The two widths use separate validation cutoffs.";
  }
  $("detail").innerHTML="<b>"+icon("target")+selected+" · "+verdict+"</b>"+text;
}
function category(cat){
  choose(cat==="bottle"?data.cases.find(c=>c.id==="bottle/test/broken_small/000.png"):
          data.cases.find(c=>c.cat===cat && c.defect!=="good"));
}
function step(dir){
  choose(group[(group.indexOf(current)+dir+group.length)%group.length]);
}
function gallery(){
  const strip=$("strip");
  for(const cat of cats){
    const b=document.createElement("button"), pic=new Image();
    b.dataset.cat=cat;
    pic.alt="";
    pic.src=src(data.cases.find(c=>c.cat===cat && c.defect==="good"),"thumb");
    b.append(pic,pretty(cat)); b.onclick=()=>category(cat);
    strip.append(b);
  }
  strip.onscroll=scrollState;
  $("forward").onclick=()=>strip.scrollBy({left:strip.clientWidth*.77});
  $("back").onclick=()=>strip.scrollBy({left:-strip.clientWidth*.77});
}
function reveal(){
  const row=$("strip"), b=row.querySelector('[aria-pressed="true"]');
  if(!b || row.scrollWidth<=row.clientWidth) return;
  const diff=b.getBoundingClientRect().left-row.getBoundingClientRect().left;
  if(diff<0 || diff+b.offsetWidth>row.clientWidth) row.scrollTo({left:row.scrollLeft+diff-row.clientWidth/2+b.offsetWidth/2,behavior:"instant"});
}
function scrollState(){
  const row=$("strip");
  $("back").disabled=row.scrollLeft<2;
  $("forward").disabled=row.scrollLeft+row.clientWidth>=row.scrollWidth-2;
}
function toggle(key,pressed){
  $(key).setAttribute("aria-pressed",pressed);
  $("photos").classList.toggle(key,pressed);
  if(key==="split"){
    $("divider").hidden=$("grip").hidden=!pressed;
    $("divider").value=50;
    $("divider").oninput();
  }
  if(pressed) toggle(key==="split"?"zoom":"split",false);
}
function controls(){
  $("cat").onchange=e=>category(e.target.value);
  $("defect").onchange=e=>choose(data.cases.find(c=>c.cat===current.cat && c.defect===e.target.value));
  $("sample").onchange=e=>choose(data.cases[e.target.value]);
  $("next").onclick=()=>step(1); $("prev").onclick=()=>step(-1);
  $("random").ariaLabel="Random sample in this category";
  $("random").onclick=()=>{
    const choices=data.cases.filter(c=>c.cat===current.cat && c!==current);
    choose(choices[Math.floor(Math.random()*choices.length)]);
  };
  $("truth").onchange=mask;
  $("divider").onkeydown=e=>e.stopPropagation();
  for(const key of ["zoom","split"]) $(key).onclick=()=>toggle(key,$(key).getAttribute("aria-pressed")!=="true");
  $("divider").oninput=()=>$("photos").style.setProperty("--at",$("divider").value+"%");
  $("photos").onpointermove=$("photos").onpointerdown=e=>{
    if(!e.target.matches(".photo") || !$("photos").classList.contains("zoom")) return;
    const r=e.target.getBoundingClientRect();
    $("photos").style.setProperty("--point",100*(e.clientX-r.left)/r.width+"% "+100*(e.clientY-r.top)/r.height+"%");
  };
  $("full").hidden=!document.fullscreenEnabled;
  $("full").onclick=async()=>{
    try{ if(document.fullscreenElement) await document.exitFullscreen(); else await document.documentElement.requestFullscreen(); }
    catch{ message("Full screen is unavailable in this browser."); }
  };
  document.onkeydown=e=>{
    if(foreign || $("info").open || page==="results" || e.target.matches("select,input") || e.altKey || e.metaKey || e.ctrlKey) return;
    if(e.key==="ArrowRight" || e.key==="ArrowLeft"){e.preventDefault();step(e.key==="ArrowRight"?1:-1);}
  };
  window.onresize=()=>{scrollState();if(page==="inspect") reveal();};
  $("scope").onchange=$("measure").onchange=results;
  $("reset").onclick=()=>choose(current);
  $("rerun").onclick=()=>run(null);
  $("upload").onclick=()=>$("file").click();
  $("file").onchange=e=>{if(e.target.files.length) run(e.target.files[0]);e.target.value="";};
  $("upload").disabled=$("rerun").disabled=!data.torch;
  $("availability").textContent=data.torch?
    "Run this sample or choose a top-down Bottle photo. PNG or JPEG, up to 10 MB and 12 MP. Images stay in memory.":
    "Saved maps are available. To enable CPU inference, start the server with PyTorch installed. See app/README.md.";
}
async function run(file){
  if(running) return;
  if(file && (file.size>10000000 || !["image/png","image/jpeg"].includes(file.type))){
    message("Choose a PNG or JPEG up to 10 MB.");return;
  }
  const initial=current;
  running=$("upload").disabled=$("rerun").disabled=true;
  message("Running CAE-16 and CAE-8 locally…");
  try{
    const body=file || await (await fetch(src(initial,"source"))).blob();
    const res=await fetch("/live",{method:"POST",body});
    if(!res.ok) throw Error();
    const out=await res.json();
    if(!lab() || initial!==current) return;
    if(file){
      if(foreign) URL.revokeObjectURL(foreign);
      foreign=URL.createObjectURL(file);
      $("source").textContent="External Bottle image";
      for(const id of ["original","under"]) showImage($(id),foreign);
      $("original").alt="External Bottle image";
    }
    live=out;
    draw();
    message();
  }catch{
    if(lab() && current===initial) message("CPU run failed. Check the weights, PyTorch installation and image dimensions. The displayed scores are unchanged.");
  }finally{
    running=$("upload").disabled=$("rerun").disabled=false;
  }
}
function table(parent,head,rows){
  $(parent).innerHTML="<table><thead><tr>"+head.map(s=>'<th scope="col">'+s+'</th>').join("")+
    "</tr></thead><tbody>"+rows.map(([name,...cells])=>'<tr><th scope="row">'+name+"</th>"+cells.join("")+"</tr>").join("")+"</tbody></table>";
}
function results(){
  const cat=$("scope").value, b=data.bench[cat], metric=$("measure").value;
  $("scopeTitle").textContent=cat==="All"?"15 categories · 1,725 test images":pretty(cat)+" · "+
      data.cases.filter(c=>c.cat===cat).length+" test images";
  const metrics=["image_auroc","image_ap","pixel_auroc","pixel_ap","f1","recall","fpr","median_ms","p95_ms"];
  table("scores",["Model","Image AUROC","Image AP","Pixel AUROC","Pixel AP","F1","Recall","False alarms","Median","P95"],
    data.models.map(m=>[m,...metrics.map(k=>{
      const ms=k.endsWith("_ms"), best=ms || k==="fpr"?Math.min:Math.max;
      const v=b[m][k], top=v===best(...data.models.map(other=>b[other][k]));
      return '<td class="'+(top?"best":"")+'">'+(ms?v.toFixed(3)+" ms":percent(v))+"</td>";
    })]));
  $("method").textContent=(cat==="All"?"Each category has equal weight in the quality metrics. Timing pools 5,175 calls per model. ":"Timing covers three passes per model. ")+
    "Tesla T4, one prepared image per call. False alarms are measured on normal test images. Both VAE scores use the same heatmap.";
  table("matrix",["Category",...data.models],cats.map((c,i)=>[
    '<button data-row="'+i+'">'+pretty(c)+'</button>',...data.models.map(m=>{
      const v=data.bench[c][m][metric];
      return '<td style="background:rgba(53,79,213,'+v*.28+')">'+percent(v)+'</td>';
    })]));
  $("matrix").querySelectorAll("button").forEach(b=>b.onclick=()=>{
    $("scope").value=cats[b.dataset.row];results();$("results").scrollIntoView();
  });
}
async function start(){
  const response=await fetch("/study");
  if(!response.ok) throw Error();
  data=await response.json();
  data.cases.forEach((c,index)=>{
    const [cat,,defect,file]=c.id.split("/");
    Object.assign(c,{cat,defect,index,num:file.split(".")[0]});
  });
  cats=unique(data.cases.map(c=>c.cat)).sort();
  document.documentElement.style.setProperty("--palette","linear-gradient(to right,"+data.palette.map(x=>"#"+x).join(",")+")");
  options($("cat"),cats.map(c=>[c,pretty(c)]),"bottle");
  options($("scope"),[["All","All categories"],...cats.map(c=>[c,pretty(c)])],"All");
  table("paired",["Model","False alarms","Detected","Missed","Image AUROC","Pixel AUROC","F1"],data.pair.map(r=>[r.model,
    ...[r.false_alarms+" / 20",r.detected+" / 63",r.missed+" / 63",percent(r.image_auroc),percent(r.pixel_auroc),percent(r.f1)].map(v=>"<td>"+v+"</td>")]));
  for(const image of document.querySelectorAll(".photo img")){
    image.onerror=()=>message("Could not open the image or map. Check that the dataset and exports are present.");
  }
  gallery();controls();view();
  window.onhashchange=view;
}
start().catch(e=>{console.error(e);message("Could not load the study. Start python app/server.py from the project root and open http://127.0.0.1:8765.");});
