const diskColors=[[15,39,57],[25,76,100],[21,133,143],[90,202,178],[247,226,146]];
function densityColor(fraction) {
  const index=4*Math.max(0,Math.min(1,fraction));
  const n=Math.min(3,Math.floor(index)), t=index-n;
  return diskColors[n].map((c,j)=>Math.round(c+(diskColors[n+1][j]-c)*t));
}

/* Draw a map of whole triangle shapes, with orientation and size integrated out. */
function waveLab(config) {
  "use strict";
  const el=id=>document.getElementById(id);
  const model=triangleWave(config);
  const canvas=el("waveMap"), ctx=canvas.getContext("2d");
  const {width,height}=canvas;
  const cursor=el("waveCursor"), plot=el("beatPlot");
  const seek=el("waveSeek");
  const reduced=window.matchMedia("(prefers-reduced-motion: reduce)");
  const radios=[...document.querySelectorAll('[name="phase"]')];
  const pct=p=>(100*p).toFixed(2)+"%";
  let phase=Number(radios.find(r=>r.checked).value), time=0, selected=[1,1,1], orbitName="";
  let grid, lastSignal;

  function prepare() {
    const size=width*height, image=ctx.createImageData(width,height);
    const still=new Float32Array(size), beat=new Float32Array(size);
    let brightest=0, dimmest=Infinity;
    for(let row=0;row<height;row++) {
      const v=(row+.5)/height;
      for(let col=0;col<width;col++) {
        const u=(col+.5)/width;
        if ((u-.5)**2+(v-.5)**2>.25) continue;
        const k=row*width+col;
        const [a,b]=model.components(...model.locate(u,v));
        still[k]=a; beat[k]=b; image.data[4*k+3]=255;
        brightest=Math.max(brightest,a+Math.abs(b));
        dimmest=Math.min(dimmest,a-Math.abs(b));
      }
    }
    // One logarithmic color scale shared by all frames and preparations.
    const palette=Array.from({length:4097},(_,i)=>{
      const value=Math.max(dimmest,brightest*i/4096);
      return densityColor(Math.log(value/dimmest)/Math.log(brightest/dimmest));
    });
    grid={image,still,beat,palette,scale:4096/brightest};
  }
  function color(signal) {
    if (!grid || signal===lastSignal) return;
    lastSignal=signal;
    const {image,still,beat,palette,scale}=grid, bytes=image.data;
    for(let i=0;i<still.length;i++) {
      if (!bytes[4*i+3]) continue;
      const c=palette[Math.round(Math.min(4096,Math.max(0,scale*(still[i]+signal*beat[i]))))];
      bytes[4*i]=c[0]; bytes[4*i+1]=c[1]; bytes[4*i+2]=c[2];
    }
    ctx.putImageData(image,0,0);
  }
  new IntersectionObserver(([entry],observer)=>{
    if (!entry.isIntersecting) return;
    observer.disconnect();
    prepare();
    color(model.stats(time,phase).signal);
  },{rootMargin:"220px"}).observe(canvas);

  function inspect(shape) {
    selected=shape;
    const [u,v]=model.point(shape);
    const gain=2*(1-(2*u-1)**2);
    el("shapeGain").textContent="A unit push adds "+Math.max(0,gain).toFixed(2)+
      " to the rightward speed on this disk.";
    el("shapeWarning").hidden=true;
    el("shapeSelection").setAttribute("transform","translate("+u*400+" "+v*400+")");
    const points=model.vertices(shape);
    const xs=points.map(a=>a[0]), ys=points.map(a=>a[1]);
    const mid=a=>(Math.max(...a)+Math.min(...a))/2;
    const scale=Math.min(108/(Math.max(...xs)-Math.min(...xs)),72/(Math.max(...ys)-Math.min(...ys)));
    const pts=points.map(([x,y])=>[78+scale*(x-mid(xs)),59+scale*(y-mid(ys))]);
    el("sampleFace").setAttribute("d","M"+pts.map(r=>r.join(" ")).join("L")+"Z");
    pts.forEach(([x,y],i)=>{
      const g=el("sample"+"ABC"[i]);
      g.setAttribute("transform","translate("+x+" "+y+")");
      const text=g.querySelector("text");
      text.setAttribute("x",[-10,10,0][i]); text.setAttribute("y",[16,16,-10][i]);
    });
    const lengths=shape.map(k=>k/(shape[0]+shape[1]+shape[2]));
    const near=Math.abs(lengths[0]-lengths[1])<.00001?"Same distance":
      (lengths[0]>lengths[1]?"C nearer A":"C nearer B");
    el("shapeReport").textContent=near+".";
    el("shapePreview").setAttribute("aria-label","Selected triangle. "+near+
      ". Fractions of perimeter. "+["BC","AC","AB"].map((s,i)=>s+" "+pct(lengths[i])).join(", "));
  }
  function pick(e) {
    const box=cursor.getBoundingClientRect();
    inspect(model.locate((e.clientX-box.left)/box.width,(e.clientY-box.top)/box.height));
  }
  cursor.addEventListener("pointerdown",e=>{
    if (e.button!==0) return;
    cursor.setPointerCapture(e.pointerId);
    pick(e);
  });
  cursor.addEventListener("pointermove",e=>{ if (cursor.hasPointerCapture(e.pointerId)) pick(e); });
  cursor.addEventListener("keydown",e=>{
    const delta={ArrowUp:[0,-1],ArrowDown:[0,1],ArrowLeft:[-1,0],ArrowRight:[1,0]}[e.key];
    if (e.key==="Home") inspect([1,1,1]);
    else if (delta) {
      const [u,v]=model.point(selected);
      inspect(model.locate(u+delta[0]*.03,v+delta[1]*.03));
    } else return;
    e.preventDefault();
  });
  inspect(selected);

  const plotX=t=>40+29*t, plotY=p=>55-280*(p-.5);
  function curve() {
    let d="";
    for(let i=0;i<=204;i++) {
      const t=i/20;
      d+=(i?"L":"M")+plotX(t).toFixed(2)+" "+plotY(model.stats(t,phase).a).toFixed(2);
    }
    el("waveCurve").setAttribute("d",d);
    plot.setAttribute("aria-label",phase===0 ? "The mixture stays at fifty percent." :
      "One probability cycle. After the start C is more likely to be nearer "+(phase===1?"A":"B")+".");
    el("waveFormula").textContent=phase===0?"P = ½":
      "P ≈ ½ "+(phase===1?"+":"−")+" 0.1364 sin(0.619 t)";
    el("phaseStory").textContent=phase===0?
      "Equal mixing cancels the interference. Symmetry keeps the odds exactly equal. The approximate map stays still, though the exact density can change.":
      "P is the chance that AC is shorter than BC. The two parts of the wave interfere as their phases change. Flipping the sign swaps which side gains probability.";
  }
  function paint(t) {
    time=t;
    const {signal,a,b,error}=model.stats(t,phase);
    color(signal);
    el("waveA").textContent=pct(a);
    el("waveB").textContent=pct(b);
    el("wavePoint").setAttribute("cx",plotX(t));
    el("wavePoint").setAttribute("cy",plotY(a));
    el("waveNow").setAttribute("d","M"+plotX(t)+" 13V97");
    // Include the maximum rounding of a percentage displayed to two decimals.
    el("waveBound").textContent=error===0 ? "Equal odds by symmetry." :
      "Error ≤ "+(Math.ceil(10000*error+.5)/100).toFixed(2)+" percentage points at this time.";
  }
  curve();
  const clock=playback({stage:canvas,seek,play:el("wavePlay"),jump:el("waveZero"),
    output:el("waveTime"),reduced,speed:()=>.84,paint,label:"wave"});
  clock.duration(model.horizon);
  radios.forEach(radio=>radio.addEventListener("change",()=>{
    phase=Number(radio.value);
    curve();
    clock.scrub(time);
  }));
  el("wavePeak").addEventListener("click",()=>clock.scrub(model.peak));
  el("waveOpposite").addEventListener("click",()=>clock.scrub(3*model.peak));
  el("waveCsv").addEventListener("click",()=>{
    const lines=["t,P_AC_shorter_plus_i,P_AC_shorter_minus_i,P_mixture,error_radius"];
    for(let i=0;i<=510;i++) {
      const row=model.stats(i/50,1);
      lines.push([i/50,row.a,row.b,.5,row.error].join(","));
    }
    saveTable("triangle-wave",lines);
  });

  let frames, currentPlane;
  function mark(plane) {
    currentPlane=plane;
    const dot=el("orbitMarker");
    if (!el("waveTrace").checked) return;
    const [u,v]=model.point(plane.lengths);
    dot.setAttribute("cx",400*u);
    dot.setAttribute("cy",400*v);
  }
  function trace() {
    const enabled=el("waveTrace").checked;
    el("traceNote").hidden=!enabled;
    el("traceNote").textContent=orbitName+" · The white dot follows the 3D clock, independent of quantum time.";
    el("orbitMarker").setAttribute("visibility",enabled ? "visible" : "hidden");
    if (enabled && currentPlane) mark(currentPlane);
    const path=enabled ? frames.map(({plane},i)=>{
      const [u,v]=model.point(plane.lengths);
      return (i?"L":"M")+(400*u).toFixed(2)+" "+(400*v).toFixed(2);
    }).join("") : "";
    el("orbitOutline").setAttribute("d",path);
  }
  el("waveTrace").addEventListener("change",trace);
  function connect(tryPush) {
    el("launchShape").addEventListener("click",()=>{
      if (!tryPush(1,0,model.vertices(selected))) {
        el("shapeWarning").textContent="Two bodies are too close for this step size. Select a shape farther from a meeting point.";
        el("shapeWarning").hidden=false;
        return;
      }
      clock.scrub(time);
      el("waveTrace").checked=true;
      trace();
      el("shapeWarning").hidden=true;
    });
  }
  return {mark,connect,path(sample,name){ frames=sample; orbitName=name; trace(); }};
}
