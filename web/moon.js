/* An independent check. Both predictions run to completion before we
 * read a single one of the 30 later Horizons positions. */
function moonLab(config) {
  "use strict";
  const {initial,check,residuals}=config;
  const math=triangleModel(), {add,sub,mul,norm,cross}=math;
  const frames=math.january(initial), references=[frames[0].three,...check];
  const axis=cross(frames[0].three,sub(initial.v[2],initial.v[1]));
  const el=id=>document.getElementById(id);
  const checks=[...document.querySelectorAll("#moon [data-day]")];
  const canvas=el("moonSky"),ctx=canvas.getContext("2d");
  const scene=orbitScene(canvas,math,()=>{if (!pending) pending=requestAnimationFrame(render);});
  const colors={three:"#76edd0",two:"#ffab74"};
  let close=false,gap=false,index=frames.length-1,pending=0,day=-1;
  const option=el("extraPlanet");
  function distance(m) {
    if (m===0) return "0 m";
    if (m<.01) return (1000*m).toFixed(2)+" mm";
    if (m<1) return (100*m).toFixed(2)+" cm";
    return m.toLocaleString("en-US",{maximumFractionDigits:2,minimumFractionDigits:2})+" m";
  }
  function scoreSelection() {
    const p=residuals[option.value][day];
    el("planetShift").textContent=distance(norm(sub(p,residuals.three[day])));
    el("planetError").textContent=distance(norm(p));
  }

  // The origin is the contemporaneous JPL state. Each point is a daily
  // three-dimensional difference, in metres. Lines only connect samples.
  function drawOffsets() {
    const points=residuals[option.value], origin=[0,0,0];
    const radius=Math.max(...points.map(p=>norm(p)));
    const project=scene.projection(origin,radius*1.22);
    const dot=(p,size,color)=>{
      const [x,y]=project(p);
      ctx.beginPath(); ctx.arc(x,y,size,0,Math.PI*2);
      ctx.fillStyle=color; ctx.fill();
    };
    // Orient the three rings in the reference coordinate planes.
    ctx.lineWidth=1;
    for(let k=0;k<3;k++) {
      ctx.beginPath();
      for(let i=0;i<=100;i++) {
        const t=i*Math.PI/50, p=[0,0,0];
        p[k]=radius*Math.cos(t); p[(k+1)%3]=radius*Math.sin(t);
        const [x,y]=project(p);
        if (i) ctx.lineTo(x,y); else ctx.moveTo(x,y);
      }
      ctx.strokeStyle="#9fc5d044"; ctx.stroke();
    }
    const [cx,cy]=project(origin), [px,py]=project(points[day]);
    ctx.strokeStyle=colors.two;ctx.setLineDash([4,4]);
    ctx.beginPath();ctx.moveTo(cx,cy);ctx.lineTo(px,py);ctx.stroke();ctx.setLineDash([]);
    ctx.beginPath();
    for(let i=0;i<points.length;i++){
      const [x,y]=project(points[i]);
      if (i) ctx.lineTo(x,y); else ctx.moveTo(x,y);
    }
    ctx.strokeStyle="#75e6cf60";ctx.stroke();
    for(let i=1;i<points.length;i++) dot(points[i],i===day ? 5.5 : 2.25,i<=day ? colors.three : "#58988e");
    dot(origin,3.3,"white");
  }
  function km(x) {
    const digits=x===0 || x>=100 ? 0 : x<.1 ? 3 : 2;
    return x.toLocaleString("en-US",{minimumFractionDigits:digits,maximumFractionDigits:digits})+" km";
  }

  function render() {
    pending=0;
    if (!canvas.clientWidth) return;
    if (gap) {drawOffsets();return;}
    const current=frames[index];
    const target=close ? mul(add(current.three,current.two),.5) : [0,0,0];
    const span=close ? 42000 : 475000;
    const project=scene.projection(target,span);
    function circle(p,radius,color,ring=false) {
      if (norm(sub(p,target))>2.6*span) return;
      const [x,y]=project(p);
      ctx.beginPath();ctx.arc(x,y,radius,0,Math.PI*2);
      if (ring) {ctx.strokeStyle=color;ctx.lineWidth=2;ctx.stroke();}
      else {ctx.fillStyle=color;ctx.fill();}
    }
    for (const model of ["two","three"]) {
      let started=false;
      ctx.beginPath();
      for (let i=close ? Math.max(index-288,0) : 0;i<=index;i+=4) {
        const p=frames[i][model];
        if (norm(sub(p,target))>2.6*span) {started=false;continue;}
        const [x,y]=project(p);
        if (!started) ctx.moveTo(x,y);
        else ctx.lineTo(x,y);
        started=true;
      }
      ctx.lineWidth=model==="two" ? 1.65 : 2;
      ctx.strokeStyle=colors[model]+"c7";
      ctx.setLineDash(model==="two" ? [4,4] : []);
      ctx.stroke();
    }
    ctx.setLineDash([]);
    const markers=close ? references.slice(Math.max(0,day-3),day+1) : references;
    for (const p of markers) circle(p,2.05,"#f6f8ff");
    if (!close) {
      const [x,y]=project(target);
      const blue=ctx.createRadialGradient(x-5,y-6,1,x,y,14);
      blue.addColorStop(0,"#a0e1ff");blue.addColorStop(.6,"#398bd0");blue.addColorStop(1,"#123556");
      circle(target,14,blue);
      ctx.textAlign="center";ctx.fillStyle="#e4effa";ctx.font="13px system-ui, sans-serif";
      ctx.fillText("Earth",x,y+31);
    }
    circle(current.two,6.2,colors.two,true);
    circle(current.three,5.1,colors.three);
    // A dot is a comparison only at the daily reference times.
    if (index%96===0) circle(references[index/96],2.15,"white");
  }
  function paint(t) {
    index=Math.round(t*96);
    const date=Math.floor(index/96);
    if (date!==day) {
      day=date;
      const frame=frames[day*96], ref=references[day];
      scoreSelection();
      el("twoError").textContent=km(norm(sub(frame.two,ref)));
      el("threeError").textContent=km(norm(sub(frame.three,ref)));
      el("moonDate").textContent=day ? "Distance from JPL on January "+(day+1) : "Starting positions · January 1";
      for (const button of checks) button.setAttribute("aria-pressed",String(Number(button.dataset.day)===day));
    }
    el("lunarDay").textContent="Jan "+(day+1);
    el("lunarSeek").value=String(day);
    el("lunarSeek").setAttribute("aria-valuetext","January "+(day+1)+", 2025");
    render();
  }
  function focus(view) {
    close=view==="moon";
    gap=view==="gap";
    el("moonView").setAttribute("aria-pressed",String(close));
    el("earthView").setAttribute("aria-pressed",String(!close && !gap));
    el("residualView").setAttribute("aria-pressed",String(gap));
    el("offsetLegend").hidden=!gap;
    el("orbitLegend").hidden=gap;
    if (gap) {
      const radius=Math.max(...residuals[option.value].map(p=>norm(p)));
      el("offsetLegend").textContent="JPL at center · Ring radius "+distance(radius);
    }
    canvas.setAttribute("aria-label",(gap ? "Daily 3D differences from JPL for "+option.selectedOptions[0].textContent :
      "Predicted lunar orbits with and without solar gravity")+". Drag to rotate or use the arrow keys.");
    scene.view("home",null,axis);
    if (!gap) scene.view("above",null,axis);
    render();
  }
  scene.resize();
  focus("earth");
  const clock=playback({
    stage:canvas,seek:el("lunarSeek"),play:el("lunarPlay"),output:el("lunarDay"),
    reduced:window.matchMedia("(prefers-reduced-motion: reduce)"),speed:()=>2,paint,label:"month"
  });
  el("earthView").addEventListener("click",()=>focus("earth"));
  el("moonView").addEventListener("click",()=>focus("moon"));
  el("residualView").addEventListener("click",()=>focus("gap"));
  option.addEventListener("change",()=>{ scoreSelection(); focus("gap"); });
  for (const button of checks) button.addEventListener("click",()=>clock.scrub(Number(button.dataset.day)));
  new ResizeObserver(()=>{scene.resize();render();}).observe(canvas);
  clock.draw();
}
