/* An independent check. Both predictions run to completion before we
 * read a single one of the 30 later Horizons positions. */
function moonLab(config) {
  "use strict";
  const {initial,check}=config;
  const math=triangleModel(), {add,sub,mul,norm,cross}=math;
  const frames=math.january(initial), references=[frames[0].three,...check];
  const axis=cross(frames[0].three,sub(initial.v[2],initial.v[1]));
  const el=id=>document.getElementById(id);
  const checks=[...document.querySelectorAll("#moon [data-day]")];
  const canvas=el("moonSky"),ctx=canvas.getContext("2d");
  const scene=orbitScene(canvas,math,()=>{if (!pending) pending=requestAnimationFrame(render);});
  const colors={three:"#76edd0",two:"#ffab74"};
  let close=false,index=frames.length-1,pending=0,day=-1;
  function km(x) {
    const digits=x===0 || x>=100 ? 0 : x<.1 ? 3 : 2;
    return x.toLocaleString("en-US",{minimumFractionDigits:digits,maximumFractionDigits:digits})+" km";
  }

  function render() {
    pending=0;
    if (!canvas.clientWidth) return;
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
  function focus(onMoon) {
    close=onMoon;
    el("moonView").setAttribute("aria-pressed",String(close));
    el("earthView").setAttribute("aria-pressed",String(!close));
    scene.view("home",null,axis);
    scene.view("above",null,axis);
    render();
  }
  scene.resize();
  focus(false);
  const clock=playback({
    stage:canvas,seek:el("lunarSeek"),play:el("lunarPlay"),output:el("lunarDay"),
    reduced:window.matchMedia("(prefers-reduced-motion: reduce)"),speed:()=>2,paint,label:"month"
  });
  el("earthView").addEventListener("click",()=>focus(false));
  el("moonView").addEventListener("click",()=>focus(true));
  for (const button of checks) button.addEventListener("click",()=>clock.scrub(Number(button.dataset.day)));
  new ResizeObserver(()=>{scene.resize();render();}).observe(canvas);
  clock.draw();
}
