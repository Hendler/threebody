/* Two exact Gaussian evolutions, both on the unit shape disk. */
function responseLab(tryPush) {
  "use strict";
  const el=id=>document.getElementById(id);
  const angle=el("pushAngle"), magnitude=el("pushMagnitude"), match=el("matchSpread");
  const reduced=window.matchMedia("(prefers-reduced-motion: reduce)");
  const pad=el("aimPad");
  const horizon=Math.PI;
  const plotX=t=>44+286*t/horizon, plotY=p=>114-104*p;
  const clean=x=>Math.abs(x)<1e-8?0:x;
  const pct=p=>(100*p).toFixed(2)+"%";
  const cap=el("capMargin");
  let u,v,spread,margin,time=0;

  function drawMap(canvas,{x,y,a}) {
    const ctx=canvas.getContext("2d"), r=canvas.width/2;
    // The exact density is 1 / (pi * g^3), where g is affine in the
    // disk coordinates. Only a one-dimensional color gradient is needed.
    const b=Math.hypot(x,y), w=b>1e-12?x/b:1, z=b>1e-12?-y/b:0;
    const gradient=ctx.createLinearGradient(r*(1-w),r*(1-z),r*(1+w),r*(1+z));
    const norm=Math.sqrt(1-b*b);
    for(let i=0;i<=64;i++) {
      const g=(1-b*(i/32-1))/norm;
      gradient.addColorStop(i/64,"rgb("+densityColor(.5-Math.log(g)/(2*Math.asinh(2))).join(",")+")");
    }
    ctx.clearRect(0,0,2*r,2*r);
    ctx.fillStyle=gradient;
    ctx.beginPath(); ctx.arc(r,r,r-1,0,2*Math.PI); ctx.fill();
    ctx.strokeStyle="#d2eeef"; ctx.lineWidth=1; ctx.stroke();
    const edge=r*(1+margin), dh=r*Math.sqrt(1-margin*margin)-1;
    ctx.setLineDash([4,4]); ctx.beginPath(); ctx.moveTo(edge,r-dh); ctx.lineTo(edge,r+dh); ctx.stroke();
    ctx.setLineDash([]);
    canvas.setAttribute("aria-label","Shape density. Probability to the right of the line "+pct(a)+".");
  }
  function paint(t) {
    time=t;
    for (const [name,dot,width] of [["classical","classic",spread],["quantum","quantum",1]]) {
      const cloud=springCloud(t,u,v,width,margin);
      drawMap(el(name+"Disk"),cloud);
      el(name+"Chance").textContent=pct(cloud.a);
      el(dot+"Dot").setAttribute("cx",plotX(t));
      el(dot+"Dot").setAttribute("cy",plotY(cloud.a));
    }
    el("pushNow").setAttribute("d","M"+plotX(t)+" 10V114");
  }
  function curve(width) {
    let d="";
    for(let i=0;i<=200;i++) {
      const t=horizon*i/200, p=springCloud(t,u,v,width,margin).a;
      d+=(i?"L":"M")+plotX(t).toFixed(2)+" "+plotY(p).toFixed(2);
    }
    return d;
  }
  function setup() {
    const degrees=Number(angle.value), strength=Number(magnitude.value), radians=degrees*Math.PI/180;
    u=clean(strength*Math.cos(radians));
    v=clean(strength*Math.sin(radians));
    margin=Number(cap.value);
    cap.style.setProperty("--at",100*margin/.9+"%");
    el("marginValue").textContent="x > "+margin.toFixed(2);
    el("capGoal").textContent=margin?"Chance of beating the margin":"Chance C is nearer A";
    const best=bestSpring(strength,1,margin);
    el("maxReport").textContent="Quantum limit "+pct(best.a)+" at t = "+best.time.toFixed(4)+
      " with a rightward push at this strength.";
    spread=match.checked ? 1 : .5;
    angle.style.setProperty("--at",(degrees+180)/3.6+"%");
    magnitude.style.setProperty("--at",100*strength+"%");
    el("angleLabel").textContent=degrees+"°";
    el("magnitudeLabel").textContent=strength.toFixed(2);
    el("aimEnd").setAttribute("cx",48*u);
    el("aimEnd").setAttribute("cy",-48*v);
    el("aimLine").setAttribute("d","M0 0L"+(48*u)+" "+(-48*v));
    el("pushReport").textContent="h = ("+u.toFixed(2)+", "+v.toFixed(2)+"). Initial rate for both "+
      (u>0?"+":"")+(400*u*(1-margin**2)**1.5/Math.PI).toFixed(1)+" percentage points per unit time.";
    el("spreadNote").textContent=match.checked ?
      "Both models now have the same spread. Their shape probabilities agree at every time." :
      "The classical momentum spread around the push is half the quantum spread.";
    el("classicCurve").setAttribute("d",curve(spread));
    el("quantumCurve").setAttribute("d",curve(1));
  }

  setup();
  const clock=playback({stage:el("pushScene"),seek:el("pushSeek"),play:el("pushPlay"),
    jump:el("pushZero"),output:el("pushTime"),reduced,speed:()=>.31,paint,label:"comparison"});
  clock.duration(horizon);
  clock.scrub(.5);
  function update() {
    setup();
    clock.scrub(time);
  }
  cap.addEventListener("input",update);
  angle.addEventListener("input",update);
  magnitude.addEventListener("input",update);
  match.addEventListener("change",update);
  el("pushOrbit").addEventListener("click",()=>tryPush(u,v));
  el("bestPush").addEventListener("click",()=>{
    angle.value=0;
    setup();
    clock.scrub(bestSpring(Number(magnitude.value),1,margin).time);
  });
  el("restorePush").addEventListener("click",()=>{
    cap.value=0; angle.value=0; magnitude.value=1; match.checked=false;
    setup();
    clock.scrub(.5);
  });
  function aim(e) {
    const box=pad.getBoundingClientRect();
    const x=(e.clientX-box.left)/box.width-.5, y=.5-(e.clientY-box.top)/box.height;
    angle.value=Math.round(Math.atan2(y,x)*180/Math.PI);
    magnitude.value=Math.min(1,Math.hypot(x,y)*110/48);
    update();
  }
  pad.addEventListener("pointerdown",e=>{
    if (e.button!==0) return;
    pad.setPointerCapture(e.pointerId);
    aim(e);
  });
  pad.addEventListener("pointermove",e=>{ if (pad.hasPointerCapture(e.pointerId)) aim(e); });
}
