/* Levi-Civita coordinates for one family of releases. See first_lineup.py.
 * In the plane write A-B=w², y=C-CM_AB. Integrate with dt/ds=|w|².
 * State = [w, dw/ds, y, dy/dt, specific energy of AB, t] in real pairs. */
function dropTriangle(heavyA,offset) {
  "use strict";
  if (!(offset>=.001 && offset<=.5)) throw new RangeError("Offset outside the drop experiment");
  const a=heavyA?4:1, b=5-a, m=[a,b,1];
  const initial=[1,0,0,0,offset-(a-b)/10,1.2,0,0,-5,0];
  function rate([x,z,p,q,y,h,v,l,e]) {
    const r=x*x+z*z, u=x*x-z*z, w=2*x*z;
    const ax=y-b*u/5, ay=h-b*w/5, bx=y+a*u/5, by=h+a*w/5;
    const ar=Math.hypot(ax,ay)**-3, br=Math.hypot(bx,by)**-3;
    const f=ax*ar-bx*br, g=ay*ar-by*br;
    return [p,q,(e*x+r*(x*f+z*g))/2,(e*z+r*(x*g-z*f))/2,r*v,r*l,
      -1.2*r*(a*ax*ar+b*bx*br),-1.2*r*(a*ay*ar+b*by*br),
      2*((x*p-z*q)*f+(x*q+z*p)*g),r];
  }
  function step(s,d) {
    const shift=(v,h)=>s.map((x,i)=>x+h*v[i]);
    const k=rate(s), l=rate(shift(k,d/2)), p=rate(shift(l,d/2)), q=rate(shift(p,d));
    return s.map((x,i)=>x+d*(k[i]+2*l[i]+2*p[i]+q[i])/6);
  }
  // Either factor of the area can vanish first. Testing the factors
  // separately avoids stepping right over two very close zeros.
  function before([x,z,,,y,h]) {
    const t=.5*Math.atan2(h,y), c=Math.cos(t), s=Math.sin(t);
    return x*c+z*s>0 && x*s-z*c>0;
  }
  const dt=1/128;
  let s=initial, end=0;
  while (end<2) {
    const next=step(s,dt);
    if (!before(next)) break;
    end+=dt;
    s=next;
  }
  if (end>=2) throw Error("Could not resolve the first lineup.");
  let lo=0,hi=dt;
  for (let i=0;i<42;i++) {
    const mid=(lo+hi)/2;
    if (before(step(s,mid))) lo=mid;
    else hi=mid;
  }
  const last=step(s,hi);
  end+=hi;
  // Retain the physical clock and use smaller display intervals near lineup.
  const frames=[];
  let now=0;
  s=initial;
  for(let i=0;i<=200;i++) {
    const target=end*(1-(1-i/200)**3);
    while (now+dt<target) { s=step(s,dt); now+=dt; }
    const [x,z,,,y,h,,,,t]=i===200 ? last : step(s,target-now);
    const u=x*x-z*z, w=2*x*z, c=x*x+z*z;
    const q=[b/5,-a/5].map(k=>[u*k-y/6,w*k-h/6,0]);
    q.push([5*y/6,5*h/6,0]);
    const vx=y+(a-b)*u/10, vy=h+(a-b)*w/10;
    const norm=c*Math.hypot(vx,vy);
    frames.push({t,q,c,plane:{n:[0,0,1],lineup:i===200},
      right:(u*vy-w*vx)/norm, up:(u*vx+w*vy)/norm});
  }
  return {m,frames,scale:1.25,J:[0,0,0],middle:frames.at(-1).up>0?"A":"B"};
}

if (typeof module!=="undefined") module.exports=dropTriangle;

function lineupLab() {
  "use strict";
  const el=id=>document.getElementById(id), canvas=el("dropSpace");
  const offset=el("dropOffset"), mass=el("dropHeavyA");
  const scene=orbitScene(canvas,triangleModel(),draw);
  const dots=[el("closeA"),el("closeB")];
  let run, index=0;
  function draw() {
    if (!run) return;
    const frame=run.frames[index];
    scene.draw(run,index,{follow:-1,triangle:el("dropSides").checked,plane:el("dropPlane").checked,
      trails:true,labels:frame.c>.17});
  }
  function paint(fraction) {
    if (!run) return;
    index=Math.round(fraction*200);
    const {t,c,right,up}=run.frames[index];
    for (const [i,sign] of [1,-1].entries()) {
      dots[i].setAttribute("transform","translate("+sign*39*right+" "+(-sign*39*up)+")");
    }
    el("closeLine").setAttribute("d","M"+(-39*right)+" "+39*up+"L"+39*right+" "+(-39*up));
    el("dropDistance").textContent=c<.0001 ? c.toExponential(3) : c.toPrecision(4);
    el("dropTime").textContent="t "+t.toFixed(6);
    el("dropSeek").setAttribute("aria-valuetext","Time "+t.toFixed(6)+", AB "+c.toPrecision(4));
    el("dropNow").textContent=index===200 ? run.middle+" in the middle" :
      index===0 ? "At rest" : (up>0?"BC > AC":"AC > BC");
    draw();
  }
  const clock=playback({stage:canvas,seek:el("dropSeek"),play:el("dropPlay"),
    jump:el("dropZero"),output:el("dropTime"),reduced:window.matchMedia("(prefers-reduced-motion: reduce)"),
    speed:()=>.17,paint,label:"free fall"});
  function reset(fraction) {
    const x=Number(offset.value);
    run=dropTriangle(mass.checked,x);
    el("dropX").textContent=x.toFixed(3);
    offset.style.setProperty("--at",100*(x-.001)/.499+"%");
    el("dropResult").textContent=run.middle+" between "+(run.middle==="A"?"B":"A")+" and C";
    const order=["BC"];
    for(const frame of run.frames) {
      const lead=frame.up>0?"BC":"AC";
      if (lead!==order.at(-1)) order.push(lead);
    }
    el("dropOrder").textContent="Longest side in sampled frames · "+order.join(" → ");
    el("dropRule").textContent=!mass.checked ? "B is heaviest. Every triangle with this ranking keeps all three ranks." :
      x===.5 ? "A starts at a right angle. Every choice of masses keeps BC longest." :
      x>=.3 ? "The position of C relative to the center of mass of AB guarantees A in the middle." :
      "A outweighs B. The initial ranking alone cannot tell us who finishes in the middle.";
    clock.scrub(fraction);
  }
  for(const control of [mass,el("dropHeavyB"),offset]) {
    control.addEventListener("input",()=>reset(index/200));
  }
  for(const layer of [el("dropSides"),el("dropPlane")]) layer.addEventListener("change",draw);
  el("dropEnd").addEventListener("click",()=>clock.scrub(1));
  el("dropSwap").addEventListener("click",()=>{
    mass.checked=true;
    offset.value=Number(offset.value)<.034?".050":".020";
    reset(1);
  });
  new ResizeObserver(()=>{scene.resize();draw();}).observe(canvas);
  reset(0);
  scene.view("above",run.frames[0],run.J);
  draw();
}
