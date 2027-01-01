/* Fitted fourth-order steps. Independent of the comparison answers.
 * Python implementation and derivation in scripts/fitted_orbit.py and docs/fitted-orbit.md. */
function curveForecast(input, steps) {
  "use strict";
  const {m,duration}=input, h=duration/steps;
  const add=(x,y,k=1)=>x.map((u,i)=>u+k*y[i]);
  const dot=(x,y)=>x.reduce((s,v,i)=>s+v*y[i],0);
  const close=([x,y])=>[x,y,add(x,y).map(t=>-t)];
  function join(f) {
    return f.map((row,i)=>{
      const j=(i+1)%3,k=(i+2)%3;
      return row.map((a,d)=>m[i]*(f[j][d]+f[k][d])-(m[j]+m[k])*a);
    });
  }
  function evaluate(x,v) {
    const r=close(x), w=close(v), inv=r.map(t=>Math.hypot(...t)**-3);
    const f=r.map((u,i)=>u.map(t=>t*inv[i]));
    const a=join(f);
    return r.map((u,i)=>{
      const rr=dot(u,u), radial=dot(u,w[i])/rr;
      const j=w[i].map((t,d)=>(t-3*radial*u[d])*inv[i]);
      const k=(3*dot(w[i],w[i])+2*dot(u,a[i]))/rr-9*radial*radial;
      return {f:f[i],j,k};
    });
  }
  function weights(q) {
    if (!(Math.abs(q)<Math.PI**2)) throw Error("Reduce the step size.");
    if (Math.abs(q)<.001) return [1-q*(1/6-q*(1/120-q/5040)),
      .5-q*(1/24-q*(1/720-q/40320)),1/6-q*(1/120-q*(1/5040-q/362880)),
      1/12+q*(1/720+q*(1/30240+q/1209600))];
    const z=Math.sqrt(Math.abs(q)), wave=q>0?Math.sin:Math.sinh, slope=q>0?Math.tan:Math.tanh;
    return [wave(z)/z,2*(wave(z/2)/z)**2,(1-wave(z)/z)/q,(1-z/(2*slope(z/2)))/q];
  }
  let {x,v}=input, sample=evaluate(x,v);
  const states=[{x,v}];
  for (let i=0;i<steps;i++) {
    function update(end) {
      const position=[], speed=[];
      sample.forEach(({f,j,k},l)=>{
        if (end) {
          const g=end[l], beta=weights(h*h*(k+g.k)/2)[3];
          position.push(f.map((t,d)=>beta*(t-g.f[d])));
          speed.push(f.map((t,d)=>(t+g.f[d])/2+h*beta*(j[d]-g.j[d])));
        } else {
          const [s,c,b]=weights(h*h*k);
          position.push(f.map((t,d)=>c*t+h*b*j[d]));
          speed.push(f.map((t,d)=>s*t+h*c*j[d]));
        }
      });
      const dx=join(position), dv=join(speed);
      const nextV=v.map((u,l)=>add(u,dv[l],h));
      const nextX=x.map((u,l)=>add(add(u,end?add(v[l],nextV[l]).map(t=>t/2):v[l],h),dx[l],h*h));
      return [nextX,nextV];
    }
    const end=evaluate(...update(null));
    [x,v]=update(end);
    sample=end;
    states.push({x,v});
  }
  return states;
}
if (typeof module!=="undefined") module.exports=curveForecast;

function curveLab(experiments) {
  "use strict";
  const el=id=>document.getElementById(id);
  const canvas=el("curveSpace"), math=triangleModel(), scene=orbitScene(canvas,math,draw);
  const mode=el("curveOrbit"), count=el("curveSteps"), magnify=el("curveZoom");
  const moonMode=el("curveMoon"), nudge=el("curveNudge");
  const model=()=>moonMode.checked?experiments.moon[mode.selectedIndex]:experiments.triangle[nudge.selectedIndex];
  let run, states, index=0;
  function draw() {
    if (run) {
      const ratio=canvas.clientWidth/canvas.clientHeight;
      run.scale=moonMode.checked ? (ratio>1.35 ? .73 : .97) : .64;
      scene.draw(run,index,{follow:-1,triangle:el("curveSides").checked,
      plane:el("curvePlane").checked,trails:true,labels:!moonMode.checked||magnify.checked});
    }
  }
  function paint(value) {
    if (!run) return;
    index=Math.round(value*(states.length-1));
    el("curveTime").textContent=index+" / "+(states.length-1);
    el("curveSeek").setAttribute("aria-valuetext","Step "+index+" of "+(states.length-1));
    draw();
  }
  const clock=playback({stage:canvas,seek:el("curveSeek"),play:el("curvePlay"),jump:el("curveZero"),
    output:el("curveTime"),reduced:window.matchMedia("(prefers-reduced-motion: reduce)"),
    speed:()=>.12,paint,label:"orbit"});
  function frame() {
    const zoom=magnify.checked?650:1;
    const frames=states.map(({x:[moon,star]},i)=>{
      const sun=math.add(star,moon), normal=math.cross(sun,moon);
      const n=math.norm(normal)>1e-15?math.unit(normal):null;
      const center=math.mul(math.add(sun,moon),1/3);
      const q=moonMode.checked?[sun,[0,0,0],math.mul(moon,zoom)]:
        [math.sub(sun,center),math.mul(center,-1),math.sub(moon,center)];
      return {t:i/(states.length-1),q,plane:{n,lineup:!n}};
    });
    run={frames,scale:1.03,m:moonMode.checked?[2.3,.95,.32]:[1,1,1],J:[0,0,1]};
    el("curveScale").textContent=!moonMode.checked?"1,000 km sides at launch":zoom===1?"True distances · B and C overlap":"Moon distance ×650";
    draw();
  }
  function format(metres) {
    const [factor,unit]=metres<.0001?[1e6,"μm"]:metres<.01?[1000,"mm"]:
      metres<1?[100,"cm"]:metres<1000?[1,"m"]:[.001,"km"];
    return Number((factor*metres).toPrecision(3))+" "+unit;
  }
  function compute() {
    const satellite=moonMode.checked;
    for (const id of ["curveLegend","curveOrbitLabel","curveZoomLabel"]) el(id).hidden=!satellite;
    el("curveNudgeLabel").hidden=el("curveRateLabel").hidden=satellite;
    canvas.setAttribute("aria-label",(satellite?"A star, B planet and C moon.":"A, B and C spinning in a triangle.")+" Drag or use arrow keys to rotate the view.");
    el("curveCaption").textContent=satellite?"Moon position relative to the planet after one nominal orbit. Zoom affects only the display.":
      "Largest miss across the three sides after one turn. The nudge adds speed to A perpendicular to the triangle.";
    const test=model(), steps=Number(count.value);
    function miss(path) {
      const [u,v]=path.at(-1).x;
      const edges=[u,v,math.mul(math.add(u,v),-1)];
      return test.metres*(satellite?math.norm(math.sub(u,test.ref)):
        Math.max(...edges.map((x,i)=>math.norm(math.sub(x,test.ref[i])))));
    }
    const offset=!satellite && el("curveRate").checked;
    states=spinForecast(test,steps,offset?1.01:1);
    const spin=miss(states), fitted=miss(curveForecast(test,steps));
    const {sixth,hermite,kepler}=test.baseline[steps];
    const kicks=3*Math.floor(steps/3);
    el("curveWork").textContent="Kepler split uses "+kicks+" corrections and "+(kicks+1)+" pairs of orbit solves.";
    el("curveKepler").textContent=format(kepler);
    el("curveSpin").textContent=format(spin);
    el("curveFitted").textContent=format(fitted);
    el("curveSixth").textContent=format(sixth);
    el("curveFourth").textContent=format(hermite);
    const factor=Number((Math.max(spin,sixth)/Math.min(spin,sixth)).toPrecision(2));
    const winner=[[spin,"Spin estimate"],[sixth,"Sixth-order Hermite"],[hermite,"Fourth-order Hermite"],
      [fitted,"Local curve fit"],[kepler,"Kepler split"]].sort((a,b)=>a[0]-b[0])[0][1];
    el("curveVerdict").textContent=offset?winner+" is closest. The spin estimate uses the same starting positions and speeds as before.":
      satellite?winner+" is closest. The moon stays close to the planet, so splitting the orbits works well.":
      spin<sixth?"Sixth-order Hermite missed by about "+factor.toLocaleString("en-US")+" times as much as the spin estimate.":
      winner+" is closest. The spin estimate missed by "+factor+" times as much as sixth-order Hermite.";
    index=Math.round(.78*steps);
    frame();
    clock.scrub(.78);
  }
  [mode,count,nudge,el("curveRate"),moonMode,el("curveTriple")].forEach(control=>control.addEventListener("change",compute));
  magnify.addEventListener("change",frame);
  [el("curveSides"),el("curvePlane")].forEach(control=>control.addEventListener("change",draw));
  el("curveReset").addEventListener("click",()=>{
    el("curveRate").checked=false;
    el("curveTriple").checked=true;nudge.selectedIndex=0;mode.selectedIndex=0;count.value="64";magnify.checked=true;
    el("curveSides").checked=true;el("curvePlane").checked=false;
    compute();scene.view("above",run.frames[0],run.J);draw();
  });
  el("curveCsv").addEventListener("click",()=>{
    const rows=["step,BC_x_m,BC_y_m,BC_z_m,CA_x_m,CA_y_m,CA_z_m"];
    states.forEach(({x},i)=>rows.push([i,...x.flat().map(t=>t*model().metres)].join(",")));
    saveTable("orbit-forecast.csv",rows);
  });
  compute();
  scene.view("above",run.frames[0],run.J);
  new ResizeObserver(()=>{scene.resize();draw();}).observe(canvas);
  scene.resize();draw();
}
