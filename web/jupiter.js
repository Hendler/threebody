/* PHEMU15. Interpolate the projected positions from three propagated
 * epochs per record. Only the middle epoch is an observation. */
function jupiterLab(data) {
  "use strict";
  const el=id=>document.getElementById(id);
  const {events,scores,span}=data;
  const select=el("skyEvent"),seek=el("skySeek"),play=el("skyPlay");
  const models={twelve:"Drop 3 pairs",minimax:"Share Sun",six:"All 15 pairs",
                jpl:"JPL JUP365",lainey:"Lainey V2.0"};
  const length=(a,b)=>Math.hypot(a[0]-b[0],a[1]-b[1]);
  const fmt=a=>a.toFixed(2)+" mas";
  const month=new Intl.DateTimeFormat("en-GB",{day:"numeric",month:"short",year:"numeric",timeZone:"UTC"});
  const slots=Object.keys(models).map(key=>{
    const row=el("skyScores").insertRow();
    row.dataset.orbit=key;
    const label=document.createElement("th");
    label.textContent=models[key];
    label.scope="row";
    row.append(label);
    row.insertCell().textContent=fmt(scores[key].miss.median);
    row.insertCell().textContent=key==="six"?"—":fmt(scores[key].vsFull.maximum);
    return row;
  });
  let largest=-1;
  events.forEach((e,i)=>{
    const date=month.format(new Date(e.utc+"Z"));
    select.add(new Option((i+1)+" · "+date+" · "+e.site,""+i));
    const gap=length(e.forecasts.twelve,e.forecasts.six);
    if (gap>largest) { largest=gap; select.value=""+i; }
  });
  const dots=el("starDots");
  for(let i=0;i<52;i++){
    const dot=document.createElementNS("http://www.w3.org/2000/svg","circle");
    dot.setAttribute("cx",8+(i*127+13*i*i)%467);
    dot.setAttribute("cy",3+(i*23+17*i*i)%251);
    dot.setAttribute("r",i%11===0?"1.05":".55");
    dot.setAttribute("fill",i%3===0?"#7292a6":"#426474");
    dots.append(dot);
  }
  let model="minimax",entry,toPixel,radius,measured;
  function position(time) {
    const u=time/span,p=entry.forecasts[model],[a,b]=entry.edges[model];
    return p.map((x,i)=>x+u*((b[i]-a[i])+u*(a[i]+b[i]-2*x))/2);
  }
  function move(name,[x,y],r) {
    el(name).setAttribute("transform","translate("+x+" "+y+") scale("+r/50+")");
  }
  function paint(time) {
    const p=toPixel(position(time));
    move("skyFront",p,radius);
    el("skyDot").setAttribute("cx",p[0]);
    el("skyDot").setAttribute("cy",p[1]);
    const atObservation=Math.abs(time)<.0001;
    el("skyObserved").style.display=atObservation?"":"none";
    el("skyLegend").textContent=atObservation?"◌ Measured at 0 s":"Return to 0 s to compare";
    if (atObservation) {
      el("skyDelta").setAttribute("d","M0 0L"+(p[0]-measured[0])+" "+(p[1]-measured[1]));
    }
    const second=Math.round(time);
    el("skySecond").textContent=(second>0?"+":"")+second+" s";
    seek.setAttribute("aria-valuetext",second+" seconds from observation");
  }
  function show() {
    const i=select.selectedIndex;
    entry=events[i];
    const {front,forecasts,radii,utc}=entry;
    el("skyBack").disabled=i===0;
    el("skyNext").disabled=i===events.length-1;
    el("skyOrder").textContent=front===1?"Io in front of Europa":"Europa in front of Io";
    el("skyTime").textContent=utc.slice(11,22)+" UTC";
    el("skyTime").dateTime=utc+"Z";
    slots.forEach(row=>row.classList.toggle("chosen",row.dataset.orbit===model));
    // Fix a common scale across models and the four-minute passage.
    const rear=radii[2-front], r=radii[front-1];
    const samples=[entry.xy,...Object.values(entry.edges).flat(),...Object.keys(entry.edges).map(k=>forecasts[k])];
    function bounds(j) {
      const v=samples.map(p=>p[j]);
      return [Math.min(-rear,Math.min(...v)-r), Math.max(rear,Math.max(...v)+r)];
    }
    const [left,right]=bounds(0),[bottom,top]=bounds(1);
    const scale=Math.min(396/(right-left),222/(top-bottom));
    // North up, east left, as in a direct view of the sky.
    toPixel=([x,y])=>[240+((left+right)/2-x)*scale,130+((bottom+top)/2-y)*scale];
    radius=r*scale;
    measured=toPixel(entry.xy);
    el("skyRear").setAttribute("href",front===1?"#europaDisk":"#ioDisk");
    el("skyFront").setAttribute("href",front===1?"#ioDisk":"#europaDisk");
    move("skyRear",toPixel([0,0]),rear*scale);
    el("skyObserved").setAttribute("transform","translate("+measured.join(" ")+")");
    el("skyRing").setAttribute("r",radius);
    el("skyTrack").setAttribute("d",Array.from({length:17},(_,k)=>
      (k?"L":"M")+toPixel(position(span*(k/8-1))).join(" ")).join(""));
    el("skyScale").setAttribute("d","M18 243v4h"+(250*scale)+"v-4");
    el("skyMiss").textContent="Miss at the observation · "+fmt(length(forecasts[model],entry.xy))+
      ". The dashed ring is the measured position at 0\u00a0s. The four-minute passage is simulated.";
    clock.scrub(0);
  }
  seek.min=-span; seek.max=span;
  play.addEventListener("click",()=>{
    if (!play.classList.contains("playing") && seek.valueAsNumber===0) clock.scrub(-span);
  });
  const clock=playback({stage:el("pairSky"),seek,play,jump:el("skyZero"),output:el("skySecond"),
    reduced:window.matchMedia("(prefers-reduced-motion: reduce)"),speed:()=>30,paint,label:"4 min"});
  for(const radio of document.querySelectorAll("[name=skyMode]")){
    radio.addEventListener("change",()=>{model=radio.value;show();});
  }
  select.addEventListener("change",show);
  el("skyNext").addEventListener("click",()=>{select.selectedIndex++;show();});
  el("skyBack").addEventListener("click",()=>{select.selectedIndex--;show();});
  show();
  const slider=el("skyRadius");
  function update(r) {
    const pct=(a,d)=>Number((100*a).toFixed(d))+"%";
    slider.style.setProperty("--at",100*r/Number(slider.max)+"%");
    el("radiusValue").textContent=pct(r,4);
    slider.setAttribute("aria-valuetext",pct(r,4));
    el("sharedFraction").textContent=pct(1/(1+r*r),5);
    el("centerWorst").textContent=pct(r*(2+r),4);
    el("sharedWorst").textContent=pct(2*r/(1+r*r),4);
  }
  slider.addEventListener("input",()=>update(slider.valueAsNumber));
  el("jupiterSize").addEventListener("click",()=>{
    slider.value=data.maxInitialRatio;
    update(data.maxInitialRatio);
  });
  update(slider.valueAsNumber);
}
