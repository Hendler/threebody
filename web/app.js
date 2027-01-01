function boot(config) {
  "use strict";
  const el = id => document.getElementById(id);
  const text = (id, value) => { el(id).textContent=value; };
  const physics = createPhysics(config);
  const plots = charts(physics);
  const reduced = window.matchMedia("(prefers-reduced-motion: reduce)");
  const stage = document.querySelector("#experiment .stage");
  const seek = el("seek");
  const start = Number(seek.min), end = Number(seek.max);
  const signs = [1,-1];
  const signed = (x,digits) => (x >= 0 ? "+" : "−")+Math.abs(x).toFixed(digits);
  const pretty = x => x.toLocaleString("en-US",{maximumFractionDigits:3,minimumFractionDigits:3});
  let renderer, clock, paths, plan, results, epsilon, kick, rate, air, duration, profile, hidden=false;
  let lastKick = 1, pending = 0;

  function paint(time) {
    if (!paths) return;
    renderer.paint(paths,time,kick);
    el("pulse-label").hidden = !(kick>0 && time>=-.04 && time<.22);
    paths.forEach((p,i)=>{
      const angle = physics.angle(p.at(time))*180/Math.PI;
      text(i ? "angleR" : "angleL",angle.toFixed(2)+"°");
    });
  }

  function fail(error) {
    clock?.setPlaying(false);
    text("error","The simulation stopped. "+error.message+" Reset the experiment to try again.");
    el("error").hidden=false;
  }

  function updateLimit() {
    const demo = physics.schedule(kick || 1,epsilon,0,duration,profile);
    plots.limit(el("limitChart"),hidden,demo);
    const rateLabel = kick ? "" : " Here the reference push is k = 1.";
    text("hide",hidden ? "Remove errors" : "Apply errors");
    el("hide").setAttribute("aria-pressed",String(hidden));
    text("limitNote",(hidden
      ? "The allowed errors cancel both curves, leaving one flat reading."
      : "Each curve stays within the shaded band of ±"+pretty(epsilon*1e6)+" µrad around 90°.")+
      " These are separate, deliberately forced examples with true rates ±"+
      (Math.abs(demo.error-1)<.001 ? demo.error.toFixed(6) : pretty(demo.error))+
      " rad/time. The four marks use optimal timing."+rateLabel);
    const binary="If the only options are +1 and −1 rad/time, ";
    text("binaryNote",binary+(demo.error < 1
      ? "the sign is guaranteed with optimal timing. The worst possible error is smaller than 1."
      : "no rule can always tell them apart. The two curves can be scaled down to hide exactly those spins.")+
      " For an instantaneous unit push the cutoff is 5.499831 µrad, rounded."+rateLabel);
    for(const [key,noise] of [["below","5"],["above","5.5"]]){
      const active=kick===1 && duration===0 && !rate && el("noise").value===noise;
      el(key).setAttribute("aria-pressed",String(active));
    }
  }

  function updateSamples() {
    results=plan ? signs.map(s=>physics.measure(plan,s,air)) : null;
    const status=el("verdict"), rows=el("samples");
    status.classList.toggle("unclear",!results || !results.every(r=>r.decided));
    el("download").disabled=!plan;
    rows.replaceChildren();
    if (!plan) {
      text("verdict","No push");
      text("estL","—");
      text("estR","—");
      text("bound","This measurement needs a nonzero push.");
      text("samplingNote","Set the radial push above zero to collect four readings.");
    } else {
      const count=results.filter(r=>r.decided).length;
      text("verdict",["Uncertain","One sign known","Signs resolved"][count]);
      text("estL",signed(results[0].value,3));
      text("estR",signed(results[1].value,3));
      // Display a conservative rounded radius, never squeeze the uncertainty down.
      text("bound","Each estimate has error ≤ "+pretty(Math.ceil(plan.error*1000)/1000)+" rad/time.");
      text("samplingNote",(rate ? "The camera takes "+rate+" frames per time unit. " :
          "The outer readings are "+(plan.far/plan.near).toFixed(2)+" times as far from zero as the inner ones. ")+
          (count===2 ? "Both intervals exclude zero, so the direction is clear in each trial." :
           "An interval that contains zero leaves the direction uncertain under this bound."));
      plan.times.forEach((t,j)=>{
        const row=rows.insertRow();
        row.insertCell().textContent=signed(t,7);
        for (const r of results) row.insertCell().textContent=signed((r.readings[j]-Math.PI/3)*1e6,3);
      });
    }
    plots.readings(el("chart"),plan,results,air);
    updateLimit();
  }

  function update() {
    pending=0;
    try {
      const nextKick = Number(el("kick").value);
      const nextAir = document.querySelector('input[name="env"]:checked').value==="air";
      const pulse = el("duration").value;
      const width = pulse==="twin" ? .003*Math.SQRT2 : pulse==="long" ? .020 : Number(pulse);
      const nextDuration = nextKick ? width : 0;
      const nextProfile = el("duration").selectedOptions[0].dataset.profile || "box";
      if (!paths || kick!==nextKick || air!==nextAir || duration!==nextDuration || profile!==nextProfile) {
        paths = signs.map(s=>physics.path(s,nextKick,nextAir,start,end,nextDuration,nextProfile));
      }
      kick=nextKick;
      air=nextAir;
      duration=nextDuration;
      profile=nextProfile;
      el("duration").disabled=!kick;
      rate=Number(el("rate").value);
      epsilon=Number(el("noise").value)*1e-6;
      plan=physics.schedule(kick,epsilon,rate,duration,profile);
      if (kick) lastKick=kick;
      text("pushValue",kick.toFixed(2));
      el("kick").style.setProperty("--at",100*kick/Number(el("kick").max)+"%");
      text("togglePush",kick===0 ? "Restore push" : "No push");
      text("gotoPush",kick===0 ? "Zero" : "Push");
      el("gotoPush").title=kick===0 ? "Pause at zero" : "Pause at the center of the push";
      const half=(duration/2).toLocaleString("en-US",{maximumFractionDigits:7});
      text("conditions",(air ? "Gravity, wind shear, drag and lift. " : "Newtonian gravity. ")+
        (duration ? "B is pushed along AB from t = −"+half+" to +"+half+"." :
          kick ? "The same outward push changes both orbits at t = 0." :
          air ? "The air can change the shape even without a push." :
          "No push. Both triangles keep three unit sides and an angle of 60° at A."));
      text("pushNote",duration
        ? "Accelerate B along the current vector from A to B for "+(pulse==="twin" ? "0.003√2" : duration)+
          " time units. The gold shading shows how the push "+(profile==="tent" ?
          "rises to a peak at zero and tapers away." : "has constant strength per unit length.")
        : "At time zero, give B an outward velocity change of k times the vector from A to B. A and C get no push. The direction of AB and its turning speed stay continuous. The angular acceleration changes.");
      const matched=kick===1 && (pulse==="twin" || pulse===".003") && !rate && epsilon===1e-6;
      text("compare",matched ? (pulse==="twin" ? "Switch to flat" : "Switch to taper") : "Try matched pulses");
      text("matchNote",matched
        ? "Switch between flat and tapered pushes. Both have the same timing variance, 0.00000075 time². Watch the four times and the error bound stay fixed as the angle readings change."
        : "Try two different pushes with the same timing variance. This sets k to 1, angle error to 1 µrad and sampling to Optimal.");
      updateSamples();
      clock.draw();
      el("error").hidden=true;
    } catch (e) {fail(e);}
  }

  function download() {
    if (!plan) return;
    const rows=["initial_spin,environment,k_per_time,duration,profile,timing_variance,noise_rad,jerk_bound,frames_per_time,time,angle_rad,estimated_rad_per_time,error_bound_rad_per_time"];
    results.forEach((r,i)=>plan.times.forEach((t,j)=>{
      rows.push([signs[i],air?"air":"vacuum",kick,duration,duration?profile:"impulse",plan.variance,epsilon,plan.M,rate||"optimal",
        t,r.readings[j],r.value,plan.error].join(","));
    }));
    const url=URL.createObjectURL(new Blob([rows.join("\n")+"\n"],{type:"text/csv"}));
    const link=document.createElement("a");
    link.href=url;
    link.download="threebody-readings.csv";
    link.click();
    setTimeout(()=>URL.revokeObjectURL(url),1000);
  }

  function restore() {
    clock?.setPlaying(false);
    el("kick").value="1";
    el("noise").value="1";
    el("rate").value="0";
    el("duration").value="0";
    el("speed").value="1";
    document.querySelector('input[value="vacuum"]').checked=true;
    hidden=false;
    clock.scrub(reduced.matches ? .55 : -.9);
    update();
    if (!reduced.matches && el("error").hidden) clock.setPlaying(true);
  }

  try {
    renderer=createSky(el("sky"));
    clock=playback({stage, seek, play:el("play"), jump:el("gotoPush"), output:el("time"),
                    reduced, speed:()=>Number(el("speed").value)/4, paint, label:"simulation"});
    el("replay").addEventListener("click",clock.replay);
    el("reset").addEventListener("click",restore);
    el("hide").addEventListener("click",()=>{hidden=!hidden;updateLimit();});
    el("togglePush").addEventListener("click",()=>{
      el("kick").value=String(kick ? 0 : lastKick);
      update();
      if (!reduced.matches && clock.finished()) clock.replay();
    });
    el("download").addEventListener("click",download);
    function preset(pulse,noise) {
      el("duration").value=pulse;
      el("kick").value="1";
      el("noise").value=noise;
      el("rate").value="0";
      hidden=false;
      update();
    }
    el("compare").addEventListener("click",()=>preset(el("duration").value===".003" ? "twin" : ".003","1"));
    el("below").addEventListener("click",()=>preset("0","5"));
    el("above").addEventListener("click",()=>preset("0","5.5"));
    el("kick").addEventListener("input",()=>{
      if(!pending) pending=requestAnimationFrame(update);
    });
    for(const control of document.querySelectorAll('input[name="env"], #noise, #rate, #duration')) {
      control.addEventListener("change",update);
    }
    new ResizeObserver(()=>{renderer.resize();clock.draw();}).observe(el("sky"));
    window.addEventListener("pagehide",()=>{cancelAnimationFrame(pending);pending=0;});
    update();
    clock.scrub(reduced.matches ? .55 : -.9);
    if (!reduced.matches && el("error").hidden) clock.setPlaying(true);

    const other=createSky(el("orbits"),true);
    const pair=signs.map(s=>physics.controlled(s,Number(el("seekPair").min),Number(el("seekPair").max)));
    const control=playback({
      stage:el("orbits"), seek:el("seekPair"), play:el("playPair"), jump:el("gotoMid"),
      output:el("pairTime"), reduced, speed:()=>.22, label:"both",
      paint(t) {
        other.paint(pair,t,config.perfect.kick);
        const points=pair[0].at(t);
        text("distanceB",Math.hypot(points[2],points[3]).toFixed(3));
        text("distanceBC",Math.hypot(points[2]-points[4],points[3]-points[5]).toFixed(3));
      }
    });
    new ResizeObserver(()=>{other.resize();control.draw();}).observe(el("orbits"));
    control.draw();
    cameraExperiment(config.clock);
  } catch(e) {fail(e);}
}
