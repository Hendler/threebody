function saveTable(name,rows) {
  const link=document.createElement("a");
  link.href=URL.createObjectURL(new Blob([[...rows,""].join("\n")],{type:"text/csv"}));
  link.download=name;
  link.click();
  setTimeout(()=>URL.revokeObjectURL(link.href),1000);
}

function startLab(config) {
  "use strict";
  const el=id=>document.getElementById(id);
  let spinReady=false, orbitReady=false, checksReady=false;
  const applications=el("applications");
  function openChecks() {
    if (checksReady || !applications.open) return;
    laserLab(config.grasse);
    planetLab(config.stations);
    moonLab(config.january);
    jupiterLab(config.jupiter);
    checksReady=true;
  }
  applications.addEventListener("toggle",openChecks);
  function route() {
    const destination=el(location.hash.slice(1));
    const spin=destination && el("spin").contains(destination);
    el("spin").hidden=!spin;
    el("motion").hidden=!!spin;
    el("ideaLink").href=spin ? "#readings" : "#curveDetails";
    if (destination===el("curveDetails")) destination.open=true;
    el("otherLab").href=spin ? "#simulation" : "#spin";
    el("otherLab").textContent=spin ? "3D orbit" : "Spin experiment";
    document.querySelector(".skip").href=spin ? "#experiment" : "#curveSpace";
    if (spin && !spinReady) {boot(config);spinReady=true;}
    if (!spin && !orbitReady) {
      try {
        const wave=waveLab(config.wave);
        const tryPush=motionLab(config.orbits,wave);
        wave.connect(tryPush);
        curveLab(config.curve);
        lineupLab();
        responseLab(tryPush);
        orbitReady=true;
      }
      catch(error) {
        el("orbitWarning").textContent="Could not open the 3D experiment. "+error.message;
        el("orbitWarning").hidden=false;
        throw error;
      }
    }
    if (destination) {
      if (applications.contains(destination)) {
        applications.open=true;
        openChecks();
      }
      if (destination.matches("details")) destination.open=true;
      if (destination===el("top") || destination===el("spin")) window.scrollTo(0,0);
      else destination.scrollIntoView({block:"start"});
    }
  }
  window.addEventListener("hashchange",route);
  route();
}

function motionLab(cases,wave) {
  "use strict";
  const el=id=>document.getElementById(id);
  const set=(id,text)=>{if (el(id).textContent!==text) el(id).textContent=text;};
  const math=triangleModel(), canvas=el("space");
  const buttons=[...document.querySelectorAll("[data-view]")];
  const layers=[...document.querySelectorAll(".layers input")];
  const follows=[...document.querySelectorAll('[name="follow"]')];
  const reduced=window.matchMedia("(prefers-reduced-motion: reduce)");
  const fields=["Mass","x","y","z","vx","vy","vz"];
  const choice=el("scenario");
  const degrees=angle=>(angle*180/Math.PI).toFixed(1)+"°";
  const current=()=>run.frames[index];
  let run,runName,index=0,dirty=0,options;
  function selectView(name) {
    for (const button of buttons) button.setAttribute("aria-pressed",String(button.dataset.view===name));
  }
  function updateScene() {
    dirty=0;
    if (run) scene.draw(run,index,options);
  }
  function queue(rotated) {
    if (rotated) selectView("");
    if (!dirty) dirty=requestAnimationFrame(updateScene);
  }
  const scene=orbitScene(canvas,math,queue);
  function view(name) {
    if (name==="edge" || name==="face") clock.setPlaying(false);
    scene.view(name,current(),run.J);
    selectView(name);
    queue(false);
  }
  function updateOptions() {
    options=Object.fromEntries(layers.map(x=>[x.id,x.checked]));
    options.follow=Number(follows.find(x=>x.checked).value);
    queue(false);
  }
  function plot() {
    const rows=run.frames;
    const max=Math.max(...rows.map(f=>f.plane.diameter));
    const x=f=>35+422*f.t/run.end, y=d=>151-132*d/max;
    const grid=[0,.5,1].map(k=>'<line x1="35" x2="457" y1="'+y(k*max)+'" y2="'+y(k*max)+'" stroke="#cfdbd5"/>'+
      '<text x="26" y="'+(y(k*max)+4)+'" text-anchor="end">'+(k*max).toFixed(1)+'</text>').join("");
    const traces=["#006c62","#b54a24","#655db0"].map((color,i)=>
      '<polyline fill="none" stroke="'+color+'" stroke-width="2.1" points="'+
      rows.map(f=>x(f).toFixed(2)+","+y(f.plane.lengths[(i+2)%3]).toFixed(2)).join(" ")+'"/>').join("");
    el("sides").innerHTML=grid+traces+
      '<text x="35" y="174">0</text><text x="457" y="174" text-anchor="end">t = '+run.end.toFixed(2)+'</text>'+
      '<line id="now3d" y1="12" y2="154" stroke="#223e47" stroke-dasharray="4 3"/>';
  }

  function paint(t) {
    if (!run) return;
    index=Math.max(0,Math.min(run.frames.length-1,Math.round(t/run.end*(run.frames.length-1))));
    const {angle,plane}=current();
    wave.mark(plane);
    const snap=buttons.find(b=>b.getAttribute("aria-pressed")==="true");
    if (snap && ["face","edge"].includes(snap.dataset.view)) {
      scene.view(snap.dataset.view,current(),run.J);
    }
    set("sweep",angle===null ? "—" : degrees(angle));
    set("meterTitle",plane.line ? "Gold line" : "Fixed plane");
    const flat=math.norm(run.J)<1e-10 ? "This orbit has no resolved spin axis." :
      "The plane is fixed or too close to fixed to measure a tilt.";
    set("lineStory",plane.line ?
      (plane.lineup ? "The bodies line up. The gold line shows the direction at the crossing." :
        "The two planes meet here. Viewed from above, this line always turns counterclockwise.") :
      flat+" There is no unique gold line to track.");
    el("lineData").hidden=!plane.line;
    if (plane.line) {
      set("turnSpeed",plane.rate.toFixed(2)+" rad/t");
      set("turnFloor",(Math.floor(plane.floor*100)/100).toFixed(2)+" rad/t");
    }
    ["BC","CA","AB"].forEach((pair,i)=>set("len"+pair,plane.lengths[i].toFixed(3)));
    const x=35+422*current().t/run.end;
    el("now3d").setAttribute("x1",x);
    el("now3d").setAttribute("x2",x);
    set("time3d","t "+current().t.toFixed(2));
    scene.draw(run,index,options);
  }
  const clock=playback({
    stage:canvas,seek:el("seek3d"),play:el("run3d"),output:el("time3d"),reduced,
    speed:()=>Number(el("speed3d").value)*.57,paint,label:"orbit"
  });

  function writeInputs(input) {
    for (let i=0;i<3;i++) [input.m[i],...input.x[i],...input.v[i]].forEach((value,j)=>{
      el("body"+i+"-"+j).value=value;
    });
  }
  function readInputs() {
    const data={duration:cases[choice.value].duration,m:[],x:[],v:[]};
    for (let i=0;i<3;i++) {
      const values=fields.map((_,j)=>el("body"+i+"-"+j).valueAsNumber);
      data.m.push(values[0]);
      data.x.push(values.slice(1,4));
      data.v.push(values.slice(4));
    }
    return data;
  }
  function weigh() {
    const moving=el("accelerating").checked;
    function observation(frame) {
      // The observer accelerates at 0.05 along x. Only its readings change.
      const offset=[moving ? .025*frame.t**2 : 0,0,0];
      return math.absolute(run,frame).x.map(p=>math.sub(p,offset));
    }
    const data=run.frames.slice(0,3).map(frame=>({t:frame.t,x:observation(frame)}));
    const table=el("estimates");
    table.replaceChildren();
    el("forecastCheck").hidden=true;
    set("weighName",runName);
    set("weighSwap",choice.value==="ring" ? "Try the tumbling triangle" : "Try the equilateral orbit");
    if (data.length<3) {
      set("weighStory","This orbit stopped before it could record three frames.");
      return;
    }
    const {fit,predictions,unresolved}=math.predictThree(data,run.frames.length-3);
    const {sides,paths,equilateral,collinear,mass}=fit;
    for (let i=0;i<3;i++) {
      const row=table.insertRow(), header=document.createElement("th");
      header.scope="row";
      header.textContent="ABC"[i];
      row.append(header);
      row.insertCell().textContent=Number(run.m[i].toPrecision(6)).toString();
      for (const value of [sides,paths]) {
        row.insertCell().textContent=value ? value[i].toFixed(6) : "—";
      }
    }
    let story="Small differences come from the time between frames.";
    if (equilateral) story="The sides give a total near "+mass.toFixed(4)+
      ". Every split of that total gives the same relative accelerations in an equilateral triangle.";
    else if (collinear) story="At a straight lineup one snapshot of accelerations leaves the masses ambiguous.";
    else if (!sides || !paths) story="A dash means these readings could not resolve three positive masses.";
    else if (moving) story="The side estimates stay the same because a shared acceleration cancels.";
    if (moving) story+=" The camera accelerates by 0.05 along x. The path calculation mistakes this for gravity.";
    if (unresolved) story+=" A close pass is too fast for a forecast at this frame rate.";
    if (predictions) {
      const {position,length}=math.scoreThree(predictions,run.frames.slice(3).map(observation));
      set("forecastCount","Next "+predictions.length+" frames");
      set("positionMiss",position.toFixed(6));
      set("lengthMiss",length.toFixed(6));
      el("forecastCheck").hidden=false;
    }
    set("weighStory",story);
  }
  function load(input,autoplay,custom=false,solution=math.solve(input)) {
    run=solution;
    const last=run.frames.at(-1);
    set("example3d",last.angle===null ?
      "This run has no reliable sweep total. Try the tumbling triangle to see the bound in action." :
      "In this run the line turns "+degrees(last.angle)+". Integrating the minimum speed over the same time gives about "+
        degrees(last.minimum)+". Both numbers come from the simulation.");
    set("orbitWarning",run.warning);
    el("orbitWarning").hidden=!run.warning;
    set("formNote",run.warning || "The CSV includes position and velocity in the original frame for each body.");
    set("orbitName",custom ? "Custom" : "Orbit");
    el("pushReturn").hidden=custom || choice.value!=="push";
    set("pushOrigin",input.fromDisk ?
      "Classical orbit of the selected shape with a unit rightward push. The wave is unchanged." :
      "One equilateral triangle starts with your push and evolves under gravity.");
    set("pushBack",input.fromDisk ? "Return to the shape map ↓" : "Go back to the cloud ↓");
    el("pushBack").href=input.fromDisk ? "#quantum" : "#response";
    runName=custom ? "Custom orbit" : cases[choice.value].name;
    wave.path(run.frames,runName);
    weigh();
    writeInputs(input);
    updateOptions();
    plot();
    scene.resize();
    clock.duration(run.end);
    view("home");
    if (reduced.matches && !autoplay) clock.scrub(run.end*.21);
    else if (autoplay) clock.replay();
  }
  function preset(autoplay) {
    load(cases[choice.value],autoplay);
  }
  function featured(name) {
    choice.value=name;
    for (const l of layers) l.checked=l.id!=="past";
    follows[0].checked=true;
    preset(true);
    view(name==="pass" ? "home" : "above");
    el("simulation").scrollIntoView({block:"center"});
  }

  function csv() {
    const headers=["t"];
    for (const b of "ABC") for (const f of fields) headers.push(b+"_"+f.toLowerCase());
    headers.push("line_rate","lower_bound","sweep_rad");
    const rows=run.frames.map(frame=>{
      const {x,v}=math.absolute(run,frame);
      return [frame.t,...run.m.flatMap((mass,i)=>[mass,...x[i],...v[i]]),
        frame.plane.rate,frame.plane.floor,frame.angle].join(",");
    });
    saveTable("threebody-orbit.csv",[headers.join(","),...rows]);
  }

  for (const [key,data] of Object.entries(cases)) choice.add(new Option(data.name,key));
  for (let i=0;i<3;i++) {
    const box=document.createElement("fieldset"), name="ABC"[i];
    const legend=document.createElement("legend");
    legend.textContent="Body "+name;
    box.append(legend);
    fields.forEach((key,j)=>{
      const label=document.createElement("label");
      const item=document.createElement("input");
      item.type="number";
      item.id="body"+i+"-"+j;
      item.required=true;
      item.min=j ? "-50" : ".001";
      item.max="50";
      item.step="any";
      item.setAttribute("aria-label","Body "+name+" "+key);
      label.append(key,item);
      box.append(label);
    });
    el("stateInputs").append(box);
  }
  el("inputs3d").addEventListener("submit",e=>{
    e.preventDefault();
    try {
      load(readInputs(),true,true);
      el("simulation").scrollIntoView({block:"center"});
    } catch(error) {
      set("formNote",error.message+" Showing the last valid orbit.");
    }
  });
  el("undo3d").addEventListener("click",()=>preset(false));
  el("restore3d").addEventListener("click",()=>{
    choice.value="tilt";
    el("accelerating").checked=false;
    el("speed3d").value="1";
    for (const input of [...layers,...follows]) input.checked=input.defaultChecked;
    preset(!reduced.matches);
  });
  for (const input of [...layers,...follows]) input.addEventListener("change",updateOptions);
  for (const button of buttons) button.addEventListener("click",()=>view(button.dataset.view));
  choice.addEventListener("change",()=>preset(!reduced.matches));
  el("restart3d").addEventListener("click",clock.replay);
  el("closer").addEventListener("click",()=>scene.magnify(1.22));
  el("farther").addEventListener("click",()=>scene.magnify(1/1.22));
  el("trackCsv").addEventListener("click",csv);
  el("accelerating").addEventListener("change",weigh);
  el("weighSwap").addEventListener("click",()=>{
    choice.value=choice.value==="ring" ? "tilt" : "ring";
    preset(!reduced.matches);
  });
  document.querySelector(".orbitCaption a").addEventListener("click",()=>{el("initial").open=true;});
  el("above3d").addEventListener("click",()=>featured("tilt"));
  el("pass3d").addEventListener("click",()=>featured("pass"));
  new ResizeObserver(()=>{scene.resize();queue(false);}).observe(canvas);
  window.addEventListener("pagehide",()=>{cancelAnimationFrame(dirty);dirty=0;});
  preset(!reduced.matches);
  return (u,v,vertices)=>{
    // Check a near-collision selection before replacing the current run.
    const input=pushOrbit(u,v,vertices);
    let next;
    try { next=math.solve(input); }
    catch (err) {
      if (vertices && err instanceof RangeError) return false;
      throw err;
    }
    if (!cases.push) choice.add(new Option(input.name,"push"));
    cases.push=input;
    choice.value="push";
    choice.selectedOptions[0].textContent=input.name;
    for (const layer of layers) layer.checked=layer.id!=="past";
    follows[0].checked=true;
    load(input,!reduced.matches,false,next);
    if (reduced.matches) clock.scrub(run.end);
    view("face");
    el("simulation").scrollIntoView({block:"center"});
    return true;
  };
}
