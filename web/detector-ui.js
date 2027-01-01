/* The camera and display have no role in the inverse calculation. */
function detectorLab() {
  "use strict";
  const el = key => document.getElementById("detector"+key);
  const canvas = el("Space"), mode = el("Mode"), pulse = el("Pulse"), noise = el("Noise");
  const reveal = el("Reveal"), planes = el("Planes");
  const math = triangleModel(), {add,sub,mul,dot,cross,unit,norm} = math;
  const scene = orbitScene(canvas,math,draw), ctx = canvas.getContext("2d");
  const colors = ["#63e5c4","#ffa274","#b1acff"];
  const zero = [0,0,0], vertical = [0,0,1];
  let data;
  const num = x => Number(x.toPrecision(5)).toString();
  const point = p => p.map(v=>Math.abs(v)<1e-12 ? "0" : num(v)).join(", ");

  function draw() {
    const width=canvas.clientWidth, height=canvas.clientHeight;
    if (!width || !height || !data) return;
    const {points,estimate} = data;
    const truth = reveal.checked && data.truth;
    const axis = mode.value==="axis" && noise.value==="0";
    const center = estimate ? mul(estimate,.5) : axis ? [0,0,.65] : [0,0,0];
    const extent = [...points];
    if (estimate) extent.push(estimate);
    if (truth) extent.push(truth);
    if (axis) extent.push([0,0,1.9],[0,0,-.6]);
    const span = Math.max(.88,...extent.map(p=>norm(sub(p,center))));
    const project = scene.projection(center,span);
    const radius = Math.max(7,Math.min(13,Math.min(width,height)*.028));
    function path(vertices,color,weight,fill) {
      ctx.beginPath();
      vertices.forEach((p,i)=>{
        const [x,y]=project(p);
        if (i) ctx.lineTo(x,y);
        else ctx.moveTo(x,y);
      });
      if (fill) {ctx.closePath();ctx.fillStyle=fill;ctx.fill();}
      ctx.strokeStyle=color;
      ctx.lineWidth=weight;
      ctx.stroke();
    }
    function label(x,y,text,color) {
      ctx.font="600 13px system-ui, sans-serif";
      ctx.textAlign="center";
      const pad=ctx.measureText(text).width/2+5;
      x=Math.max(pad,Math.min(width-pad,x));
      y=Math.max(14,Math.min(height-5,y));
      ctx.lineWidth=4;
      ctx.strokeStyle="#0d2230";
      ctx.strokeText(text,x,y);
      ctx.fillStyle=color;
      ctx.fillText(text,x,y);
    }
    function spot(p,color,r) {
      const [x,y]=project(p);
      const halo=ctx.createRadialGradient(x,y,0,x,y,r*2.6);
      halo.addColorStop(0,color+"8c");
      halo.addColorStop(1,color+"00");
      ctx.fillStyle=halo;
      ctx.fillRect(x-r*3,y-r*3,6*r,6*r);
      const light=ctx.createRadialGradient(x-r*.35,y-r*.4,0,x,y,r);
      light.addColorStop(0,"#ffffff");
      light.addColorStop(.52,color);
      light.addColorStop(1,color+"9e");
      ctx.beginPath();
      ctx.arc(x,y,r,0,2*Math.PI);
      ctx.fillStyle=light;
      ctx.fill();
      ctx.strokeStyle=color;
      ctx.lineWidth=1.5;
      ctx.stroke();
    }

    // Trim each measured plane to a patch along its edge and toward
    // the solution. The hidden position never supplies a plane direction.
    if (planes.checked) {
      for (const {i,j,normal} of data.planes) {
        const a=points[i], b=points[j], mid=mul(add(a,b),.5);
        const along=unit(sub(b,a)), color=colors[3-i-j];
        const delta=estimate ? sub(estimate,mid) : mul(unit(cross(normal,along)),1.25);
        const top=add(mid,mul(sub(delta,mul(normal,dot(delta,normal))),1.14));
        const low=add(mid,mul(sub(mid,top),.05));
        const corner=(p,r)=>add(p,mul(along,r));
        path([corner(low,-.66),corner(low,.66),corner(top,.37),corner(top,-.37)],
             color+"8f",1,color+"29");
        for (const t of [.25,.5,.75]) {
          const row=add(low,mul(sub(top,low),t)), r=.66-.29*t;
          path([corner(row,-r),corner(row,r)],color+"42",1);
        }
      }
      if (axis) {
        ctx.setLineDash([5,5]);
        path([[0,0,-.6],[0,0,1.9]],"#ffedb9",1.6);
        ctx.setLineDash([]);
        if (estimate) path([points[0],add(estimate,mul(sub(estimate,points[0]),.1))],"#63e5c4",2);
      } else if (estimate) {
        for (const p of points) path([p,estimate],"#eef7ff94",1.25);
      }
    }
    path(points,"#e6f0fcbd",1.5,"#93cace1c");
    const [cx,cy]=project(zero);
    for (const i of [0,1,2].sort((a,b)=>project(points[a])[2]-project(points[b])[2])) {
      const p=points[i], [x,y]=project(p);
      const angle=Math.atan2(y-cy,x-cx);
      spot(p,colors[i],radius);
      label(x+(radius+11)*Math.cos(angle),y+(radius+11)*Math.sin(angle)+4,"ABC"[i],colors[i]);
    }
    if (estimate) {
      const [x,y]=project(estimate);
      spot(estimate,"#f3faff",radius*.68);
      label(x,y-radius-13,"Estimate","#f3faff");
    }
    if (truth) {
      const [x,y]=project(truth);
      ctx.beginPath();
      ctx.arc(x,y,radius+2,0,Math.PI*2);
      ctx.strokeStyle="#ffcf68";
      ctx.lineWidth=2;
      ctx.stroke();
      label(x,y+radius+20,"Source","#ffcf68");
    }
  }

  function showTruth() {
    const {truth,mass,error}=data;
    el("Truth").hidden=!reveal.checked;
    el("Actual").textContent=truth ? "Source ("+point(truth)+") · Mass "+num(mass) : "No fourth body";
    el("Error").textContent=error==null ? "Unavailable" : error<1e-11 ? "< 0.00000000001" : num(error);
    draw();
  }

  function compute() {
    const axis=mode.value==="axis", tie=mode.value==="tie";
    if (!axis || Number(noise.value)) pulse.checked=false;
    if (tie) noise.value="0";
    noise.disabled=tie || pulse.checked;
    pulse.disabled=!axis || Number(noise.value)!==0;
    el("Hint").textContent=tie ? "Two distances match. The strength of the pull selects one point on the line where two planes meet." :
      !axis ? "Try Over the center with exact readings, then kick A." :
      noise.value!=="0" ? "Choose Exact to measure the kick." :
      pulse.checked ? "The jump in the rate of change of acceleration gives a direction from A." :
      "All three distances match. Try the kick to find the height.";
    data=detectorScenario(mode.value,pulse.checked,Number(noise.value));
    const {estimate,inferredMass,bound,status,field}=data;
    el("Status").textContent=status;
    el("Status").classList.toggle("unresolved",!estimate);
    el("Field").textContent=field;
    el("Position").textContent=estimate ? point(estimate) : "Unavailable";
    el("Mass").textContent=inferredMass==null ? "Unavailable" : num(inferredMass);
    el("Bound").textContent=bound==null ? (estimate ? "Exact inputs" : "Unavailable") : "≤ "+Math.ceil(bound*1e7)/1e7;
    const showAxis=axis && noise.value==="0";
    el("Layer").textContent=showAxis ? "Show axis" : "Show planes";
    planes.disabled=!showAxis && !data.planes.length;
    el("Geometry").textContent=showAxis ? (pulse.checked ? "Axis and kick" : "Possible axis") :
      data.planes.length ? data.planes.length+" planes" : "Triangle";
    showTruth();
  }

  function reset() {
    mode.value="offset";
    noise.value="0";
    pulse.checked=reveal.checked=false;
    planes.checked=true;
    scene.view("default",null,vertical); // Restore zoom as well as direction.
    scene.view("edge",{plane:{line:[.49,-1,.58],n:vertical}},vertical);
    compute();
  }
  [mode,pulse,noise].forEach(control=>control.addEventListener("change",compute));
  reveal.addEventListener("change",showTruth);
  planes.addEventListener("change",draw);
  el("Reset").addEventListener("click",reset);
  new ResizeObserver(()=>{scene.resize();draw();}).observe(canvas);
  scene.resize();
  reset();
}
