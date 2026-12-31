/* Recorded round trips and three predictions of the same range.
 * The Python comparison computes the orbits. This view scores the frozen rows. */
function laserLab(config) {
  "use strict";
  const {targets,records}=config;
  const el=id=>document.getElementById(id);
  const names=["Earth + Moon","Sun + Earth + Moon","JPL DE440"];
  const seconds=row=>row[2]*1e-13;
  const metres=row=>seconds(row)*299792458/2;
  function format(miss) {
    if (miss===null) return "—";
    const big=miss>=1000;
    const n=big ? miss/1000 : miss;
    const decimals=big || n>=100 ? 0 : n>=10 ? 1 : n>=.1 ? 2 : 3;
    return n.toLocaleString("en-US",{maximumFractionDigits:decimals,minimumFractionDigits:decimals})+
      (big ? " km" : " m");
  }
  const cells=names.map(name=>{
    const row=el("laserScores").insertRow(), label=document.createElement("th");
    label.scope="row";
    label.textContent=name;
    row.append(label);
    return [row.insertCell(),row.insertCell()];
  });
  const slider=el("laserSeek"), spot=el("lightSpot"), button=el("pulsePlay");
  const allowance=el("missAllowance");
  let animation=null,errors,exceptions,gaps;
  // Integer units of 1/(2*10^13) metres. Preserve ties at the exact
  // threshold, even when the differences are tiny relative to the ranges.
  const scale=20000000000000n;
  function advantage(row,three) {
    const observed=BigInt(row[2])*299792458n;
    function miss(prediction) {
      const delta=BigInt(Math.round(prediction*1000))*(scale/1000n)-observed;
      return delta<0n ? -delta : delta;
    }
    return miss(row[three])-miss(row[5]);
  }
  function sensitivity() {
    const metres=allowance.valueAsNumber;
    const threshold=BigInt(2*metres)*scale;
    const wins=gaps.filter(g=>g>threshold).length;
    allowance.style.setProperty("--at",100*metres/Number(allowance.max)+"%");
    allowance.setAttribute("aria-valuetext",metres+(metres===1 ? " metre" : " metres"));
    el("allowanceValue").textContent=metres+" m";
    const verdict=wins*2>records.length ? "That guarantees a majority." : "A majority is no longer guaranteed.";
    el("guarantee").textContent="JPL leads by more than "+2*metres+" m on "+wins+" of "+records.length+
      " readings. "+verdict;
  }
  function compare() {
    const annual=el("annualStart").checked;
    const columns=annual ? [6,7,5] : [3,4,5];
    errors=records.map(row=>columns.map(i=>row[i]===null ? null : Math.abs(row[i]-metres(row))));
    for (const [i,[median]] of cells.entries()) {
      const values=errors.map(row=>row[i]);
      // Do not silently restrict a median to the visible subset.
      if (values.includes(null)) median.textContent="—";
      else {
        values.sort((a,b)=>a-b);
        median.textContent=format((values[Math.floor((values.length-1)/2)]+values[Math.floor(values.length/2)])/2);
      }
    }
    gaps=records.map(row=>advantage(row,columns[1]));
    const closer=gaps.filter(g=>g>0n).length;
    exceptions=gaps.flatMap((g,i)=>g<0n ? [i] : []);
    el("showException").hidden=!exceptions.length;
    el("showException").textContent="See an exception";
    el("laserVerdict").querySelector("span").textContent="JPL came closer than our three-body model on "+
      closer+" of "+records.length+" readings.";
    const blocked=errors.filter(row=>row[0]===null).length;
    el("laserScope").textContent=annual ?
      "From JPL’s January 1 state, the two-body orbit puts the target below the horizon "+blocked+
      " times. A dash marks a missing prediction or incomplete score." :
      "We start each month from JPL’s positions and velocities.";
    sensitivity();
    select(slider.valueAsNumber-1);
  }
  function stop() {
    if (animation) animation.cancel();
    animation=null;
    button.textContent="Replay pulse";
  }
  function select(index) {
    stop();
    const row=records[index], [utc,target]=row;
    const date=utc.slice(0,19).replace("T"," ")+" UTC";
    slider.value=String(index+1);
    slider.style.setProperty("--at",100*index/(records.length-1)+"%");
    slider.setAttribute("aria-valuetext","Reading "+(index+1)+", "+date+", "+targets[target]);
    el("laserDate").textContent=date;
    el("laserIndex").textContent=(index+1)+" / "+records.length;
    el("previousLaser").disabled=index===0;
    el("nextLaser").disabled=index===records.length-1;
    el("reflector").textContent=targets[target];
    el("flightTime").textContent=seconds(row).toFixed(7)+" s";
    el("laserRange").textContent=(metres(row)/1000).toLocaleString("en-US",{
      minimumFractionDigits:3,maximumFractionDigits:3})+" km";
    cells.forEach(([,cell],i)=>{cell.textContent=format(errors[index][i]);});
  }
  button.addEventListener("click",()=>{
    if (animation) {stop();return;}
    // Only the full time is measured. The two equal legs are schematic.
    const home={transform:"translate(82px,79px)"};
    animation=spot.animate([home,{transform:"translate(417px,79px)"},home],
      {duration:seconds(records[slider.valueAsNumber-1])*1000});
    button.textContent="Stop pulse";
    animation.onfinish=stop;
  });
  slider.max=String(records.length);
  allowance.addEventListener("input",sensitivity);
  slider.addEventListener("input",()=>select(slider.valueAsNumber-1));
  for (const input of document.querySelectorAll('[name="laserStart"]')) input.addEventListener("change",compare);
  el("showException").addEventListener("click",()=>{
    select(exceptions.find(i=>i>=slider.valueAsNumber) ?? exceptions[0]);
    el("showException").textContent="Next exception";
  });
  el("laserCsv").addEventListener("click",()=>{
    saveTable("grasse-2024.csv",[
      "launch_utc,reflector,round_trip_0.1ps,measured_m,earth_moon_m,sun_earth_moon_m,de440_m,one_start_earth_moon_m,one_start_sun_earth_moon_m",
      ...records.map(row=>[row[0],targets[row[1]],row[2],metres(row).toFixed(4),...row.slice(3)].join(","))
    ]);
  });
  el("previousLaser").addEventListener("click",()=>select(slider.valueAsNumber-2));
  el("nextLaser").addEventListener("click",()=>select(slider.valueAsNumber));
  window.addEventListener("pagehide",stop);
  // Open at the first reading of the last month in the archive.
  slider.value=String(1+records.findIndex(r=>r[0].slice(0,7)===records.at(-1)[0].slice(0,7)));
  compare();
}
